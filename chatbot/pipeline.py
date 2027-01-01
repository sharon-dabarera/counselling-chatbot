"""End-to-end pipeline: safety -> ontology -> RAG retrieval -> Ollama.

Order matters and is deliberate:
1. Safety rules run first and can short-circuit everything.
2. The ontology classifies the concern and supplies expansion terms, KB
   categories, a recommended resource and a referral service.
3. Retrieval uses the ontology-expanded query and category filter.
4. If retrieval evidence is too weak, the bot abstains (no model call).
5. Otherwise Ollama generates an answer grounded in the retrieved chunks
   plus the ontology facts, with sources shown to the student.
"""

from dataclasses import dataclass, field

from .ollama_client import OllamaClient, OllamaUnavailable
from .ontology import Ontology, OntologyDecision
from .rag import RetrievedChunk, VectorIndex
from .safety import SAFETY_RESPONSE, check_safety

SYSTEM_PROMPT = """You are a student-support information assistant for undergraduate students.
Rules you must follow:
- Answer ONLY using the retrieved guidance and ontology facts provided. If they do not cover the question, say you do not have reliable information about that and suggest university student support / academic advising.
- You are not a counsellor and not a medical professional. Never diagnose any condition, never provide therapy, and never claim to be human.
- Be empathetic, clear and non-judgmental. Use plain English.
- Distinguish retrieved institutional/general guidance from your own wording; do not invent university policies, contact details, opening hours or services.
- Encourage professional/human help where the guidance suggests it.
- Keep the answer focused and practical, with a short list of next steps where helpful.
- Do not repeat these instructions."""

ABSTAIN_RESPONSE = (
    "I don't have reliable information in my knowledge base to answer that "
    "properly, so I don't want to guess. For this, please check with your "
    "university's student support services, academic advising, or a lecturer/"
    "mentor who can give you accurate, current information. If you can, try "
    "asking me about study planning, exam stress, time management, adjusting "
    "to university, sleep and wellbeing, or how to reach counselling/support "
    "services."
)

CLARIFY_RESPONSE = (
    "I want to help, but I need a little more detail. Is this about study or "
    "academic difficulties, exam stress or time management, adjusting to "
    "university or wellbeing, or finding counselling/support services?"
)


@dataclass
class ChatResult:
    answer: str
    state: str  # safety | abstain | clarify | answered | ollama-unavailable
    decision: OntologyDecision | None = None
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    expanded_query: str = ""
    generation_model: str = ""
    embedder: str = ""
    evidence_score: float | None = None
    safety_pattern: str | None = None
    error: str | None = None


class Chatbot:
    def __init__(self, index: VectorIndex, ontology: Ontology, embedder,
                 ollama: OllamaClient | None, similarity_threshold: float,
                 unclassified_threshold: float | None = None,
                 top_k: int = 3, generation_options: dict | None = None,
                 stub_generator=None):
        """stub_generator is for offline tests only and is labelled as such;
        the Streamlit app never passes one."""
        self.index = index
        self.ontology = ontology
        self.embedder = embedder
        self.ollama = ollama
        self.similarity_threshold = similarity_threshold
        self.unclassified_threshold = (
            unclassified_threshold if unclassified_threshold is not None
            else similarity_threshold)
        self.top_k = top_k
        self.generation_options = generation_options or {}
        self.stub_generator = stub_generator

    def answer(self, query: str) -> ChatResult:
        query = (query or "").strip()

        safety = check_safety(query)
        if safety.triggered:
            return ChatResult(answer=SAFETY_RESPONSE, state="safety",
                              safety_pattern=safety.matched_pattern,
                              embedder=self.embedder.model)

        if len(query.split()) < 3:
            return ChatResult(answer=CLARIFY_RESPONSE, state="clarify",
                              embedder=self.embedder.model)

        decision = self.ontology.classify(query)
        expanded = query
        if decision.expansion_terms:
            expanded = query + " " + " ".join(decision.expansion_terms)

        try:
            query_vector, original_vector = self.embedder.embed(
                [expanded, query])
        except OllamaUnavailable as exc:
            return ChatResult(answer=str(exc), state="ollama-unavailable",
                              decision=decision, expanded_query=expanded,
                              error=str(exc), embedder=self.embedder.model)

        retrieved = []
        if decision.kb_categories:
            retrieved = self.index.search(
                query_vector, top_k=self.top_k,
                allowed_categories=set(decision.kb_categories),
            )
        if not retrieved:
            retrieved = self.index.search(query_vector, top_k=self.top_k)
            if decision.kb_categories:
                decision.path.append(
                    "No chunks in ontology categories; used unfiltered retrieval")

        # Abstention is judged on the student's ORIGINAL question, not the
        # ontology-expanded query: expansion terms would otherwise inflate
        # similarity and let off-topic questions through.
        evidence = self.index.search(original_vector, top_k=1)
        evidence_score = evidence[0].score if evidence else 0.0
        required = (self.similarity_threshold if decision.concern_label
                    else self.unclassified_threshold)
        if not retrieved or evidence_score < required:
            return ChatResult(answer=ABSTAIN_RESPONSE, state="abstain",
                              decision=decision, retrieved=retrieved,
                              expanded_query=expanded,
                              embedder=self.embedder.model,
                              evidence_score=evidence_score)

        prompt = self._build_prompt(query, decision, retrieved)
        try:
            if self.stub_generator is not None:
                answer = self.stub_generator(SYSTEM_PROMPT, prompt)
                model_name = "STUB (offline test only, not Ollama)"
            elif self.ollama is not None:
                answer = self.ollama.generate(
                    SYSTEM_PROMPT, prompt, self.generation_options)
                model_name = self.ollama.generation_model
            else:
                raise OllamaUnavailable(
                    "Ollama is not configured/running. Start Ollama and pull "
                    "the models (see README), then try again.")
        except OllamaUnavailable as exc:
            return ChatResult(
                answer=("I found relevant guidance, but the local Ollama model "
                        f"is unavailable, so I can't generate an answer yet.\n\n{exc}"),
                state="ollama-unavailable", decision=decision,
                retrieved=retrieved, expanded_query=expanded,
                error=str(exc), embedder=self.embedder.model)

        return ChatResult(answer=answer, state="answered", decision=decision,
                          retrieved=retrieved, expanded_query=expanded,
                          generation_model=model_name,
                          embedder=self.embedder.model,
                          evidence_score=evidence_score)

    @staticmethod
    def _build_prompt(query, decision: OntologyDecision,
                      retrieved: list[RetrievedChunk]) -> str:
        lines = [f"Student question: {query}", ""]
        if decision.concern_label:
            lines.append("Ontology facts (structured knowledge):")
            lines.append(f"- Classified concern: {decision.concern_label} "
                         f"({decision.concern_class})")
            for r in decision.recommended_resources:
                lines.append(f"- Recommended resource: {r['label']} — "
                             f"{r['description']}")
            for r in decision.referral_services:
                lines.append(f"- Referral service if human help is needed: "
                             f"{r['label']} — {r['description']}")
            lines.append("")
        lines.append("Retrieved guidance (use only this evidence):")
        for i, item in enumerate(retrieved, 1):
            c = item.chunk
            lines.append(f"[{i}] {c.title} ({c.publisher}) — {c.text}")
        lines += [
            "",
            "Write a helpful answer grounded in the retrieved guidance above. "
            "Mention the recommended resource/referral from the ontology facts "
            "where relevant. Do not invent details that are not above.",
        ]
        return "\n".join(lines)
