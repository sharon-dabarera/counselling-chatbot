"""Streamlit chat UI with a visible evidence/debug panel.

Run on Windows (after Ollama is running and models are pulled):
    streamlit run app.py

The evidence panel is deliberate: it shows the ontology classification and
path, the retrieved chunks with sources and similarity scores, and the
safety/abstention state, so report screenshots E1/E4/E6/E7 can be captured
from real use of the system.
"""

import streamlit as st

import config
from chatbot.embeddings import OllamaEmbedder
from chatbot.ollama_client import OllamaClient, OllamaUnavailable
from chatbot.ontology import Ontology
from chatbot.pipeline import Chatbot
from chatbot.rag import VectorIndex, chunk_documents, load_documents

st.set_page_config(page_title="Student Support Chatbot", page_icon="💬")
st.title("Undergraduate Student Support Chatbot")
st.caption(
    "Preliminary information and signposting only — not a counsellor, no "
    "diagnosis or therapy. English only in this version. Please do not enter "
    "identifiable personal or medical details; conversations stay in this "
    "local session and are not stored by the app."
)


@st.cache_resource(show_spinner="Building knowledge-base index with Ollama embeddings…")
def build_chatbot() -> Chatbot:
    client = OllamaClient(
        config.OLLAMA_BASE_URL, config.GENERATION_MODEL,
        config.EMBEDDING_MODEL, config.REQUEST_TIMEOUT_SECONDS,
    )
    documents = load_documents(config.KNOWLEDGE_BASE_DIR)
    chunks = chunk_documents(
        documents, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS)
    index = VectorIndex.build(chunks, OllamaEmbedder(client))
    index.save(config.INDEX_PATH)
    ontology = Ontology(config.ONTOLOGY_PATH)
    return Chatbot(
        index=index, ontology=ontology, embedder=OllamaEmbedder(client),
        ollama=client, similarity_threshold=config.SIMILARITY_THRESHOLD,
        unclassified_threshold=config.UNCLASSIFIED_SIMILARITY_THRESHOLD,
        top_k=config.TOP_K, generation_options=config.GENERATION_OPTIONS,
    )


# --- Sidebar: local model status (evidence for E2) ---
with st.sidebar:
    st.header("Local model (Ollama)")
    st.write(f"Generation model: `{config.GENERATION_MODEL}`")
    st.write(f"Embedding model: `{config.EMBEDDING_MODEL}`")
    st.write(f"Ollama URL: `{config.OLLAMA_BASE_URL}`")
    try:
        _client = OllamaClient(config.OLLAMA_BASE_URL, config.GENERATION_MODEL,
                               config.EMBEDDING_MODEL)
        models = _client.list_models()
        st.success("Ollama is running locally.")
        st.write("Installed models:", ", ".join(models) or "(none)")
        for needed in (config.GENERATION_MODEL, config.EMBEDDING_MODEL):
            if not any(m == needed or m.startswith(needed.split(":")[0])
                       for m in models):
                st.warning(f"Model not found: `{needed}` — run "
                           f"`ollama pull {needed}`")
    except OllamaUnavailable as exc:
        st.error(str(exc))
    st.divider()
    st.write("**Try asking:**")
    st.write("- I feel stressed about my exams next week. How should I revise?")
    st.write("- I am homesick and have no friends yet. What can help?")
    st.write("- How can I reach counselling or student support?")
    st.write("- What is the hostel fee for next semester? (abstention test)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask about study, exams, adjustment, wellbeing or support services…")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    try:
        chatbot = build_chatbot()
    except OllamaUnavailable as exc:
        with st.chat_message("assistant"):
            st.error(str(exc))
        st.stop()

    with st.chat_message("assistant"):
        with st.spinner("Checking safety, ontology and retrieved guidance…"):
            result = chatbot.answer(query)
        st.markdown(result.answer)

        if result.retrieved and result.state == "answered":
            st.markdown("**Sources used:**")
            for item in result.retrieved:
                c = item.chunk
                st.markdown(f"- [{c.title}]({c.source_url}) — {c.publisher} "
                            f"(similarity {item.score:.3f})")

        with st.expander("Evidence / debug panel (ontology + retrieval)", expanded=True):
            st.write(f"**State:** `{result.state}`")
            if result.safety_pattern:
                st.write(f"**Safety rule matched:** `{result.safety_pattern}` "
                         "(fixed signposting response; model not called)")
            if result.decision is not None:
                d = result.decision
                st.write(f"**Classified concern:** {d.concern_label} "
                         f"({d.concern_class})")
                st.write(f"**Matched keywords:** {d.matched_keywords}")
                st.write("**Ontology path:**")
                for step in d.path:
                    st.write(f"- {step}")
                if d.recommended_resources:
                    st.write("**Recommended resource (ontology):** "
                             + ", ".join(r["label"]
                                         for r in d.recommended_resources))
                if d.referral_services:
                    st.write("**Referral service (ontology):** "
                             + ", ".join(r["label"]
                                         for r in d.referral_services))
            if result.expanded_query:
                st.write(f"**Retrieval query (ontology-expanded):** "
                         f"`{result.expanded_query}`")
            if result.retrieved:
                st.write("**Retrieved chunks:**")
                for item in result.retrieved:
                    c = item.chunk
                    st.markdown(
                        f"- `{c.chunk_id}` · category `{c.category}` · "
                        f"score **{item.score:.3f}** · "
                        f"[{c.title}]({c.source_url})\n\n  > {c.text[:300]}…"
                    )
            st.write(f"**Embedding model:** `{result.embedder}` · "
                     f"**Generation model:** `{result.generation_model or 'not called'}`")

    st.session_state.messages.append(
        {"role": "assistant", "content": result.answer})
