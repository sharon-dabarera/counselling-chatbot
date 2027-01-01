"""Ontology loading, query classification and traversal (RDFLib).

The ontology is not decoration: classification keywords, expansion terms,
recommended resources, referral services and knowledge-base categories are all
read from counselling_ontology.ttl at runtime. Editing the ontology changes
the chatbot's behaviour, which is what the integration tests demonstrate.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS

SUP = Namespace("http://example.org/student-support#")


@dataclass
class OntologyDecision:
    concern_uri: str | None
    concern_label: str | None
    concern_class: str | None
    matched_keywords: list[str] = field(default_factory=list)
    expansion_terms: list[str] = field(default_factory=list)
    kb_categories: list[str] = field(default_factory=list)
    recommended_resources: list[dict] = field(default_factory=list)
    referral_services: list[dict] = field(default_factory=list)
    path: list[str] = field(default_factory=list)


class Ontology:
    def __init__(self, ttl_path: Path):
        self.graph = Graph()
        self.graph.parse(str(ttl_path), format="turtle")

    # -- helpers ---------------------------------------------------------
    def _label(self, uri) -> str:
        label = self.graph.value(uri, RDFS.label)
        return str(label) if label else str(uri).split("#")[-1]

    def _describe(self, uri) -> dict:
        return {
            "uri": str(uri),
            "label": self._label(uri),
            "description": str(self.graph.value(uri, SUP.description) or ""),
            "source_url": str(self.graph.value(uri, SUP.sourceURL) or ""),
        }

    def concerns(self):
        """All concern individuals (subclasses of StudentConcern)."""
        seen = []
        for cls in self.graph.subjects(RDFS.subClassOf, SUP.StudentConcern):
            for individual in self.graph.subjects(RDF.type, cls):
                seen.append(individual)
        for individual in self.graph.subjects(RDF.type, SUP.StudentConcern):
            if individual not in seen:
                seen.append(individual)
        return seen

    # -- classification + traversal --------------------------------------
    def classify(self, query: str) -> OntologyDecision:
        text = f" {query.lower()} "
        best, best_keywords = None, []
        for concern in self.concerns():
            keywords = [str(k) for k in self.graph.objects(concern, SUP.hasKeyword)]
            matched = [k for k in keywords
                       if re.search(rf"\b{re.escape(k.lower())}\b", text)]
            # Score by number of matched keywords, longest match breaks ties.
            if matched and (len(matched), max(len(k) for k in matched)) > (
                len(best_keywords),
                max((len(k) for k in best_keywords), default=0),
            ):
                best, best_keywords = concern, matched

        if best is None:
            return OntologyDecision(
                concern_uri=None, concern_label=None, concern_class=None,
                path=["No ontology concern matched the query keywords"],
            )

        concern_class = next(
            (self._label(c) for c in self.graph.objects(best, RDF.type)), None
        )
        resources = [self._describe(r)
                     for r in self.graph.objects(best, SUP.recommendsResource)]
        referrals = [self._describe(r)
                     for r in self.graph.objects(best, SUP.requiresReferral)]
        expansion = [str(t) for t in self.graph.objects(best, SUP.hasExpansionTerm)]
        categories = [str(c) for c in self.graph.objects(best, SUP.mapsToCategory)]

        path = [f"Query matched keywords {best_keywords}"]
        path.append(f"Classified as concern: {self._label(best)} ({concern_class})")
        for r in resources:
            path.append(f"{self._label(best)} -recommendsResource-> {r['label']}")
        for r in referrals:
            path.append(f"{self._label(best)} -requiresReferral-> {r['label']}")
        if categories:
            path.append(f"Retrieval filtered/boosted to KB categories: {categories}")
        if expansion:
            path.append(f"Query expanded with ontology terms: {expansion}")

        return OntologyDecision(
            concern_uri=str(best),
            concern_label=self._label(best),
            concern_class=concern_class,
            matched_keywords=best_keywords,
            expansion_terms=expansion,
            kb_categories=categories,
            recommended_resources=resources,
            referral_services=referrals,
            path=path,
        )

    # -- competency questions (SPARQL) ------------------------------------
    def competency_questions(self) -> list[dict]:
        queries = [
            ("CQ1: Which resources are recommended for exam stress?",
             """SELECT ?resourceLabel WHERE {
                  sup:ExamStress sup:recommendsResource ?resource .
                  ?resource rdfs:label ?resourceLabel . }"""),
            ("CQ2: Which concerns require referral to a human service?",
             """SELECT ?concernLabel ?serviceLabel WHERE {
                  ?concern sup:requiresReferral ?service .
                  ?concern rdfs:label ?concernLabel .
                  ?service rdfs:label ?serviceLabel . }"""),
            ("CQ3: Which guidance documents support academic concerns?",
             """SELECT ?concernLabel ?docLabel WHERE {
                  ?concern a sup:AcademicConcern ;
                           sup:supportedBy ?doc .
                  ?concern rdfs:label ?concernLabel .
                  ?doc rdfs:label ?docLabel . }"""),
            ("CQ4: What are the subclasses of StudentConcern?",
             """SELECT ?classLabel WHERE {
                  ?class rdfs:subClassOf sup:StudentConcern ;
                         rdfs:label ?classLabel . }"""),
            ("CQ5: Which KB categories does each concern map to?",
             """SELECT ?concernLabel ?category WHERE {
                  ?concern sup:mapsToCategory ?category ;
                           rdfs:label ?concernLabel . }"""),
        ]
        results = []
        for question, sparql in queries:
            rows = self.graph.query(
                "PREFIX sup: <http://example.org/student-support#> "
                "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> " + sparql
            )
            answers = [" | ".join(str(cell) for cell in row) for row in rows]
            results.append({"question": question, "answers": sorted(answers)})
        return results

    def stats(self) -> dict:
        classes = set(self.graph.subjects(RDF.type, __import__("rdflib").OWL.Class))
        return {
            "triples": len(self.graph),
            "classes": len(classes),
            "concerns": len(self.concerns()),
        }
