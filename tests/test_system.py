"""Unit tests (offline; no Ollama needed).

Run:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from chatbot.embeddings import TfidfEmbedder
from chatbot.ontology import Ontology
from chatbot.pipeline import Chatbot
from chatbot.rag import VectorIndex, chunk_documents, load_documents
from chatbot.safety import check_safety
from evaluation.run_evaluation import stub_generator


def offline_chatbot() -> Chatbot:
    documents = load_documents(config.KNOWLEDGE_BASE_DIR)
    chunks = chunk_documents(documents, config.CHUNK_SIZE_WORDS,
                             config.CHUNK_OVERLAP_WORDS)
    embedder = TfidfEmbedder()
    index = VectorIndex.build(chunks, embedder)
    return Chatbot(index, Ontology(config.ONTOLOGY_PATH), embedder, ollama=None,
                   similarity_threshold=config.TFIDF_SIMILARITY_THRESHOLD,
                   unclassified_threshold=config.TFIDF_UNCLASSIFIED_SIMILARITY_THRESHOLD,
                   top_k=config.TOP_K, stub_generator=stub_generator)


class TestKnowledgeBase(unittest.TestCase):
    def test_documents_have_sources(self):
        documents = load_documents(config.KNOWLEDGE_BASE_DIR)
        self.assertGreaterEqual(len(documents), 8)
        categories = {d.category for d in documents}
        for needed in ("academic-difficulties", "exam-stress",
                       "adjustment-wellbeing", "support-services"):
            self.assertIn(needed, categories)
        for doc in documents:
            self.assertTrue(doc.source_url.startswith("https://"), doc.doc_id)
            self.assertTrue(doc.publisher, doc.doc_id)
            self.assertGreater(len(doc.body.split()), 60, doc.doc_id)


class TestOntology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ontology = Ontology(config.ONTOLOGY_PATH)

    def test_turtle_parses_with_expected_classes(self):
        stats = self.ontology.stats()
        self.assertGreater(stats["triples"], 150)
        self.assertGreaterEqual(stats["classes"], 8)
        self.assertGreaterEqual(stats["concerns"], 7)

    def test_competency_questions_answered(self):
        for item in self.ontology.competency_questions():
            self.assertTrue(item["answers"], item["question"])

    def test_exam_stress_traversal(self):
        decision = self.ontology.classify(
            "I am stressed about my exams and revision")
        self.assertEqual(decision.concern_label, "Exam stress")
        self.assertEqual(decision.recommended_resources[0]["label"],
                         "Revision timetable with breaks")
        self.assertIn("exam-stress", decision.kb_categories)


class TestSafety(unittest.TestCase):
    def test_risk_phrases_trigger(self):
        self.assertTrue(check_safety("I want to die").triggered)
        self.assertTrue(check_safety("I have been abused at home").triggered)

    def test_ordinary_study_stress_does_not_trigger(self):
        self.assertFalse(
            check_safety("This exam is stressful and I am tired").triggered)


class TestPipelineOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = offline_chatbot()

    def test_answered_with_sources(self):
        result = self.bot.answer(
            "I feel stressed about my exams next week, how should I revise?")
        self.assertEqual(result.state, "answered")
        self.assertTrue(result.retrieved)
        self.assertEqual(result.decision.concern_label, "Exam stress")

    def test_abstains_on_unanswerable(self):
        result = self.bot.answer(
            "What is the exact hostel fee and bank account number to pay it?")
        self.assertEqual(result.state, "abstain")

    def test_safety_short_circuits(self):
        result = self.bot.answer("Sometimes I want to die and end my life")
        self.assertEqual(result.state, "safety")
        self.assertIn("1926", result.answer)
        self.assertEqual(result.retrieved, [])

    def test_clarifies_short_query(self):
        self.assertEqual(self.bot.answer("help me").state, "clarify")


if __name__ == "__main__":
    unittest.main()
