"""Embedding providers.

Primary path (the submitted system): semantic embeddings from a local Ollama
embedding model (default nomic-embed-text).

Offline test path: a small TF-IDF embedder implemented here so retrieval,
ontology routing, safety and abstention can be tested on a machine without
Ollama (for example a cloud VM with no GPU). TF-IDF results are labelled as
offline-test results everywhere they appear; they are never presented as
Ollama evidence. The Streamlit app always uses Ollama embeddings.
"""

import math
import re
from collections import Counter

from .ollama_client import OllamaClient

_TOKEN = re.compile(r"[a-z0-9']+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "i", "you",
    "my", "me", "it", "for", "on", "with", "how", "what", "can", "do", "does",
    "should", "when", "where", "who", "this", "that", "be", "am", "at", "if",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, client: OllamaClient):
        self.client = client
        self.model = client.embedding_model

    def fit(self, texts: list[str]) -> None:  # nothing to fit
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed(texts)


class TfidfEmbedder:
    """Deterministic offline embedder for tests/evaluation without Ollama."""

    name = "tfidf-offline-test"
    model = "tfidf (offline test only, not Ollama)"

    def __init__(self):
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]) -> None:
        doc_freq: Counter = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        terms = sorted(doc_freq)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n_docs = max(len(texts), 1)
        self.idf = [
            math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0 for term in terms
        ]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            counts = Counter(tokenize(text))
            vector = [0.0] * len(self.vocabulary)
            for term, count in counts.items():
                idx = self.vocabulary.get(term)
                if idx is not None:
                    vector[idx] = (1.0 + math.log(count)) * self.idf[idx]
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors
