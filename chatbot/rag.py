"""Knowledge-base loading, chunking, vector index and retrieval.

Knowledge-base documents are Markdown files with a small metadata header:

    Title: ...
    Publisher: ...
    Source-URL: https://...
    Category: exam-stress
    ---
    Body text (written in the student's own words, summarising the source)...

The vector index is a transparent JSON file of chunk vectors with cosine
similarity search (NumPy). For a knowledge base of this size a dedicated
vector database would add install risk on Windows without changing results;
the index format and retrieval maths are the same idea as FAISS/Chroma.
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Document:
    doc_id: str
    title: str
    publisher: str
    source_url: str
    category: str
    body: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    publisher: str
    source_url: str
    category: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


def load_documents(kb_dir: Path) -> list[Document]:
    documents = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        raw = path.read_text(encoding="utf-8")
        header, _, body = raw.partition("\n---\n")
        meta = {}
        for line in header.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                meta[key.strip().lower()] = value.strip()
        documents.append(
            Document(
                doc_id=path.stem,
                title=meta.get("title", path.stem),
                publisher=meta.get("publisher", "Unknown"),
                source_url=meta.get("source-url", ""),
                category=meta.get("category", "general"),
                body=re.sub(r"\s+", " ", body).strip(),
            )
        )
    if not documents:
        raise FileNotFoundError(f"No knowledge-base documents found in {kb_dir}")
    return documents


def chunk_documents(documents: list[Document], chunk_size: int,
                    overlap: int) -> list[Chunk]:
    chunks = []
    step = max(chunk_size - overlap, 1)
    for doc in documents:
        words = doc.body.split()
        starts = list(range(0, len(words), step)) or [0]
        for i, start in enumerate(starts):
            text = " ".join(words[start:start + chunk_size]).strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    publisher=doc.publisher,
                    source_url=doc.source_url,
                    category=doc.category,
                    text=text,
                )
            )
            if start + chunk_size >= len(words):
                break
    return chunks


class VectorIndex:
    """Cosine-similarity index over chunk embeddings."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]],
                 embedder_name: str, embedder_model: str):
        self.chunks = chunks
        matrix = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = matrix / norms
        self.embedder_name = embedder_name
        self.embedder_model = embedder_model

    @classmethod
    def build(cls, chunks, embedder):
        texts = [f"{c.title}. {c.text}" for c in chunks]
        embedder.fit(texts)
        return cls(chunks, embedder.embed(texts), embedder.name, embedder.model)

    def search(self, query_vector: list[float], top_k: int = 3,
               allowed_categories: set[str] | None = None) -> list[RetrievedChunk]:
        query = np.asarray(query_vector, dtype=float)
        norm = np.linalg.norm(query) or 1.0
        scores = self.matrix @ (query / norm)
        order = np.argsort(-scores)
        results = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            if allowed_categories and chunk.category not in allowed_categories:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=float(scores[idx])))
            if len(results) >= top_k:
                break
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder_name": self.embedder_name,
            "embedder_model": self.embedder_model,
            "chunks": [asdict(c) for c in self.chunks],
            "vectors": self.matrix.tolist(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in payload["chunks"]]
        return cls(chunks, payload["vectors"], payload["embedder_name"],
                   payload["embedder_model"])
