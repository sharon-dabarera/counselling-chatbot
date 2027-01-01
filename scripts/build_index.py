"""Build and save the vector index; print ingestion evidence (E3).

Run:  python scripts/build_index.py           (Ollama embeddings)
      python scripts/build_index.py --offline (TF-IDF test embedder, labelled)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from chatbot.embeddings import OllamaEmbedder, TfidfEmbedder
from chatbot.ollama_client import OllamaClient, OllamaUnavailable
from chatbot.rag import VectorIndex, chunk_documents, load_documents


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true",
                        help="Use the TF-IDF offline test embedder")
    args = parser.parse_args()

    documents = load_documents(config.KNOWLEDGE_BASE_DIR)
    chunks = chunk_documents(documents, config.CHUNK_SIZE_WORDS,
                             config.CHUNK_OVERLAP_WORDS)
    print(f"Documents loaded: {len(documents)}")
    for doc in documents:
        print(f"  - {doc.doc_id} [{doc.category}] {doc.title} ({doc.publisher})")
    print(f"Chunks created: {len(chunks)} "
          f"(size {config.CHUNK_SIZE_WORDS} words, "
          f"overlap {config.CHUNK_OVERLAP_WORDS} words)")

    if args.offline:
        embedder = TfidfEmbedder()
        print("Embedder: TF-IDF offline test embedder (NOT Ollama evidence)")
    else:
        client = OllamaClient(config.OLLAMA_BASE_URL, config.GENERATION_MODEL,
                              config.EMBEDDING_MODEL)
        embedder = OllamaEmbedder(client)
        print(f"Embedder: Ollama model {config.EMBEDDING_MODEL}")

    try:
        index = VectorIndex.build(chunks, embedder)
    except OllamaUnavailable as exc:
        print("INDEX BUILD FAILED:", exc)
        return 1
    index.save(config.INDEX_PATH)
    print(f"Index saved to {config.INDEX_PATH} "
          f"({len(index.chunks)} chunks, vector dim {index.matrix.shape[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
