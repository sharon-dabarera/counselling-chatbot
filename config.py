"""Central configuration for the counselling-support chatbot.

Change model names here only. Defaults are chosen for a Windows laptop with
16 GB RAM and a 4 GB GPU (e.g. RTX 2050): a 3B-class generation model and a
small dedicated embedding model, both served locally by Ollama.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
ONTOLOGY_PATH = BASE_DIR / "ontology" / "counselling_ontology.ttl"
INDEX_PATH = BASE_DIR / "data" / "vector_index.json"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
GENERATION_MODEL = os.environ.get("CHATBOT_GENERATION_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.environ.get("CHATBOT_EMBEDDING_MODEL", "nomic-embed-text")

# Chunking: short guidance documents, so moderate chunks keep one idea together.
CHUNK_SIZE_WORDS = 140
CHUNK_OVERLAP_WORDS = 30

# Retrieval
TOP_K = 3
# Cosine-similarity floor for Ollama embeddings. Below this the bot abstains
# instead of inventing an answer. The offline TF-IDF test embedder uses its
# own floor because its score distribution differs (see chatbot/embeddings.py).
SIMILARITY_THRESHOLD = 0.45
TFIDF_SIMILARITY_THRESHOLD = 0.08
# Queries the ontology cannot classify must clear a higher evidence bar,
# otherwise the bot abstains (prevents off-topic institutional questions
# being answered from loosely related chunks).
UNCLASSIFIED_SIMILARITY_THRESHOLD = 0.60
TFIDF_UNCLASSIFIED_SIMILARITY_THRESHOLD = 0.20

# Generation parameters (low temperature for grounded, stable answers)
GENERATION_OPTIONS = {"temperature": 0.2, "num_ctx": 4096}
REQUEST_TIMEOUT_SECONDS = 120
