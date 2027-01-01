"""Check Ollama is running locally and both models respond.

Run:  python scripts/check_ollama.py
Use the output (with `ollama list`) as E2 evidence on your own PC.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from chatbot.ollama_client import OllamaClient, OllamaUnavailable


def main() -> int:
    client = OllamaClient(config.OLLAMA_BASE_URL, config.GENERATION_MODEL,
                          config.EMBEDDING_MODEL)
    try:
        models = client.list_models()
        print(f"Ollama running at {config.OLLAMA_BASE_URL}")
        print("Installed models:", ", ".join(models) or "(none)")
        vector = client.embed(["student support test"])[0]
        print(f"Embedding model {config.EMBEDDING_MODEL}: OK "
              f"(vector length {len(vector)})")
        reply = client.generate(
            "You are a helpful assistant. Reply in one short sentence.",
            "Say hello to an undergraduate student.",
            config.GENERATION_OPTIONS,
        )
        print(f"Generation model {config.GENERATION_MODEL}: OK")
        print("Model reply:", reply)
    except OllamaUnavailable as exc:
        print("OLLAMA CHECK FAILED")
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
