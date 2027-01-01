"""Minimal Ollama HTTP client (generation + embeddings).

Uses only the standard library so the project has few Windows install risks.
Every failure raises OllamaUnavailable with a plain-language message the UI
can show instead of a stack trace.
"""

import json
import urllib.error
import urllib.request


class OllamaUnavailable(Exception):
    """Raised when Ollama is not running or a model is missing."""


class OllamaClient:
    def __init__(self, base_url: str, generation_model: str,
                 embedding_model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.generation_model = generation_model
        self.embedding_model = embedding_model
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OllamaUnavailable(
                f"Ollama returned an error ({exc.code}): {body[:300]}. "
                f"Check the model is pulled: `ollama pull {self.generation_model}` "
                f"and `ollama pull {self.embedding_model}`."
            ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise OllamaUnavailable(
                "Ollama does not appear to be running at "
                f"{self.base_url}. Start Ollama, then pull the models: "
                f"`ollama pull {self.generation_model}` and "
                f"`ollama pull {self.embedding_model}`. ({exc})"
            ) from exc

    def list_models(self) -> list[str]:
        request = urllib.request.Request(self.base_url + "/api/tags", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise OllamaUnavailable(
                f"Ollama does not appear to be running at {self.base_url}. "
                "Install/start Ollama first (see README). "
                f"({exc})"
            ) from exc
        return [m.get("name", "") for m in data.get("models", [])]

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post(
            "/api/embed", {"model": self.embedding_model, "input": texts}
        )
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(texts):
            raise OllamaUnavailable(
                "Ollama returned no embeddings. Check the embedding model: "
                f"`ollama pull {self.embedding_model}`."
            )
        return embeddings

    def generate(self, system_prompt: str, user_prompt: str,
                 options: dict | None = None) -> str:
        data = self._post(
            "/api/generate",
            {
                "model": self.generation_model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "options": options or {},
            },
        )
        text = (data.get("response") or "").strip()
        if not text:
            raise OllamaUnavailable("Ollama returned an empty response.")
        return text
