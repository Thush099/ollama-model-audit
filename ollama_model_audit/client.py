"""Thin client for Ollama's local REST API (stdlib only, no dependencies)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    """Raised when Ollama can't be reached or returns an error."""


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload=None):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"could not reach Ollama at {self.base_url} ({exc.reason}); "
                "is `ollama serve` running?"
            ) from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid JSON for {path}") from exc

    def tags(self) -> list:
        """List local models with their sizes and details."""
        return self._request("/api/tags").get("models", []) or []

    def show(self, name: str) -> dict:
        """Full metadata for one model (parameter size, quantization, family)."""
        return self._request("/api/show", {"name": name})

    def generate(self, name: str, prompt: str, **options) -> dict:
        """Run a non-streaming generation; returns Ollama's eval metrics."""
        payload = {"model": name, "prompt": prompt, "stream": False, **options}
        return self._request("/api/generate", payload)
