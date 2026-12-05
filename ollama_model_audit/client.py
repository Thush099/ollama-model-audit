"""Thin client for Ollama's local REST API (stdlib only, no dependencies)."""
from __future__ import annotations

import http.client
import json
import math
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    """Raised when Ollama can't be reached or returns an error."""


def _validate_model_entries(models: list) -> None:
    """Validate the model fields the audit and list commands consume."""
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise OllamaError(
                f"Ollama returned an invalid model entry at index {index} for /api/tags"
            )
        name = model.get("name")
        if not isinstance(name, str) or not name.strip():
            raise OllamaError(
                f"Ollama returned a model without a name at index {index} for /api/tags"
            )
        size = model.get("size")
        if size is not None and (
            isinstance(size, bool)
            or not isinstance(size, (int, float))
            or size < 0
            or (isinstance(size, float) and not math.isfinite(size))
        ):
            raise OllamaError(
                f"Ollama returned an invalid size for {name!r} for /api/tags"
            )
        details = model.get("details")
        if details is not None and not isinstance(details, dict):
            raise OllamaError(
                f"Ollama returned invalid details for {name!r} for /api/tags"
            )


class OllamaClient:
    # Generation can run for minutes on CPU hosts; metadata calls are instant.
    generate_timeout: float = 600.0

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload=None, timeout=None):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST" if data is not None else "GET",
            )
        except ValueError as exc:
            raise OllamaError(f"invalid Ollama URL {self.base_url!r}: {exc}") from exc
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            # The server IS reachable; surface its own error (e.g. "model not
            # found") instead of the misleading connection-failure message.
            detail = ""
            try:
                body = json.loads(exc.read().decode())
                detail = body.get("error", "")
            except Exception:
                pass
            raise OllamaError(
                f"Ollama at {self.base_url} returned HTTP {exc.code} for {path}"
                + (f": {detail}" if detail else "")
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # OSError covers refused/reset connections and timeouts; HTTPException
            # covers a server that closes mid-response (IncompleteRead, etc.).
            reason = getattr(exc, "reason", exc)
            raise OllamaError(
                f"could not reach Ollama at {self.base_url} ({reason}); "
                "is `ollama serve` running?"
            ) from exc
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid UTF-8 for {path}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid JSON for {path}") from exc
        if not isinstance(data, dict):
            raise OllamaError(f"Ollama returned an unexpected JSON payload for {path}")
        return data

    def tags(self) -> list:
        """List local models with their sizes and details."""
        models = self._request("/api/tags").get("models", [])
        if models is None:
            return []
        if not isinstance(models, list):
            raise OllamaError("Ollama returned an invalid model list for /api/tags")
        _validate_model_entries(models)
        return models

    def show(self, name: str) -> dict:
        """Full metadata for one model (parameter size, quantization, family)."""
        return self._request("/api/show", {"name": name})

    def generate(self, name: str, prompt: str, **options) -> dict:
        """Run a non-streaming generation; returns Ollama's eval metrics.

        Extra keyword arguments go in Ollama's `options` object. Generation
        parameters such as `num_predict` are ignored when sent at the top
        level, so `bench --num-predict` would otherwise run uncapped.

        Uses the longer `generate_timeout` so slow-CPU benchmarks are not cut
        off after 30 seconds.
        """
        payload = {
            "model": name,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        return self._request("/api/generate", payload, timeout=self.generate_timeout)
