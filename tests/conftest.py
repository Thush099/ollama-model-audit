"""A mock Ollama REST API and a temporary local manifest store."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ollama_model_audit.store import manifest_candidates

# Resembles a real `ollama list`: the two models share their 900 MB
# vision/embedding-projection layer and their 1 MB license file, so the
# per-model sizes add up to more than the blobs actually stored.
SHARED = "sha256:" + "7f2a" * 16
LICENSE = "sha256:" + "0b1c" * 16
CONFIG = "sha256:" + "c0f1" * 16
MODELS = [
    {
        "name": "llama3:8b",
        "size": 4_700_000_000,
        "digest": "a1",
        "details": {"parameter_size": "8B", "family": "llama", "quantization_level": "Q4_0"},
    },
    {
        "name": "phi3:mini",
        "size": 2_200_000_000,
        "digest": "b2",
        "details": {"parameter_size": "3.8B", "family": "phi3", "quantization_level": "Q4_0"},
    },
]

LAYERS = {
    "llama3:8b": [
        (LICENSE, 1_000_000),
        (SHARED, 900_000_000),
        ("sha256:" + "a1" * 32, 3_799_000_000),
    ],
    "phi3:mini": [
        (LICENSE, 1_000_000),
        (SHARED, 900_000_000),
        ("sha256:" + "b2" * 32, 1_299_000_000),
    ],
}
LAST_GENERATE: dict = {}  # payload of the most recent /api/generate call


def _manifest_path(root, name):
    """Pick a legacy manifest path; v2 is covered by the store unit tests."""
    for path in manifest_candidates(name, root):
        if "manifests-v2" not in path.parts:
            return path
    raise AssertionError(f"no candidate for {name}")


def write_manifest(root, name, layers):
    path = _manifest_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {"digest": CONFIG, "size": 500},
        "layers": [
            {"digest": digest, "size": size, "mediaType": "application/vnd.ollama.image.model"}
            for digest, size in layers
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": MODELS})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/show":
            name = payload.get("name")
            # Real Ollama /api/show has no layer digests; keep the mock honest.
            self._send({"name": name, "details": MODELS[0]["details"], "model_info": {}})
        elif self.path == "/api/generate":
            LAST_GENERATE.clear()
            LAST_GENERATE.update(payload)
            name = payload.get("model")
            if name not in {m["name"] for m in MODELS}:
                # Mirrors real Ollama: 404 + error body for unknown models.
                self._send({"error": f'model "{name}" not found'}, 404)
                return
            # eval_count / eval_duration drive the benchmark maths.
            self._send(
                {"model": name, "response": "hi", "eval_count": 32, "eval_duration": 1_000_000_000}
            )
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *args):
        pass


@pytest.fixture(autouse=True)
def _reset_generate():
    LAST_GENERATE.clear()
    yield
    LAST_GENERATE.clear()


@pytest.fixture()
def ollama_models(tmp_path):
    root = tmp_path / "models"
    for name, layers in LAYERS.items():
        write_manifest(root, name, layers)
    return root


@pytest.fixture()
def ollama_server(ollama_models, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_models))
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
