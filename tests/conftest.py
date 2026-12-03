"""A mock Ollama REST API so tests never need a real Ollama server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

# Resembles a real `ollama list`: content-addressed layers, and the two models
# share their 900 MB vision/embedding-projection layer and their 1 MB license
# file, so the per-model sizes add up to more than the bytes on disk.
SHARED = "sha256:7f2a-shared-projector"
LICENSE = "sha256:0b1c-mit-license-file"
MODELS = [
    {"name": "llama3:8b", "size": 4_700_000_000, "digest": "a1",
     "details": {"parameter_size": "8B", "family": "llama", "quantization_level": "Q4_0"}},
    {"name": "phi3:mini", "size": 2_200_000_000, "digest": "b2",
     "details": {"parameter_size": "3.8B", "family": "phi3", "quantization_level": "Q4_0"}},
]

LAYERS = {
    "llama3:8b": [(LICENSE, 1_000_000), (SHARED, 900_000_000),
                  ("sha256:a1-weights", 3_799_000_000)],
    "phi3:mini": [(LICENSE, 1_000_000), (SHARED, 900_000_000),
                  ("sha256:b2-weights", 1_299_000_000)],
}
SHOW_ERRORS: set = set()  # model names whose /api/show returns HTTP 500
LAST_GENERATE: dict = {}  # payload of the most recent /api/generate call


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
            if name in SHOW_ERRORS:
                self._send({"error": f'model "{name}" not found'}, 500)
                return
            self._send({"name": name, "details": MODELS[0]["details"],
                        "layers": [{"digest": d, "size": s, "mediaType": "application/vnd.ollama.image.model"}
                                   for d, s in LAYERS.get(name, [])]})
        elif self.path == "/api/generate":
            LAST_GENERATE.clear()
            LAST_GENERATE.update(payload)
            name = payload.get("model")
            if name not in {m["name"] for m in MODELS}:
                # Mirrors real Ollama: 404 + error body for unknown models.
                self._send({"error": f'model "{name}" not found'}, 404)
                return
            # eval_count / eval_duration drive the benchmark maths.
            self._send({"model": name, "response": "hi",
                        "eval_count": 32, "eval_duration": 1_000_000_000})
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *args):
        pass


@pytest.fixture(autouse=True)
def _reset_show_errors():
    SHOW_ERRORS.clear()
    LAST_GENERATE.clear()
    yield
    SHOW_ERRORS.clear()
    LAST_GENERATE.clear()


@pytest.fixture()
def ollama_server():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
