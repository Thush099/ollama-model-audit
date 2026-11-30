"""A mock Ollama REST API so tests never need a real Ollama server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

MODELS = [
    {"name": "llama3:8b", "size": 4_700_000_000, "digest": "a1",
     "details": {"parameter_size": "8B", "family": "llama", "quantization_level": "Q4_0"}},
    {"name": "phi3:mini", "size": 2_200_000_000, "digest": "b2",
     "details": {"parameter_size": "3.8B", "family": "phi3", "quantization_level": "Q4_0"}},
]


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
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
            self._send({"name": payload.get("name"), "details": MODELS[0]["details"]})
        elif self.path == "/api/generate":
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


@pytest.fixture()
def ollama_server():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
