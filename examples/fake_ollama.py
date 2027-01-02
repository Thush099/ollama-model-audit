"""A stand-in Ollama server with made-up models, for trying the CLI without Ollama.

Run it, then use the two lines it prints in another terminal. It listens on
127.0.0.1 only and keeps its small manifest store in a temporary directory.
"""

import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

GB = 1024**3


def blob(name: str, size: float) -> dict:
    return {"digest": "sha256:" + name.encode().hex().ljust(64, "0"), "size": int(size)}


# chat-base, chat-support and chat-legal are one set of weights with different prompts.
WEIGHTS = blob("chat-weights", 7.4 * GB)
MODELS = {
    "chat-base:12b": ("12B", [WEIGHTS]),
    "chat-support:12b": ("12B", [WEIGHTS, blob("support-prompt", 2048)]),
    "chat-legal:12b": ("12B", [WEIGHTS, blob("legal-prompt", 4096)]),
    "coder:30b": ("30B", [blob("coder-weights", 17.3 * GB)]),
    "embedder:latest": ("137M", [blob("embedder-weights", 0.3 * GB)]),
}


def tags() -> list:
    return [
        {
            "name": name,
            "size": sum(layer["size"] for layer in layers),
            "details": {"parameter_size": params, "family": "demo", "quantization_level": "Q4_0"},
        }
        for name, (params, layers) in MODELS.items()
    ]


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send({"models": tags()})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request.get("model") not in MODELS:
            self._send({"error": f"model '{request.get('model')}' not found"}, 404)
            return
        count = request["options"]["num_predict"]
        # An invented speed of 40 tokens per second.
        self._send(
            {"model": request["model"], "eval_count": count, "eval_duration": count * 25_000_000}
        )

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11500
    with tempfile.TemporaryDirectory() as root:
        for name, (_, layers) in MODELS.items():
            model, tag = name.split(":")
            path = Path(root, "manifests/registry.ollama.ai/library", model, tag)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"schemaVersion": 2, "layers": layers}), encoding="utf-8")
        server = HTTPServer(("127.0.0.1", port), Handler)
        print(f"export OLLAMA_MODELS={root}", flush=True)
        print(f"ollama-model-audit --url http://127.0.0.1:{port} audit", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
