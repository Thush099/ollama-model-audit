import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ollama_model_audit.client import OllamaClient, OllamaError


class _Server(BaseHTTPRequestHandler):
    status = 200
    body = b"{}"

    def do_POST(self):
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


def _serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_http_error_surfaces_server_message():
    class H(_Server):
        status = 404
        body = json.dumps({"error": 'model "x" not found'}).encode()

    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="HTTP 404.*x. not found"):
            OllamaClient(url).generate("x", "hi")
    finally:
        srv.shutdown()


def test_http_error_with_non_json_body():
    class H(_Server):
        status = 500
        body = b"upstream exploded"

    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="HTTP 500") as ei:
            OllamaClient(url).generate("x", "hi")
        assert "could not reach" not in str(ei.value)
    finally:
        srv.shutdown()


def test_connection_refused_still_says_reachable_hint():
    # Port 1: nothing listening -> URLError, message unchanged.
    with pytest.raises(OllamaError, match="is `ollama serve` running"):
        OllamaClient("http://127.0.0.1:1").tags()


def test_generate_uses_long_timeout():
    # A 30 s default would break real CPU benchmarks.
    assert OllamaClient.generate_timeout >= 300
