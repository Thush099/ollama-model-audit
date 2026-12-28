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

    do_GET = do_POST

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


def test_connection_closed_mid_response_is_a_clean_error():
    class H(_Server):
        def do_POST(self):
            self.close_connection = True
            self.connection.close()

    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="could not reach Ollama"):
            OllamaClient(url).generate("x", "hi")
    finally:
        srv.shutdown()


def test_truncated_response_is_a_clean_error():
    class H(_Server):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"models": [')

    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="could not reach Ollama"):
            OllamaClient(url).generate("x", "hi")
    finally:
        srv.shutdown()


def test_invalid_url_is_a_clean_error():
    with pytest.raises(OllamaError, match="invalid Ollama URL"):
        OllamaClient("not-a-url").tags()


def test_connection_refused_still_says_reachable_hint():
    # Port 1: nothing listening -> URLError, message unchanged.
    with pytest.raises(OllamaError, match="is `ollama serve` running"):
        OllamaClient("http://127.0.0.1:1").tags()


def test_non_utf8_response_is_a_clean_error():
    class H(_Server):
        body = b'{"models": ["\xff"]}'

    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="invalid UTF-8"):
            OllamaClient(url).tags()
    finally:
        srv.shutdown()


@pytest.mark.parametrize("body", [b"[]", b"null", b'"ok"'])
def test_non_object_response_is_a_clean_error(body):
    class H(_Server):
        pass

    H.body = body
    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="unexpected JSON payload"):
            OllamaClient(url).generate("m", "hi")
    finally:
        srv.shutdown()


@pytest.mark.parametrize(
    "body",
    [
        b'{"models": {"name": "x"}}',
        b'{"models": {}}',
        b'{"models": ""}',
    ],
)
def test_tags_rejects_non_list_models(body):
    class H(_Server):
        pass

    H.body = body
    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match="invalid model list"):
            OllamaClient(url).tags()
    finally:
        srv.shutdown()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (["not", "a", "model"], "invalid model entry"),
        ({"name": None, "size": 1}, "without a name"),
        ({"name": 7, "size": 1}, "without a name"),
        ({"name": "x", "size": [1]}, "invalid size"),
        ({"name": "x", "size": "1"}, "invalid size"),
        ({"name": "x", "size": 1.9}, "invalid size"),
        ({"name": "x", "size": -1}, "invalid size"),
        ({"name": "x", "size": 1, "details": "oops"}, "invalid details"),
        ({"name": "x", "size": 1, "details": []}, "invalid details"),
    ],
)
def test_tags_rejects_malformed_model_entries(entry, message):
    class H(_Server):
        pass

    H.body = json.dumps({"models": [entry]}).encode()
    srv, url = _serve(H)
    try:
        with pytest.raises(OllamaError, match=message):
            OllamaClient(url).tags()
    finally:
        srv.shutdown()


def test_tags_accepts_missing_optional_fields():
    class H(_Server):
        body = b'{"models": [{"name": "x"}]}'

    srv, url = _serve(H)
    try:
        assert OllamaClient(url).tags() == [{"name": "x"}]
    finally:
        srv.shutdown()


def test_generate_uses_long_timeout():
    # A 30 s default would break real CPU benchmarks.
    assert OllamaClient.generate_timeout >= 300


def test_generate_sends_parameters_under_options():
    # Ollama ignores top-level generation parameters; `num_predict` must live
    # inside the `options` object or the server generates until it stops.
    seen = {}

    class H(_Server):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            seen.update(json.loads(self.rfile.read(length)))
            super().do_POST()

    srv, url = _serve(H)
    try:
        OllamaClient(url).generate("m", "hi", num_predict=5)
    finally:
        srv.shutdown()

    assert seen["options"] == {"num_predict": 5}
    assert "num_predict" not in seen
    assert seen["stream"] is False
