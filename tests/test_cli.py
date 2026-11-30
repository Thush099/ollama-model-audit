from ollama_model_audit.cli import main


def test_list(ollama_server, capsys):
    assert main(["--url", ollama_server, "list"]) == 0
    out = capsys.readouterr().out
    assert "llama3:8b" in out and "phi3:mini" in out


def test_audit(ollama_server, capsys):
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "2 models" in out and "GB" in out


def test_bench(ollama_server, capsys):
    assert main(["--url", ollama_server, "bench", "llama3:8b"]) == 0
    assert "32.0 tokens/sec" in capsys.readouterr().out


def test_unreachable_ollama_exits_2(capsys):
    assert main(["--url", "http://127.0.0.1:1", "list"]) == 2
    assert "could not reach Ollama" in capsys.readouterr().err


def test_bench_unknown_model_surfaces_server_error(ollama_server, capsys):
    """A reachable Ollama that 404s must report its own error, not 'is ollama
    serve running?'."""
    assert main(["--url", ollama_server, "bench", "nonexistent:7b"]) == 2
    err = capsys.readouterr().err
    assert "HTTP 404" in err and 'model "nonexistent:7b" not found' in err
    assert "is `ollama serve` running" not in err


def test_audit_singular_model_wording(ollama_server, capsys, monkeypatch):
    """1 model prints '1 model', not '1 models'."""
    monkeypatch.setattr(
        "ollama_model_audit.client.OllamaClient.tags",
        lambda self: [
            {"name": "solo:latest", "size": 5 * 1024**3,
             "details": {"parameter_size": "8B"}}
        ],
    )
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "1 model ·" in out and "1 models" not in out
