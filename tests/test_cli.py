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
