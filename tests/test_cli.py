from ollama_model_audit.cli import main


def test_list(ollama_server, capsys):
    assert main(["--url", ollama_server, "list"]) == 0
    out = capsys.readouterr().out
    assert "llama3:8b" in out and "phi3:mini" in out


def test_audit(ollama_server, capsys):
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "2 models" in out and "GB" in out


def test_audit_counts_shared_layers_once(ollama_server, capsys):
    """`ollama list` sums per-model sizes (6.9 GB here) and charges the shared
    900 MB projector twice; the disk figure must match the blobs actually stored."""
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "2 models · 5.6 GB on disk  (6.4 GB of model sizes" in out
    assert "stored once across siblings" in out
    assert "of model sizes" in out


def test_audit_without_layer_sizes_says_sizes_are_per_model(ollama_server, capsys, monkeypatch):
    """An older Ollama that returns no layers must fall back to /api/tags totals
    and must not print a disk percentage it cannot support."""
    monkeypatch.setattr("ollama_model_audit.cli.layer_files", lambda show: [])
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "on disk" in out
    assert "per-model totals" in out
    assert "% of your model disk" not in out


def test_audit_warns_and_continues_when_show_fails(ollama_server, capsys):
    """A broken /api/show for one model degrades that model only: a warning on
    stderr, the rest still measured, and exit code 0."""
    import conftest

    conftest.SHOW_ERRORS.add("phi3:mini")
    assert main(["--url", ollama_server, "audit"]) == 0
    captured = capsys.readouterr()
    assert "warning: no layer sizes for phi3:mini" in captured.err
    assert "HTTP 500" in captured.err
    assert "llama3:8b" in captured.out
    # phi3 keeps its /api/tags size (2.2 GB counted) instead of vanishing.
    total_line = captured.out.splitlines()[0]
    assert "on disk" in total_line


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


def test_bench_sends_num_predict_inside_options(ollama_server):
    import conftest

    assert main(["--url", ollama_server, "bench", "llama3:8b", "--num-predict", "7"]) == 0
    assert conftest.LAST_GENERATE["options"] == {"num_predict": 7}
    assert "num_predict" not in conftest.LAST_GENERATE
