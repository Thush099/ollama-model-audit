import json

from ollama_model_audit.cli import main


def test_list(ollama_server, capsys):
    assert main(["--url", ollama_server, "list"]) == 0
    out = capsys.readouterr().out
    assert "llama3:8b" in out and "phi3:mini" in out


def test_list_fills_missing_details_from_show(ollama_server, capsys, monkeypatch):
    def tags(_self):
        return [{"name": "llama3:8b", "size": 5 * 1024**3, "details": {}}]

    monkeypatch.setattr("ollama_model_audit.client.OllamaClient.tags", tags)
    assert main(["--url", ollama_server, "list"]) == 0
    out = capsys.readouterr().out
    assert "llama3:8b" in out and "(8B)" in out


def test_list_survives_show_failure(ollama_server, capsys, monkeypatch):
    from ollama_model_audit.client import OllamaError

    monkeypatch.setattr(
        "ollama_model_audit.client.OllamaClient.tags",
        lambda _self: [{"name": "llama3:8b", "size": 5 * 1024**3, "details": {}}],
    )

    def show(_self, _name):
        raise OllamaError("HTTP 404")

    monkeypatch.setattr("ollama_model_audit.client.OllamaClient.show", show)
    assert main(["--url", ollama_server, "list"]) == 0
    captured = capsys.readouterr()
    assert "llama3:8b" in captured.out
    assert "warning: no model details for llama3:8b" in captured.err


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
    assert "saved by shared layers" in out


def test_audit_rejects_malformed_model_entry(ollama_server, capsys, monkeypatch):
    """A bad size must be a clean exit-2 error, not a traceback from int()."""
    import conftest

    monkeypatch.setattr(
        conftest,
        "MODELS",
        [
            {"name": "llama3:8b", "size": [1], "details": {}},
        ],
    )
    assert main(["--url", ollama_server, "audit"]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "invalid size" in err


def test_audit_without_manifests_says_sizes_are_per_model(
    ollama_server, capsys, monkeypatch, tmp_path
):
    """No local manifest store (or a remote server) must fall back to /api/tags
    totals and must not print a disk percentage it cannot support."""
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "missing"))
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "of model sizes" in out
    assert "on disk" not in out
    assert "per-model totals" in out
    assert "% of your model disk" not in out


def test_audit_warns_and_continues_when_one_manifest_is_missing(
    ollama_server, ollama_models, capsys
):
    """A missing manifest degrades that model only: a warning on stderr, the
    rest still measured, and exit code 0."""
    from ollama_model_audit.store import manifest_candidates

    path = next(p for p in manifest_candidates("phi3:mini", ollama_models) if p.is_file())
    path.unlink()
    assert main(["--url", ollama_server, "audit"]) == 0
    captured = capsys.readouterr()
    assert "warning: no layer sizes for phi3:mini" in captured.err
    assert "no local manifest for phi3:mini" in captured.err
    assert "llama3:8b" in captured.out
    # phi3 keeps its /api/tags size instead of vanishing, but the mixed total
    # is marked partial rather than passed off as measured disk usage.
    total_line = captured.out.splitlines()[0]
    assert "on disk (partial)" in total_line


def test_audit_warns_on_manifest_with_infinite_layer_size(ollama_server, ollama_models, capsys):
    """A corrupt manifest size is a warning and fallback, not a traceback."""
    from ollama_model_audit.store import manifest_candidates

    path = next(p for p in manifest_candidates("llama3:8b", ollama_models) if p.is_file())
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "layers": [{"digest": "sha256:" + "a" * 64, "size": float("inf")}],
            }
        ),
        encoding="utf-8",
    )

    assert main(["--url", ollama_server, "audit"]) == 0
    captured = capsys.readouterr()
    assert "warning: no layer sizes for llama3:8b" in captured.err
    assert "on disk (partial)" in captured.out


def test_remote_url_does_not_read_local_manifests(ollama_models, monkeypatch):
    from ollama_model_audit.audit import audit
    from ollama_model_audit.cli import _measure_layers

    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_models))
    result = audit([{"name": "llama3:8b", "size": 100, "details": {}}])
    _measure_layers(result, "http://192.0.2.1:11434")
    assert result["total_bytes"] == 100
    assert result["has_layer_sizes"] is False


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


def test_audit_singular_model_wording(ollama_server, capsys, monkeypatch, tmp_path):
    """1 model prints '1 model', not '1 models'."""
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "missing"))
    monkeypatch.setattr(
        "ollama_model_audit.client.OllamaClient.tags",
        lambda self: [
            {"name": "solo:latest", "size": 5 * 1024**3, "details": {"parameter_size": "8B"}}
        ],
    )
    assert main(["--url", ollama_server, "audit"]) == 0
    out = capsys.readouterr().out
    assert "1 model ·" in out and "1 models" not in out


def test_bench_malformed_metrics_is_a_clean_error(ollama_server, capsys, monkeypatch):
    monkeypatch.setattr(
        "ollama_model_audit.client.OllamaClient.generate",
        lambda *args, **kwargs: {"model": "llama3:8b", "eval_count": "oops", "eval_duration": 1},
    )
    assert main(["--url", ollama_server, "bench", "llama3:8b"]) == 2
    captured = capsys.readouterr()
    assert "malformed generation metrics" in captured.err
    assert "eval_count" in captured.err
    assert "Traceback" not in captured.err


def test_bench_sends_num_predict_inside_options(ollama_server):
    import conftest

    assert main(["--url", ollama_server, "bench", "llama3:8b", "--num-predict", "7"]) == 0
    assert conftest.LAST_GENERATE["options"] == {"num_predict": 7}
    assert "num_predict" not in conftest.LAST_GENERATE
