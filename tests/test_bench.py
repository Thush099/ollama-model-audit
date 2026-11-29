from ollama_model_audit.bench import summarize_bench, tokens_per_second


def test_tokens_per_second():
    assert tokens_per_second(32, 1_000_000_000) == 32.0
    assert tokens_per_second(0, 0) == 0.0
    assert tokens_per_second(10, 500_000_000) == 20.0


def test_summarize_bench():
    summary = summarize_bench({"model": "llama3:8b", "eval_count": 32, "eval_duration": 1_000_000_000})
    assert summary["tokens_per_second"] == 32.0
    assert summary["eval_duration_ms"] == 1000.0
