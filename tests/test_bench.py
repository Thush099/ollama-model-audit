import pytest

from ollama_model_audit.bench import summarize_bench, tokens_per_second


def test_tokens_per_second():
    assert tokens_per_second(32, 1_000_000_000) == 32.0
    assert tokens_per_second(0, 0) == 0.0
    assert tokens_per_second(10, 500_000_000) == 20.0


def test_summarize_bench():
    summary = summarize_bench(
        {
            "model": "llama3:8b",
            "eval_count": 32,
            "eval_duration": 1_000_000_000,
        }
    )
    assert summary["tokens_per_second"] == 32.0
    assert summary["eval_duration_ms"] == 1000.0


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"model": "m", "eval_count": "oops", "eval_duration": 1}, "eval_count"),
        ({"model": "m", "eval_count": 3, "eval_duration": "oops"}, "eval_duration"),
        ({"model": "m", "eval_count": True, "eval_duration": 1}, "eval_count"),
        ({"model": "m", "eval_count": 3, "eval_duration": True}, "eval_duration"),
        ({"model": "m", "eval_count": -1, "eval_duration": 1}, "eval_count"),
        ({"model": "m", "eval_count": 3, "eval_duration": -1}, "eval_duration"),
        ({"model": "m", "eval_count": 3, "eval_duration": float("nan")}, "eval_duration"),
        ({"model": "m", "eval_count": 3, "eval_duration": float("inf")}, "eval_duration"),
        ({"model": "m"}, "eval_count"),
        ({"model": "m", "eval_count": 3}, "eval_duration"),
        ({"model": "m", "eval_count": 10**400, "eval_duration": 1}, "eval_count"),
    ],
)
def test_summarize_bench_rejects_malformed_metrics(payload, field):
    with pytest.raises(ValueError, match=field):
        summarize_bench(payload)


def test_summarize_bench_rejects_non_object_response():
    with pytest.raises(ValueError, match="JSON object"):
        summarize_bench([])
