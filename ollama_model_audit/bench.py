"""Benchmark helpers built on Ollama's own generation metrics (no client timing)."""
from __future__ import annotations


def tokens_per_second(eval_count, eval_duration_ns) -> float:
    """Tokens/sec from Ollama's eval_count and eval_duration (nanoseconds)."""
    count = float(eval_count or 0)
    duration = float(eval_duration_ns or 0)
    if duration <= 0:
        return 0.0
    return count / (duration / 1e9)


def summarize_bench(response: dict) -> dict:
    """Turn a `/api/generate` response into a small benchmark summary."""
    tps = tokens_per_second(response.get("eval_count"), response.get("eval_duration"))
    return {
        "model": response.get("model", ""),
        "eval_count": int(response.get("eval_count") or 0),
        "eval_duration_ms": round(float(response.get("eval_duration") or 0) / 1e6, 1),
        "tokens_per_second": round(tps, 2),
    }
