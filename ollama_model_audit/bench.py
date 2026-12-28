"""Benchmark helpers built on Ollama's own generation metrics (no client timing)."""

from __future__ import annotations

import math


def tokens_per_second(eval_count, eval_duration_ns) -> float:
    """Tokens/sec from Ollama's eval_count and eval_duration (nanoseconds)."""
    count = float(eval_count or 0)
    duration = float(eval_duration_ns or 0)
    if duration <= 0:
        return 0.0
    return count / (duration / 1e9)


def _metric(response: dict, key: str) -> float:
    """Read one required numeric generation metric, rejecting malformed values."""
    if key not in response or response[key] is None:
        raise ValueError(f"missing {key}")
    value = response[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a finite number") from None
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{key} must be a non-negative finite number")
    return numeric


def summarize_bench(response: dict) -> dict:
    """Turn a `/api/generate` response into a small benchmark summary.

    Ollama reports generation metrics as JSON numbers. A malformed response
    (missing fields, strings, booleans, or non-finite values) raises ValueError
    so the CLI can report it instead of crashing in int()/float().
    """
    if not isinstance(response, dict):
        raise ValueError("generation response must be a JSON object")
    count = _metric(response, "eval_count")
    duration = _metric(response, "eval_duration")
    tps = tokens_per_second(count, duration)
    return {
        "model": response.get("model", ""),
        "eval_count": int(count),
        "eval_duration_ms": round(duration / 1e6, 1),
        "tokens_per_second": round(tps, 2),
    }
