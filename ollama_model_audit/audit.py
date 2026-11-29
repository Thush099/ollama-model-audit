"""Pure analysis of Ollama model metadata — no network, fully testable."""
from __future__ import annotations


def human_bytes(n) -> str:
    """Format a byte count with sensible units (B/KB/MB/GB/TB)."""
    b = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(b) < 1024 or unit == "TB":
            return f"{b:.0f} {unit}" if unit in ("B", "KB") else f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} TB"


def audit(models: list) -> dict:
    """Summarise a list of Ollama models: totals, largest, and cleanup candidates.

    `models` is the list from `/api/tags` (each with `name`, `size`, `details`).
    """
    cleaned = []
    for m in models or []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        size = int(m.get("size") or 0)
        details = m.get("details") or {}
        cleaned.append({
            "name": m["name"],
            "size": size,
            "parameter_size": details.get("parameter_size", ""),
            "family": details.get("family", ""),
            "quantization": details.get("quantization_level", ""),
        })
    cleaned.sort(key=lambda m: m["size"], reverse=True)
    total = sum(m["size"] for m in cleaned)
    return {
        "count": len(cleaned),
        "total_bytes": total,
        "total_human": human_bytes(total),
        "models": cleaned,
        "largest": cleaned[0] if cleaned else None,
    }


def suggestions(audit_result: dict) -> list:
    """Plain-language recommendations based on the audit (e.g. disk hogs)."""
    out = []
    total = audit_result["total_bytes"]
    models = audit_result["models"]
    if not models:
        out.append("No local models found — pull one with `ollama pull <model>`.")
        return out
    # Any model taking up more than half of the total footprint is worth a look.
    for m in models:
        if total > 0 and m["size"] / total > 0.5:
            out.append(
                f"`{m['name']}` alone uses {human_bytes(m['size'])} "
                f"({m['size'] * 100 // total}% of your model disk) — remove it with "
                f"`ollama rm {m['name']}` if you no longer need it."
            )
    if total > 20 * 1024 ** 3:
        out.append(
            f"Models take {human_bytes(total)} of disk. Review with `ollama list` "
            "and delete unused ones to reclaim space."
        )
    return out
