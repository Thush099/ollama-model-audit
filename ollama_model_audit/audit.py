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
    Sizes here are the per-model totals Ollama reports; call `apply_layers` with
    layer data from Ollama's local manifest store to turn them into a real
    on-disk figure.
    """
    cleaned = []
    for m in models or []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        size = m.get("size")
        if size is None:
            size = 0
        elif isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"invalid size for {m['name']!r}: {size!r}")
        details = m.get("details") or {}
        cleaned.append(
            {
                "name": m["name"],
                "size": size,
                "parameter_size": details.get("parameter_size", ""),
                "family": details.get("family", ""),
                "quantization": details.get("quantization_level", ""),
                "measured": False,
                "reclaimable_bytes": None,
            }
        )
    cleaned.sort(key=lambda m: m["size"], reverse=True)
    total = sum(m["size"] for m in cleaned)
    return {
        "count": len(cleaned),
        "total_bytes": total,
        "total_human": human_bytes(total),
        "shared_bytes": 0,
        "has_layer_sizes": False,
        "all_measured": False,
        "models": cleaned,
        "largest": cleaned[0] if cleaned else None,
    }


def apply_layers(result: dict, layers_by_model: dict) -> dict:
    """Replace summed model sizes with the real on-disk footprint.

    Ollama stores every layer as one content-addressed blob, so models that share
    a base (a bare model and its variants, or every download reusing the same
    license file) store those layers once. Summing per-model sizes charges them
    twice and overstates the disk figure. `layers_by_model` maps model name ->
    [(digest, size)] from local manifests; models missing there keep their
    /api/tags size. Updates and returns `result`.
    """
    blobs: dict = {}
    shared = 0
    owners: dict = {}
    manifest: dict = {}
    for m in result["models"]:
        layers = layers_by_model.get(m["name"]) or []
        if not layers:
            continue
        seen = set()
        model_bytes = 0
        model_layers = []
        for digest, size in layers:
            if digest in seen:
                continue  # a digest listed twice in one manifest is one blob
            seen.add(digest)
            model_bytes += size
            model_layers.append((digest, size))
            owners.setdefault(digest, set()).add(m["name"])
            if digest in blobs:
                shared += size
            else:
                blobs[digest] = size
        manifest[m["name"]] = model_layers
        m["size"] = model_bytes
        m["measured"] = True
    for m in result["models"]:
        if m["measured"]:
            m["reclaimable_bytes"] = sum(
                size for digest, size in manifest[m["name"]] if len(owners[digest]) == 1
            )
    fallback = sum(m["size"] for m in result["models"] if not m["measured"] and m["size"] > 0)
    disk = sum(blobs.values()) + fallback
    result["total_bytes"] = disk
    result["total_human"] = human_bytes(disk)
    result["shared_bytes"] = shared
    result["has_layer_sizes"] = bool(blobs)
    result["all_measured"] = all(m["measured"] for m in result["models"])
    result["models"].sort(key=lambda m: m["size"], reverse=True)
    result["largest"] = result["models"][0] if result["models"] else None
    return result


def suggestions(audit_result: dict) -> list:
    """Plain-language recommendations based on the audit (e.g. disk hogs)."""
    out = []
    total = audit_result["total_bytes"]
    models = audit_result["models"]
    if not models:
        out.append("No local models found — pull one with `ollama pull <model>`.")
        return out
    if not audit_result.get("has_layer_sizes", False):
        # Without local manifest data these are per-model totals, not disk usage:
        # shared layers are counted once per model and removing one model frees
        # only its unshared blobs. A "your disk" percentage would be wrong.
        out.append(
            "Sizes are per-model totals from /api/tags — models sharing a base "
            "count their shared layers once each, so this is not exact disk usage."
        )
        return out
    if any(not m["measured"] for m in models):
        out.append(
            "Some models had no local manifest; disk percentages and removal "
            "savings are omitted because shared layers are unknown."
        )
        return out
    # Flag models whose *unique* blobs are worth more than half the disk. Using
    # m["size"] would overstate the saving when much of the model is shared.
    for m in models:
        reclaimable = m.get("reclaimable_bytes") or 0
        if total > 0 and reclaimable * 2 > total:
            out.append(
                f"`{m['name']}` is {human_bytes(m['size'])} of model sizes; removing it "
                f"frees {human_bytes(reclaimable)} ({reclaimable * 100 // total}% of "
                f"your model disk) — `ollama rm {m['name']}` if you no longer need it."
            )
    if total > 20 * 1024**3:
        out.append(
            f"Models take {human_bytes(total)} of disk. Review with `ollama list` "
            "and delete unused ones to reclaim space."
        )
    return out
