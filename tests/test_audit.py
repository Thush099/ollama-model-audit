from ollama_model_audit.audit import (
    apply_layers,
    audit,
    human_bytes,
    suggestions,
)


def test_human_bytes_units():
    assert human_bytes(0) == "0 B"
    assert human_bytes(512) == "512 B"
    assert human_bytes(2_200_000_000).endswith("GB")


def test_audit_rejects_non_integer_byte_sizes():
    import pytest

    for size in (1024.9, True):
        with pytest.raises(ValueError, match="size"):
            audit([{"name": "model", "size": size, "details": {}}])


def test_audit_totals_and_largest():
    models = [
        {"name": "big", "size": 10_000_000_000, "details": {"parameter_size": "8B"}},
        {"name": "small", "size": 1_000_000_000, "details": {}},
        {"name": "", "size": 5},  # invalid entry is skipped
    ]
    result = audit(models)
    assert result["count"] == 2
    assert result["total_bytes"] == 11_000_000_000
    assert result["largest"]["name"] == "big"
    assert result["models"][0]["name"] == "big"  # sorted by size desc


def test_suggestions_flag_a_dominant_model():
    result = audit(
        [
            {"name": "huge", "size": 30_000_000_000, "details": {}},
            {"name": "tiny", "size": 100, "details": {}},
        ]
    )
    apply_layers(result, {"huge": [("d1", 30_000_000_000)], "tiny": [("d2", 100)]})
    tips = suggestions(result)
    assert any("huge" in t for t in tips)


def test_suggestions_empty():
    assert any("No local models" in t for t in suggestions(audit([])))


def test_suggestions_without_layer_data_do_not_claim_shared_disk():
    """Without local manifests the sizes are per-model totals; a "69% of your
    disk" claim and a `ollama rm` saving are wrong when layers are shared."""
    result = audit(
        [
            {"name": "a", "size": 69_000_000, "details": {}},
            {"name": "b", "size": 31_000_000, "details": {}},
        ]
    )
    tips = suggestions(result)
    assert not any("% of your model disk" in t for t in tips)
    assert any("per-model totals" in t for t in tips)


def test_apply_layers_counts_shared_blobs_once():
    result = audit(
        [
            {"name": "base", "size": 1_000, "details": {}},
            {"name": "variant", "size": 1_400, "details": {}},
        ]
    )
    assert result["total_bytes"] == 2_400  # double-counts the shared 400
    apply_layers(
        result,
        {
            "base": [("shared", 400), ("base-w", 600)],
            "variant": [("shared", 400), ("var-w", 600)],
        },
    )
    assert result["total_bytes"] == 1_600  # 400 shared + 1200 unique
    assert result["shared_bytes"] == 400
    assert result["has_layer_sizes"] is True
    assert result["all_measured"] is True
    assert [m["reclaimable_bytes"] for m in result["models"]] == [600, 600]


def test_shared_bytes_are_savings_not_unique_shared_size():
    result = audit([{"name": str(i), "size": 1_000, "details": {}} for i in range(3)])
    apply_layers(
        result, {name: [("shared", 400), (f"own-{name}", 600)] for name in ("0", "1", "2")}
    )
    # One 400 B blob is stored once, but two extra copies are avoided: 800 B saved.
    assert result["total_bytes"] == 2_200
    assert result["shared_bytes"] == 800
    assert all(m["reclaimable_bytes"] == 600 for m in result["models"])


def test_suggestions_report_reclaimable_bytes_not_full_model_size():
    result = audit(
        [
            {"name": "big", "size": 1_000, "details": {}},
            {"name": "small", "size": 1_000, "details": {}},
        ]
    )
    apply_layers(
        result,
        {
            "big": [("shared", 100), ("big-w", 900)],
            "small": [("shared", 100), ("small-w", 100)],
        },
    )
    tip = next(t for t in suggestions(result) if "big" in t)
    assert "frees 900 B" in tip
    assert "81% of your model disk" in tip


def test_suggestions_do_not_guess_with_unmeasured_models():
    result = audit(
        [
            {"name": "seen", "size": 500, "details": {}},
            {"name": "unseen", "size": 700, "details": {}},
        ]
    )
    apply_layers(result, {"seen": [("s1", 400), ("s2", 100)]})
    tips = suggestions(result)
    assert any("no local manifest" in t for t in tips)
    assert not any("% of your model disk" in t for t in tips)


def test_apply_layers_ignores_a_digest_listed_twice_in_one_manifest():
    result = audit([{"name": "m", "size": 999, "details": {}}])
    apply_layers(result, {"m": [("d", 10), ("d", 10)]})
    assert result["total_bytes"] == 10
    assert result["shared_bytes"] == 0


def test_apply_layers_resorts_by_measured_size():
    result = audit(
        [
            {"name": "tags-big", "size": 1_000, "details": {}},
            {"name": "tags-small", "size": 900, "details": {}},
        ]
    )
    assert result["largest"]["name"] == "tags-big"
    apply_layers(result, {"tags-big": [("a", 100)], "tags-small": [("b", 800)]})
    assert [m["name"] for m in result["models"]] == ["tags-small", "tags-big"]
    assert result["largest"]["name"] == "tags-small"


def test_apply_layers_falls_back_for_unmeasured_models():
    result = audit(
        [
            {"name": "seen", "size": 500, "details": {}},
            {"name": "unseen", "size": 700, "details": {}},
        ]
    )
    apply_layers(result, {"seen": [("s1", 400), ("s2", 100)]})
    assert result["total_bytes"] == 1_200  # 500 measured + 700 from /api/tags
    assert result["all_measured"] is False
    assert [m["name"] for m in result["models"]] == ["unseen", "seen"]
