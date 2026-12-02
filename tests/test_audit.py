from ollama_model_audit.audit import (
    apply_layers,
    audit,
    human_bytes,
    layer_files,
    suggestions,
)


def test_human_bytes_units():
    assert human_bytes(0) == "0 B"
    assert human_bytes(512) == "512 B"
    assert human_bytes(2_200_000_000).endswith("GB")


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
    result = audit([{"name": "huge", "size": 30_000_000_000, "details": {}},
                    {"name": "tiny", "size": 100, "details": {}}])
    apply_layers(result, {"huge": [("d1", 30_000_000_000)], "tiny": [("d2", 100)]})
    tips = suggestions(result)
    assert any("huge" in t for t in tips)


def test_suggestions_empty():
    assert any("No local models" in t for t in suggestions(audit([])))


def test_suggestions_without_layer_data_do_not_claim_shared_disk():
    """Without /api/show the sizes are per-model totals; a "69% of your disk"
    claim and a `ollama rm` saving are wrong when layers are shared."""
    result = audit([{"name": "a", "size": 69_000_000, "details": {}},
                    {"name": "b", "size": 31_000_000, "details": {}}])
    tips = suggestions(result)
    assert not any("% of your model disk" in t for t in tips)
    assert any("per-model totals" in t for t in tips)


def test_layer_files_skips_bad_entries():
    show = {"layers": [
        {"digest": "d1", "size": 10},
        {"digest": "d2", "size": 0},
        {"size": 20},
        "not-a-layer",
        {"digest": "d3", "size": "oops"},
    ]}
    assert layer_files(show) == [("d1", 10)]
    assert layer_files({}) == [] and layer_files({"layers": None}) == []


def test_apply_layers_counts_shared_blobs_once():
    result = audit([{"name": "base", "size": 1_000, "details": {}},
                    {"name": "variant", "size": 1_400, "details": {}}])
    assert result["total_bytes"] == 2_400  # double-counts the shared 400
    apply_layers(result, {
        "base": [("shared", 400), ("base-w", 600)],
        "variant": [("shared", 400), ("var-w", 600)],
    })
    assert result["total_bytes"] == 1_600  # 400 shared + 1200 unique
    assert result["shared_bytes"] == 400
    assert result["has_layer_sizes"] is True


def test_apply_layers_ignores_a_digest_listed_twice_in_one_manifest():
    result = audit([{"name": "m", "size": 999, "details": {}}])
    apply_layers(result, {"m": [("d", 10), ("d", 10)]})
    assert result["total_bytes"] == 10
    assert result["shared_bytes"] == 0


def test_apply_layers_falls_back_for_unmeasured_models():
    result = audit([{"name": "seen", "size": 500, "details": {}},
                    {"name": "unseen", "size": 700, "details": {}}])
    apply_layers(result, {"seen": [("s1", 400), ("s2", 100)]})
    assert result["total_bytes"] == 1_200  # 500 measured + 700 from /api/tags
    assert [m["name"] for m in result["models"]] == ["unseen", "seen"]
