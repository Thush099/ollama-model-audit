from ollama_model_audit.audit import audit, human_bytes, suggestions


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
    tips = suggestions(result)
    assert any("huge" in t for t in tips)


def test_suggestions_empty():
    assert any("No local models" in t for t in suggestions(audit([])))
