import hashlib
import json
import os
from pathlib import Path

import pytest

from ollama_model_audit.store import (
    StoreError,
    is_local_url,
    layers_for_model,
    manifest_candidates,
    models_root,
    parse_model_name,
    read_manifest_layers,
)


def _digest(tag):
    return "sha256:" + hashlib.sha256(tag.encode()).hexdigest()


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _manifest(name, layers, config=True):
    payload = {"schemaVersion": 2, "layers": layers}
    if config:
        payload["config"] = {"digest": _digest("cfg"), "size": 5}
    return payload


def test_parse_model_name_defaults():
    assert parse_model_name("llama3") == ("registry.ollama.ai", "library", "llama3", "latest")
    assert parse_model_name("llama3:8b") == ("registry.ollama.ai", "library", "llama3", "8b")
    assert parse_model_name("team/model:q4") == ("registry.ollama.ai", "team", "model", "q4")
    assert parse_model_name("ollama.com/team/model") == ("ollama.com", "team", "model", "latest")


def test_parse_host_port_does_not_eat_the_tag():
    assert parse_model_name("registry.example:5000/team/model") == (
        "registry.example:5000",
        "team",
        "model",
        "latest",
    )
    assert parse_model_name("registry.example:5000/team/model:q4") == (
        "registry.example:5000",
        "team",
        "model",
        "q4",
    )


@pytest.mark.parametrize(
    "name",
    [
        "",
        "a/b/c/d",
        "../evil",
        "a/../b",
        "/abs",
        "a:b/c",
        "a\\b",
        "llama3:",
        ":tag",
        "llama3@sha256:" + "a" * 64,
    ],
)
def test_parse_model_name_rejects_unsafe_names(name):
    with pytest.raises(StoreError):
        parse_model_name(name)


def test_manifest_candidates_prefer_v2_and_cover_public_hosts(tmp_path):
    paths = list(manifest_candidates("llama3:8b", tmp_path))
    assert paths[0] == (tmp_path / "manifests-v2" / "ollama.com" / "library" / "llama3" / "8b")
    assert any(
        p.relative_to(tmp_path).parts[:2] == ("manifests", "registry.ollama.ai") for p in paths
    )
    assert any(p.relative_to(tmp_path).parts[:2] == ("manifests", "ollama.com") for p in paths)
    assert list(manifest_candidates("ollama.com/team/model", tmp_path))[1].relative_to(
        tmp_path
    ).parts[:2] == ("manifests", "ollama.com")


def test_manifest_candidates_encode_custom_host_port(tmp_path):
    paths = list(manifest_candidates("registry.example:5000/team/model:q4", tmp_path))
    assert "registry.example%3A5000" in paths[0].parts
    if os.name != "nt":
        assert any("registry.example:5000" in p.parts for p in paths)


def test_layers_for_model_reads_config_and_valid_layers(tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    _write(
        path,
        _manifest(
            "llama3:8b",
            [
                {"digest": _digest("a"), "size": 10},
                {"digest": _digest("b"), "size": 0},
                {"digest": _digest("c"), "size": 20},
                {"digest": _digest("a"), "size": 10},
                {"digest": "not-a-digest", "size": 30},
                "not-a-layer",
                {"digest": _digest("d"), "size": "oops"},
            ],
        ),
    )
    assert layers_for_model("llama3:8b", tmp_path) == [
        (_digest("cfg"), 5),
        (_digest("a"), 10),
        (_digest("c"), 20),
    ]


def test_read_manifest_infers_models_root(tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    _write(path, _manifest("llama3:8b", [{"digest": _digest("a"), "size": 10}]))
    assert read_manifest_layers(path) == [(_digest("cfg"), 5), (_digest("a"), 10)]


def test_layers_for_model_falls_back_to_legacy_path(tmp_path):
    legacy = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "llama3" / "8b"
    _write(legacy, _manifest("llama3:8b", [{"digest": _digest("a"), "size": 10}], config=False))
    assert layers_for_model("llama3:8b", tmp_path) == [(_digest("a"), 10)]


def test_layers_for_model_missing_manifest(tmp_path):
    with pytest.raises(StoreError, match="no local manifest"):
        layers_for_model("missing:latest", tmp_path)


def test_layers_for_model_resolves_manifest_list_reference(tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    child_digest = _digest("1")
    _write(
        tmp_path / "blobs" / ("sha256-" + child_digest[7:]),
        {
            "schemaVersion": 2,
            "config": {"digest": _digest("cfg"), "size": 5},
            "layers": [{"digest": _digest("a"), "size": 10}],
        },
    )
    _write(
        path,
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": child_digest,
                    "size": 999,
                    "runner": "llama.cpp",
                }
            ],
        },
    )
    assert layers_for_model("llama3:8b", tmp_path) == [(_digest("cfg"), 5), (_digest("a"), 10)]


def test_manifest_list_dedupes_inline_children_and_skips_missing_refs(tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    shared = {"digest": _digest("shared"), "size": 10}
    _write(
        path,
        {
            "schemaVersion": 2,
            "manifests": [
                {"config": {"digest": _digest("cfg1"), "size": 5}, "layers": [shared]},
                {"config": {"digest": _digest("cfg2"), "size": 5}, "layers": [shared]},
                {"digest": _digest("missing"), "size": 999},
            ],
        },
    )
    assert layers_for_model("llama3:8b", tmp_path) == [
        (_digest("cfg1"), 5),
        (_digest("shared"), 10),
        (_digest("cfg2"), 5),
    ]


def test_manifest_list_rejects_nested_lists(tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    child_digest = _digest("1")
    _write(
        tmp_path / "blobs" / ("sha256-" + child_digest[7:]),
        {
            "manifests": [{"digest": _digest("nested")}],
        },
    )
    _write(path, {"manifests": [{"digest": child_digest}]})
    with pytest.raises(StoreError, match="nested manifest lists"):
        layers_for_model("llama3:8b", tmp_path)


def test_read_manifest_with_empty_list_has_no_layers(tmp_path):
    path = _write(
        tmp_path / "manifest.json",
        {
            "manifests": [{"digest": _digest("a")}],
            "layers": [],
        },
    )
    with pytest.raises(StoreError, match="no layer sizes"):
        read_manifest_layers(path, root=tmp_path)


def test_read_manifest_rejects_invalid_json(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(StoreError, match="invalid manifest JSON"):
        read_manifest_layers(path, root=tmp_path)


def test_manifest_with_infinite_layer_size_is_rejected_cleanly(tmp_path):
    """JSON permits Infinity, but a corrupt size must not escape as OverflowError."""
    path = next(manifest_candidates("llama3:8b", tmp_path))
    _write(
        path,
        {
            "schemaVersion": 2,
            "layers": [{"digest": _digest("a"), "size": float("inf")}],
        },
    )
    with pytest.raises(StoreError, match="no layer sizes"):
        read_manifest_layers(path, tmp_path)


@pytest.mark.parametrize("size", [True, 1.9, "12"])
def test_manifest_rejects_non_integer_layer_sizes(size, tmp_path):
    path = next(manifest_candidates("llama3:8b", tmp_path))
    _write(
        path,
        {
            "schemaVersion": 2,
            "layers": [{"digest": _digest("a"), "size": size}],
        },
    )
    with pytest.raises(StoreError, match="no layer sizes"):
        read_manifest_layers(path, tmp_path)


def test_models_root_respects_ollama_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "custom"))
    assert models_root() == tmp_path / "custom"
    monkeypatch.delenv("OLLAMA_MODELS")
    assert models_root() == Path.home() / ".ollama" / "models"


def test_is_local_url():
    assert is_local_url("http://127.0.0.1:11434")
    assert is_local_url("http://localhost:11434")
    assert is_local_url("http://[::1]:11434")
    assert is_local_url("http://0.0.0.0:11434")
    assert not is_local_url("http://192.168.1.5:11434")
    assert not is_local_url("https://ollama.example.com")
