"""Read layer sizes from Ollama's local, content-addressed model store."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_HOST = "registry.ollama.ai"
CANONICAL_HOST = "ollama.com"
DEFAULT_NAMESPACE = "library"
DEFAULT_TAG = "latest"

_DIGEST_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$")


class StoreError(RuntimeError):
    """Raised when a local model manifest cannot be located or read."""


def models_root() -> Path:
    """Return Ollama's model store (the directory containing manifests/ and blobs/)."""
    configured = os.environ.get("OLLAMA_MODELS")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".ollama" / "models"


def is_local_url(url: str) -> bool:
    """True when the API host is this machine, so its manifest store is readable."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def _split_tag(reference: str) -> tuple[str, str]:
    # A colon before the last slash belongs to a registry host:port, not a tag.
    slash = reference.rfind("/")
    colon = reference.rfind(":")
    if colon > slash:
        return reference[:colon], reference[colon + 1 :]
    return reference, DEFAULT_TAG


def _checked_part(part: str, label: str) -> str:
    if not part or part in {".", ".."} or "\\" in part or "\x00" in part:
        raise StoreError(f"invalid {label} in model name: {part!r}")
    if label != "host" and ":" in part:
        raise StoreError(f"invalid {label} in model name: {part!r}")
    return part


def parse_model_name(name: str) -> tuple[str, str, str, str]:
    """Split an Ollama model name into (host, namespace, model, tag).

    Ollama accepts ``model``, ``namespace/model``, and
    ``host/namespace/model``, each with an optional ``:tag``. This mirrors the
    default expansion in Ollama itself so the local manifest path can be found.
    """
    if not isinstance(name, str) or not name.strip():
        raise StoreError("empty model name")
    name = name.strip()
    if "@" in name:
        raise StoreError(f"digest references have no model manifest path: {name!r}")

    repository, tag = _split_tag(name)
    parts = repository.split("/")
    if len(parts) == 1:
        host, namespace, model = DEFAULT_HOST, DEFAULT_NAMESPACE, parts[0]
    elif len(parts) == 2:
        host, namespace, model = DEFAULT_HOST, parts[0], parts[1]
    elif len(parts) == 3:
        host, namespace, model = parts[0], parts[1], parts[2]
    else:
        raise StoreError(f"invalid model name: {name!r}")

    return (
        _checked_part(host, "host"),
        _checked_part(namespace, "namespace"),
        _checked_part(model, "model"),
        _checked_part(tag, "tag"),
    )


def _v2_host(host: str) -> str:
    if host.lower() in {DEFAULT_HOST, CANONICAL_HOST}:
        host = CANONICAL_HOST
    return host.replace(":", "%3A")


def manifest_candidates(name: str, root: Path | None = None):
    """Yield plausible manifest paths, newest layout first, without touching disk."""
    host, namespace, model, tag = parse_model_name(name)
    root = Path(root).expanduser() if root is not None else models_root()

    yield root / "manifests-v2" / _v2_host(host) / namespace / model / tag

    if host.lower() == DEFAULT_HOST:
        hosts = (DEFAULT_HOST, CANONICAL_HOST)
    elif host.lower() == CANONICAL_HOST:
        hosts = (CANONICAL_HOST, DEFAULT_HOST)
    else:
        hosts = (host,)
    for legacy_host in hosts:
        # The legacy tree cannot represent host:port on Windows; manifests-v2 can.
        if os.name == "nt" and ":" in legacy_host:
            continue
        yield root / "manifests" / legacy_host / namespace / model / tag


def _load_manifest(path: Path, what: str = "manifest") -> dict:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise StoreError(f"could not read {what} {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StoreError(f"invalid {what} JSON in {path}") from exc
    if not isinstance(data, dict):
        raise StoreError(f"{what} is not a JSON object: {path}")
    return data


def _infer_root(path: Path) -> Path:
    for parent in Path(path).parents:
        if parent.name in {"manifests", "manifests-v2"}:
            return parent.parent
    raise StoreError(f"cannot infer Ollama models root from {path}")


def _blob_path(root: Path, digest: str) -> Path:
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise StoreError(f"invalid blob digest: {digest!r}")
    return Path(root) / "blobs" / f"sha256-{digest[7:].lower()}"


def _valid_layers(data: dict) -> list[tuple[str, int]]:
    entries = []
    config = data.get("config")
    if isinstance(config, dict):
        entries.append(config)
    layers = data.get("layers")
    if isinstance(layers, list):
        entries.extend(layers)

    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for layer in entries:
        if not isinstance(layer, dict):
            continue
        digest = layer.get("digest")
        if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
            continue
        try:
            size = int(layer.get("size") or 0)
        except (TypeError, ValueError, OverflowError):
            # A corrupt JSON manifest can carry a non-finite size (Infinity);
            # int() raises OverflowError rather than ValueError for it.
            continue
        if size <= 0 or digest in seen:
            continue
        seen.add(digest)
        out.append((digest, size))
    return out


def _layers_from_manifest(data: dict, root: Path, resolving: frozenset = frozenset()):
    children = data.get("manifests")
    if isinstance(children, list) and children:
        out: list[tuple[str, int]] = []
        seen: set[str] = set()
        for child in children:
            if not isinstance(child, dict):
                continue
            # Full child manifests are embedded directly; newer stores use a
            # digest-only reference to a manifest blob in blobs/sha256-*.
            if child.get("config") or child.get("layers"):
                layers = _valid_layers(child)
            else:
                digest = child.get("digest")
                if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
                    continue
                blob = _blob_path(root, digest)
                if not blob.is_file():
                    continue  # this runner was not downloaded
                child_data = _load_manifest(blob, "manifest blob")
                if child_data.get("manifests"):
                    raise StoreError("nested manifest lists are not supported")
                layers = _valid_layers(child_data)
            for digest, size in layers:
                if digest not in seen:
                    seen.add(digest)
                    out.append((digest, size))
        return out

    layers = _valid_layers(data)
    if layers:
        return layers

    # A few migration paths leave a digest-only reference at the named path.
    digest = data.get("digest")
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        return []
    if digest in resolving:
        raise StoreError(f"manifest reference cycle at {digest}")
    blob = _blob_path(root, digest)
    if not blob.is_file():
        raise StoreError(f"referenced manifest blob is missing: {digest}")
    child = _load_manifest(blob, "manifest blob")
    if child.get("manifests"):
        raise StoreError("nested manifest lists are not supported")
    return _layers_from_manifest(child, root, resolving | {digest})


def read_manifest_layers(path: Path, root: Path | None = None) -> list[tuple[str, int]]:
    """Read (digest, size) pairs from one Ollama manifest JSON file.

    Manifest lists are followed: full inline children and digest-only child
    references are both supported, and their blobs are deduplicated globally.
    """
    path = Path(path)
    root = Path(root).expanduser() if root is not None else _infer_root(path)
    data = _load_manifest(path)
    layers = _layers_from_manifest(data, root)
    if not layers:
        raise StoreError(f"manifest has no layer sizes: {path}")
    return layers


def layers_for_model(name: str, root: Path | None = None) -> list[tuple[str, int]]:
    """Return one local model's blobs, or raise StoreError when it is not measurable."""
    root = Path(root).expanduser() if root is not None else models_root()
    for candidate in manifest_candidates(name, root):
        if candidate.is_file():
            return read_manifest_layers(candidate, root)
    raise StoreError(f"no local manifest for {name}")
