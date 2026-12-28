"""Command-line interface: list, audit, and benchmark local Ollama models."""
from __future__ import annotations

import argparse
import logging
import os
import sys

from .audit import apply_layers, audit, human_bytes, suggestions
from .bench import summarize_bench
from .client import OllamaClient, OllamaError
from .store import StoreError, is_local_url, layers_for_model, models_root

logger = logging.getLogger("ollama_model_audit")


def _measure_layers(result: dict, base_url: str) -> None:
    """Fold local manifest layer sizes into the disk totals.

    Ollama's HTTP API does not expose layer digests, so only a local manifest
    store can provide them. Failures are warnings on stderr, not fatal: a
    degraded store still leaves the useful /api/tags sizes.
    """
    if not is_local_url(base_url):
        return  # remote hosts' manifest stores are not on this filesystem
    root = models_root()
    if not root.is_dir():
        return

    layers = {}
    failures = []
    for m in result["models"]:
        try:
            layers[m["name"]] = layers_for_model(m["name"], root)
        except (OSError, StoreError) as exc:
            layers[m["name"]] = []
            failures.append((m["name"], exc))
    if not any(layers.values()):
        if failures:
            print(
                f"warning: no local Ollama manifests under {root}; using per-model sizes",
                file=sys.stderr,
            )
        return
    for name, err in failures:
        print(f"warning: no layer sizes for {name}: {err}", file=sys.stderr)
    apply_layers(result, layers)


def _fill_missing_details(client: OllamaClient, models: list) -> None:
    """Fill gaps in /api/tags details from /api/show.

    Some Ollama runners (notably MLX) return blank family, parameter, and
    quantization fields in /api/tags while /api/show has them. Only call show
    for models that need it, and never let a metadata failure break listing.
    """
    for m in models:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        details = m.get("details")
        if not isinstance(details, dict):
            details = {}
        if all(details.get(key) for key in
               ("parameter_size", "family", "quantization_level")):
            continue
        try:
            shown = client.show(m["name"])
        except OllamaError as exc:
            print(f"warning: no model details for {m['name']}: {exc}", file=sys.stderr)
            continue
        shown_details = shown.get("details") if isinstance(shown, dict) else None
        if not isinstance(shown_details, dict):
            continue
        merged = dict(shown_details)
        merged.update({key: value for key, value in details.items()
                       if value not in (None, "")})
        m["details"] = merged


def _format_disk_line(result: dict) -> str:
    word = "model" if result["count"] == 1 else "models"
    line = f"{result['count']} {word} · {result['total_human']}"
    if not result.get("has_layer_sizes"):
        return line + " of model sizes"
    line += " on disk" if result.get("all_measured") else " on disk (partial)"
    sizes = sum(m["size"] for m in result["models"])
    line += f"  ({human_bytes(sizes)} of model sizes"
    if result["shared_bytes"]:
        line += f"; {human_bytes(result['shared_bytes'])} saved by shared layers"
    return line + ")"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ollama-model-audit",
        description="Analyze and benchmark local Ollama models (disk usage, sizes, speed).",
    )
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="Ollama base URL.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging to stderr.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List local models with sizes.")
    sub.add_parser("audit", help="Summarise disk usage and suggest cleanup.")
    bench = sub.add_parser("bench", help="Benchmark a model's generation speed.")
    bench.add_argument("model")
    bench.add_argument("--prompt", default="Write a one-sentence hello.")
    bench.add_argument("--num-predict", type=int, default=64, help="Tokens to generate.")

    args = parser.parse_args(argv)
    log_level = "DEBUG" if args.verbose else os.environ.get("LOG_LEVEL", "WARNING")
    logging.basicConfig(level=getattr(logging, log_level.upper(), logging.WARNING), format="%(levelname)s %(name)s: %(message)s")
    logger.debug("Running command=%s url=%s", args.command, args.url)
    client = OllamaClient(args.url)

    try:
        if args.command == "list":
            models = client.tags()
            _fill_missing_details(client, models)
            for m in audit(models)["models"]:
                params = f"  ({m['parameter_size']})" if m["parameter_size"] else ""
                print(f"{m['name']:<40} {human_bytes(m['size']):>10}{params}")
            return 0

        if args.command == "audit":
            result = audit(client.tags())
            _measure_layers(result, args.url)
            print(_format_disk_line(result))
            for m in result["models"]:
                print(f"  {m['name']:<40} {human_bytes(m['size']):>10}")
            tips = suggestions(result)
            if tips:
                print("\nSuggestions:")
                for tip in tips:
                    print(f"  - {tip}")
            return 0

        if args.command == "bench":
            raw = client.generate(args.model, args.prompt, num_predict=args.num_predict)
            try:
                summary = summarize_bench(raw)
            except ValueError as exc:
                print(f"error: malformed generation metrics: {exc}", file=sys.stderr)
                return 2
            print(
                f"{summary['model']}: {summary['tokens_per_second']} tokens/sec "
                f"({summary['eval_count']} tokens in {summary['eval_duration_ms']} ms)"
            )
            return 0
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
