"""Command-line interface: list, audit, and benchmark local Ollama models."""
from __future__ import annotations

import argparse
import sys

from .audit import audit, human_bytes, suggestions
from .bench import summarize_bench
from .client import OllamaClient, OllamaError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ollama-model-audit",
        description="Analyze and benchmark local Ollama models (disk usage, sizes, speed).",
    )
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="Ollama base URL.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List local models with sizes.")
    sub.add_parser("audit", help="Summarise disk usage and suggest cleanup.")
    bench = sub.add_parser("bench", help="Benchmark a model's generation speed.")
    bench.add_argument("model")
    bench.add_argument("--prompt", default="Write a one-sentence hello.")
    bench.add_argument("--num-predict", type=int, default=64, help="Tokens to generate.")

    args = parser.parse_args(argv)
    client = OllamaClient(args.url)

    try:
        if args.command == "list":
            for m in audit(client.tags())["models"]:
                params = f"  ({m['parameter_size']})" if m["parameter_size"] else ""
                print(f"{m['name']:<40} {human_bytes(m['size']):>10}{params}")
            return 0

        if args.command == "audit":
            result = audit(client.tags())
            word = "model" if result["count"] == 1 else "models"
            print(f"{result['count']} {word} · {result['total_human']} on disk")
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
            summary = summarize_bench(raw)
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
