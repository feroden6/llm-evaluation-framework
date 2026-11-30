"""Command-line interface."""

import argparse
import json
from pathlib import Path

from .io import load_jsonl
from .runner import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM predictions against references.")
    parser.add_argument("--dataset", required=True, help="Path to a JSONL evaluation dataset")
    parser.add_argument("--output", required=True, help="Path for the JSON report")
    args = parser.parse_args()
    report = evaluate(load_jsonl(args.dataset))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
