# LLM Evaluation Framework

A lightweight, reproducible evaluation toolkit for comparing language-model outputs against reference answers. It provides dataset validation, deterministic text metrics, latency tracking, JSON reports, and a CLI.

## Features
- JSONL evaluation datasets with schema validation
- Exact match, token precision/recall/F1, and normalized match
- Per-example latency and aggregate run summaries
- Transparent scoring; no hidden model calls or API keys required
- Machine-readable JSON output and unit tests

## Quick start
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m llm_eval.cli --dataset data/sample.jsonl --output reports/sample-report.json
pytest
```

## Dataset format
One JSON object per line:
```json
{"id":"case-001","prompt":"What is 2 + 2?","reference":"4","prediction":"4","latency_ms":125}
```
Required fields: `id`, `prompt`, `reference`, `prediction`. `latency_ms` is optional and must be non-negative.

## Metrics
- **Exact match:** equality after whitespace/case normalization.
- **Token precision/recall/F1:** multiset token overlap, useful for short factual answers.
- **Normalized match:** exact match after lowercasing and punctuation removal.
- **Latency:** mean, median, minimum and maximum when timings are supplied.

These are baseline text metrics, not a substitute for human review or task-specific evaluation. They do not establish factuality, safety, or semantic equivalence.

## Design
`io.py` loads and validates JSONL; `metrics.py` computes metrics; `runner.py` evaluates examples and aggregates results; `cli.py` exposes the command line.

## Engineering quality
Run `pytest` for unit tests. The project uses type hints, clear validation errors, deterministic calculations and no network access.

## Roadmap
- Pluggable semantic/judge-based evaluators
- Bootstrap confidence intervals for model comparisons
- HTML report generation
- Dataset versioning and experiment metadata

## Author
Jannatul Firdows
