"""Evaluation orchestration and aggregate reporting."""

from statistics import mean, median
from typing import Any

from .metrics import exact_match, normalized_match, token_scores


def evaluate(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate examples and return per-example plus aggregate metrics."""
    if not examples:
        raise ValueError("At least one example is required")
    rows = []
    for item in examples:
        scores = token_scores(item["prediction"], item["reference"])
        rows.append({
            "id": item["id"],
            "exact_match": exact_match(item["prediction"], item["reference"]),
            "normalized_match": normalized_match(item["prediction"], item["reference"]),
            **{f"token_{key}": value for key, value in scores.items()},
            "latency_ms": item.get("latency_ms"),
        })
    summary = {
        "example_count": len(rows),
        "exact_match_rate": mean(row["exact_match"] for row in rows),
        "normalized_match_rate": mean(row["normalized_match"] for row in rows),
        "token_f1_mean": mean(row["token_f1"] for row in rows),
    }
    latencies = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
    if latencies:
        summary["latency_ms"] = {
            "count": len(latencies),
            "mean": mean(latencies),
            "median": median(latencies),
            "min": min(latencies),
            "max": max(latencies),
        }
    return {"summary": summary, "results": rows}
