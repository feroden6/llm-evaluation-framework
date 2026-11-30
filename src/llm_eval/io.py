"""Dataset loading and validation."""

import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {"id", "prompt", "reference", "prediction"}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL examples and fail with line-specific validation messages."""
    examples: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            missing = REQUIRED_FIELDS - item.keys()
            if missing:
                raise ValueError(f"Line {line_number} is missing fields: {sorted(missing)}")
            for field in REQUIRED_FIELDS:
                if not isinstance(item[field], str):
                    raise ValueError(f"Line {line_number}: '{field}' must be a string")
            latency = item.get("latency_ms")
            if latency is not None and (not isinstance(latency, (int, float)) or latency < 0):
                raise ValueError(f"Line {line_number}: 'latency_ms' must be non-negative")
            examples.append(item)
    if not examples:
        raise ValueError("Dataset contains no examples")
    return examples
