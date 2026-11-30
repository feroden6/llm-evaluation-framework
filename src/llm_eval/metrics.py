"""Transparent text metrics for short-form model evaluations."""

from collections import Counter
import re
import string


def normalize_text(text: str) -> str:
    """Lowercase text, remove punctuation, and collapse whitespace."""
    without_punctuation = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(without_punctuation.lower().split())


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when normalized strings match, otherwise 0.0."""
    return float(normalize_text(prediction) == normalize_text(reference))


def token_scores(prediction: str, reference: str) -> dict[str, float]:
    """Compute multiset token precision, recall and F1."""
    predicted = Counter(normalize_text(prediction).split())
    expected = Counter(normalize_text(reference).split())
    overlap = sum((predicted & expected).values())
    predicted_count = sum(predicted.values())
    expected_count = sum(expected.values())
    precision = overlap / predicted_count if predicted_count else float(not expected_count)
    recall = overlap / expected_count if expected_count else float(not predicted_count)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def normalized_match(prediction: str, reference: str) -> float:
    """Punctuation-insensitive exact match."""
    clean = lambda value: re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return float(clean(prediction) == clean(reference))
