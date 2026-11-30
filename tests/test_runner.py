from llm_eval.runner import evaluate


def test_evaluate_aggregates_examples():
    report = evaluate([
        {"id": "1", "prompt": "q", "reference": "yes", "prediction": "yes", "latency_ms": 10},
        {"id": "2", "prompt": "q", "reference": "no", "prediction": "maybe", "latency_ms": 30},
    ])
    assert report["summary"]["example_count"] == 2
    assert report["summary"]["exact_match_rate"] == 0.5
    assert report["summary"]["latency_ms"]["mean"] == 20
