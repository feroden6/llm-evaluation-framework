import json
import pytest

from llm_eval.io import load_jsonl


def test_load_jsonl_validates_required_fields(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"id": "1", "prompt": "q", "reference": "a", "prediction": "a"}))
    assert load_jsonl(path)[0]["id"] == "1"


def test_load_jsonl_rejects_missing_fields(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id":"1"}')
    with pytest.raises(ValueError, match="missing fields"):
        load_jsonl(path)
