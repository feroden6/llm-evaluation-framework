from llm_eval.metrics import exact_match, normalized_match, token_scores


def test_exact_match_ignores_case_and_whitespace():
    assert exact_match("  HELLO  world ", "hello world") == 1.0


def test_normalized_match_ignores_punctuation():
    assert normalized_match("Paris!", "paris") == 1.0


def test_token_f1_partial_overlap():
    scores = token_scores("red blue", "red green")
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5
