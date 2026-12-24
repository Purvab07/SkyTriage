import numpy as np

from ml.explain import word_influences


def fake_scores(texts):
    """Pretend model with 3 systems: HYD adds 5 to system 0, GEAR adds 2 to system 1."""
    return np.array([[5.0 * ("HYD" in t), 2.0 * ("GEAR" in t), 0.0] for t in texts])


def test_most_influential_word_comes_first():
    result = word_influences(fake_scores, "GEAR HYD LEAK")
    assert result[0] == {"word": "HYD", "influence": 5.0}


def test_words_that_do_not_support_the_answer_are_left_out():
    words = [r["word"] for r in word_influences(fake_scores, "GEAR HYD LEAK")]
    assert words == ["HYD"]


def test_top_n_limits_the_result():
    assert word_influences(fake_scores, "HYD", top_n=0) == []