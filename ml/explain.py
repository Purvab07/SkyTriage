"""Explain a prediction by removing one word at a time and re-scoring."""
import numpy as np


def margin(scores, winner):
    """How far the winning system is ahead of the next best one."""
    return float(scores[winner] - np.delete(scores, winner).max())


def word_influences(score_fn, text, top_n=5):
    """Return the words that most support the predicted system, strongest first."""
    words = text.split()
    original = score_fn([text])[0]
    winner = int(original.argmax())
    base = margin(original, winner)

    # One text per word, each with that word removed
    shorter = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]

    results = []
    for word, scores in zip(words, score_fn(shorter)):
        # How much did the lead shrink without this word?
        influence = base - margin(scores, winner)
        if influence > 0:
            results.append({"word": word, "influence": round(influence, 2)})

    results.sort(key=lambda r: r["influence"], reverse=True)
    return results[:top_n]