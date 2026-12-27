"""The SHAP explanation, checked against a model whose answer can be worked out by hand."""

import numpy as np
import pytest

pytest.importorskip("shap")
from hinglish_hate.explain import explain_words  # noqa: E402


def toy_model(texts):
    """0.2 to start, +0.5 for 'hate', and +0.1 more when 'hate' and 'you' both appear."""
    out = []
    for t in texts:
        words = t.split()
        out.append(0.2 + 0.5 * ("hate" in words) + 0.1 * ("hate" in words and "you" in words))
    return np.array(out)


def test_effects_match_the_hand_calculation():
    # The shared 0.1 is split evenly, so 'hate' gets 0.55, 'you' 0.05 and 'the' nothing.
    e = explain_words(toy_model, "hate you the", rounds=50)
    assert e.base == pytest.approx(0.2)
    assert dict(zip(e.words["word"], e.words["effect"])) == pytest.approx(
        {"hate": 0.55, "you": 0.05, "the": 0.0})


@pytest.mark.parametrize("post", ["hate", "I hate you", "you you hate hate", "kya haal hai"])
def test_effects_always_add_up_to_the_prediction(post):
    e = explain_words(toy_model, post)
    assert e.total == pytest.approx(toy_model([post])[0])
    assert e.words["word"].tolist() == post.split()


def test_empty_post_has_no_words_to_explain():
    e = explain_words(toy_model, "   ")
    assert e.words.empty and e.total == pytest.approx(0.2)
