"""The fragility flag, tested with simple made-up models whose answers are known."""

import numpy as np
import pytest

from hinglish_hate.fragility import check_corpus, check_fragility, flag_for


def exact_word_model(texts):
    """Says hate only when the word 'hate' is spelt exactly right."""
    return np.array([0.9 if "hate" in t.split() else 0.1 for t in texts])


def constant_model(texts):
    return np.full(len(texts), 0.9)


@pytest.mark.parametrize("share, flag", [(0.0, "stable"), (0.03, "sensitive"),
                                         (0.49, "sensitive"), (0.5, "fragile"), (1.0, "fragile")])
def test_flag_boundaries(share, flag):
    assert flag_for(share) == flag


def test_model_that_needs_exact_spelling_is_fragile():
    result = check_fragility(exact_word_model, "main hate karta hun")
    assert result.p_hate == 0.9
    assert result.flag == "fragile"
    assert result.flip_share == 1.0


def test_model_that_never_changes_its_mind_is_stable():
    assert check_fragility(constant_model, "main hate karta hun").flag == "stable"


@pytest.mark.parametrize("text", ["ok", "", "नमस्ते दोस्त", "12345"])
def test_text_the_attack_cannot_respell_is_untested(text):
    assert check_fragility(constant_model, text).flag == "untested"


def test_whole_corpus_check_agrees_with_the_single_post_check():
    posts = ["main hate karta hun", "kya haal hai bhai"]
    table = check_corpus(exact_word_model, posts, n=10)
    single = [check_fragility(exact_word_model, p, n=10) for p in posts]
    assert table["flip_share"].tolist() == [s.flip_share for s in single]
    assert table["p_hate"].tolist() == [s.p_hate for s in single]
