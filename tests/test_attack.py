"""The two attacks: repeatable, word for word, and careful about what they touch."""

import pytest

from hinglish_hate.attack import attack_corpus, character_attack, romanisation_attack

POST = "yaar yeh movie bilkul waste of time thi"
ATTACKS = [romanisation_attack, character_attack]


@pytest.mark.parametrize("attack", ATTACKS)
def test_same_seed_gives_same_post(attack):
    assert attack(POST, rate=1.0, seed=3) == attack(POST, rate=1.0, seed=3)


@pytest.mark.parametrize("attack", ATTACKS)
def test_post_changes_but_word_count_does_not(attack):
    attacked = attack(POST, rate=1.0, seed=3)
    assert attacked != POST
    assert len(attacked.split()) == len(POST.split())


@pytest.mark.parametrize("attack", ATTACKS)
def test_links_mentions_and_hashtags_are_left_alone(attack):
    untouched = "@someone #topic https://t.co/abc 2018"
    assert attack(untouched, rate=1.0, seed=1) == untouched


def test_attack_corpus_reports_how_much_changed():
    import pandas as pd
    frame = pd.DataFrame({"text": [POST, "ok"], "label": [0, 0]})
    out = attack_corpus(frame, romanisation_attack, rate=1.0)
    assert out["changed"].tolist() == [True, False]
    assert out["token_change_rate"].iloc[1] == 0.0
    assert out["text_clean"].tolist() == [POST, "ok"]
