"""The Streamlit demo: the right models behind it, and no crash on anything typed into it."""

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit", minversion="1.51")  # the oldest version the page supports
pytest.importorskip("shap")
from streamlit.testing.v1 import AppTest  # noqa: E402

import demo_models as demo  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def models():
    return demo.fit_baselines()


def test_baseline_scores_match_the_dissertation(models):
    card = models[demo.BASELINE].scorecard
    assert card["within_macro_f1"] == 0.642
    assert card["cross_macro_f1"] == 0.435


def test_defence_makes_the_example_post_harder_to_flip(models):
    from hinglish_hate.fragility import check_fragility
    before = check_fragility(models[demo.BASELINE].predict, "I hate Mondays")
    after = check_fragility(models[demo.DEFENDED].predict, "I hate Mondays")
    assert before.flag == "fragile" and after.flip_share < before.flip_share


def test_example_posts_have_the_labels_their_names_claim():
    posts = demo.load_split("test")
    for name, row in demo.EXAMPLES.items():
        label = posts.iloc[row]["label"]
        if "abelled hate" in name or name.startswith("Hate"):
            assert label == 1, name
        else:
            assert label == 0, name


def test_offensive_words_are_starred_even_after_respelling():
    masked = {"badword"}
    assert demo.mask_words("such a Badword!", masked) == ["such", "a", "B*****d!"]
    assert demo.mask_words("such aa baadword!", masked, original="such a Badword!") == \
        ["such", "aa", "b******d!"]


def run_app():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    return app


def test_app_opens_with_a_worked_example():
    app = run_app()
    assert [m.label for m in app.metric] == ["Decision", "Confidence (D)", "Fragility flag"]
    assert app.metric[0].value == "Hate"


@pytest.mark.parametrize("typed", ["kya haal hai bhai", "ok", "नमस्ते आप कैसे हैं", "!!! ???",
                                   "<script>alert(1)</script> hate", "hate " * 100, "a\nb\nc hate"])
def test_app_survives_whatever_is_typed(typed):
    app = run_app()
    app.text_area[0].set_value(typed)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 3
    assert not any(re.search(r"<script>", m.value) for m in app.markdown)


def test_empty_post_asks_for_text_instead_of_crashing():
    app = run_app()
    app.text_area[0].set_value("   ")
    app.button[0].click().run()
    assert not app.exception and len(app.metric) == 0 and app.info


def test_every_example_and_both_attacks_run():
    app = run_app()
    app.radio(key="source").set_value("Use a test post").run()
    for name in demo.EXAMPLES:
        app.selectbox[0].set_value(name).run()
        assert not app.exception, name
    app.sidebar.radio[1].set_value("Character noise").run()
    assert not app.exception


def test_stars_are_shown_as_stars():
    app = run_app()
    app.radio(key="source").set_value("Use a test post").run()
    app.selectbox[0].set_value("Choose by row number").run()
    app.number_input[0].set_value(1).run()          # a post with two offensive words in it
    quoted = next(m.value for m in app.markdown if m.value.startswith("<div"))
    assert quoted.count("***") >= 2 and not app.exception


def test_model_that_cannot_load_falls_back_to_the_baseline(monkeypatch, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "scorecard.json").write_text('{"name": "Broken model"}')
    monkeypatch.setattr(demo, "MODELS", tmp_path)
    app = run_app()
    app.sidebar.radio[0].set_value("Broken model").run()
    assert not app.exception
    assert "Could not load Broken model" in app.sidebar.error[0].value
    assert len(app.metric) == 3
