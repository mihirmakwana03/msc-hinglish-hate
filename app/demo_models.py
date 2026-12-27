"""Everything the demo needs apart from the screen itself.

There is no Streamlit code in this file, so all of it can be tested on its own. It
does four jobs:

    1. fits the two baseline models from the frozen training split
    2. finds any transformer or LLM saved in `models/` by notebooks 24 and 25
    3. scores each model, so the demo can say how far to trust it
    4. stars out offensive words before they are shown on screen
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from hinglish_hate import load_lexicon                                   # noqa: E402
from hinglish_hate.attack import attack_corpus, romanisation_attack      # noqa: E402
from hinglish_hate.baseline import build_full_pipeline                   # noqa: E402
from hinglish_hate.fragility import THRESHOLD                            # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"
CROSS_TEST = ROOT / "writing" / "probabilities" / "tfidf_logreg__cross.csv"
FLAG_CHECK = ROOT / "writing" / "fragility_flag.csv"  # written by notebook 26

BASELINE = "Baseline"
DEFENDED = "Baseline with the defence"

# Posts from the frozen test set that show one kind of outcome each. Only the row
# numbers are kept here, so no corpus text is written into the code.
EXAMPLES = {
    "Labelled hate, but only about the weather": 615,
    "Labelled not hate, and almost the same post": 332,
    "Political complaint labelled hate": 357,
    "Hate with no obvious hate word, missed": 61,
    "Ordinary post, left alone": 442,
}


@dataclass
class DemoModel:
    name: str
    about: str
    predict: Callable      # list of texts in, array of P(hate) out
    scorecard: dict        # within_macro_f1, cross_macro_f1, hate_recall
    slow: bool = False     # True when scoring many texts takes more than a moment


# ----------------------------------------------------------------- data
def load_split(name: str) -> pd.DataFrame:
    """The frozen Bohra split: 'train' (3,659 posts) or 'test' (915 posts)."""
    return pd.read_parquet(DATA / "splits" / f"bohra_{name}.parquet")


def score_model(predict: Callable) -> dict:
    """Macro-F1 on the model's own test set and on HASOC 2022, plus hate recall."""
    test = load_split("test")
    called_hate = predict(test["text"]) >= THRESHOLD
    card = {"within_macro_f1": f1_score(test["label"], called_hate, average="macro"),
            "hate_recall": recall_score(test["label"], called_hate)}
    if CROSS_TEST.exists():
        cross = pd.read_csv(CROSS_TEST, keep_default_na=False)
        card["cross_macro_f1"] = f1_score(
            cross["label"], predict(cross["text"]) >= THRESHOLD, average="macro")
    return {k: round(float(v), 3) for k, v in card.items()}


def flag_reliability() -> pd.DataFrame | None:
    """How often the baseline was right for each flag, as measured in notebook 26."""
    if not FLAG_CHECK.exists():
        return None
    table = pd.read_csv(FLAG_CHECK)
    table = table[(table["model"] == BASELINE) & (table["attack"] == "spelling variants")]
    return pd.DataFrame({"Flag": table["flag"],
                         "Share of test posts": table["share_of_posts"].map("{:.0%}".format),
                         "Baseline is right": table["accuracy"].map("{:.0%}".format)})


# ----------------------------------------------------------------- models
def fit_baselines() -> dict[str, DemoModel]:
    """Fit the baseline twice: on the original posts, and with respelt copies added.

    The second model is the defence from notebook 22, with the same settings: half
    the words of every training post respelt, random seed 7.
    """
    terms = load_lexicon(DATA / "hinglish_slur_lexicon.csv")
    train = load_split("train")
    respelt = attack_corpus(train, romanisation_attack, rate=0.5, seed=7)
    with_respelt = pd.concat([train[["text", "label"]], respelt[["text", "label"]]])

    models = {}
    for name, frame, about in [
        (BASELINE, train,
         "TF-IDF features, the slur lexicon and logistic regression."),
        (DEFENDED, with_respelt,
         "The same model, trained on every post plus a respelt copy of it."),
    ]:
        pipe = build_full_pipeline(terms).fit(frame["text"], frame["label"])
        predict = _hate_column(pipe.predict_proba)
        models[name] = DemoModel(name, about, predict, score_model(predict))
    return models


def _hate_column(predict_proba: Callable) -> Callable:
    """Keep P(hate) and drop P(not hate)."""
    return lambda texts: np.asarray(predict_proba(list(texts)))[:, 1]


def saved_neural_models() -> dict[str, Path]:
    """Name and folder of every transformer or LLM saved by notebooks 24 and 25."""
    found = {}
    for card in sorted(MODELS.glob("*/scorecard.json")):
        name = json.loads(card.read_text(encoding="utf-8")).get("name", card.parent.name)
        found[name] = card.parent
    return found


def load_neural(folder: Path) -> DemoModel:
    """Load one saved transformer or LLM. Needs torch, and peft for an LLM."""
    from hinglish_hate.neural import NeuralClassifier

    card = json.loads((folder / "scorecard.json").read_text(encoding="utf-8"))
    model = NeuralClassifier.load(folder)
    return DemoModel(card.get("name", folder.name), card.get("about", ""),
                     _hate_column(model.predict_proba), card, slow=model.device == "cpu")


# ----------------------------------------------------------------- masking
def load_masked_words() -> set[str]:
    """Words to star out: `masked_words.txt` plus their spellings in the lexicon."""
    listed = {w.strip().lower() for w in
              (Path(__file__).parent / "masked_words.txt").read_text(encoding="utf-8").split()}
    lexicon = pd.read_csv(DATA / "hinglish_slur_lexicon.csv")
    for term, variants in zip(lexicon["term"], lexicon["variants"].fillna("")):
        if str(term).lower() in listed:
            listed.update(v for v in str(variants).lower().split("|") if v)
    return listed


def star_out(word: str) -> str:
    """Keep the first and last letter: 'example' becomes 'e*****e'."""
    return re.sub(r"[A-Za-z]{3,}", lambda m: m[0][0] + "*" * (len(m[0]) - 2) + m[0][-1], word)


def mask_words(text: str, masked: set[str], original: str | None = None) -> list[str]:
    """Split a post into words, with the offensive ones starred out.

    For a respelt post, pass the `original`. A respelt slur no longer matches the
    list, but the attack keeps the word order, so its position gives it away.
    """
    shown = text.split()
    source = (original or text).split()
    if len(source) != len(shown):
        source = shown
    return [star_out(w) if _is_masked(s, masked) else w for w, s in zip(shown, source)]


def _is_masked(word: str, masked: set[str]) -> bool:
    return any(part in masked for part in re.findall(r"[a-z]+", word.lower()))
