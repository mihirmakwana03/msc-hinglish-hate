"""The results tables: correct formulas, and the same numbers as the saved CSV files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from hinglish_hate.evaluation import auc, confidence_row, confusion_row, macro_f1, rebuild_tables

WRITING = Path(__file__).resolve().parents[1] / "writing"


def test_macro_f1_matches_scikit_learn():
    rng = np.random.default_rng(0)
    for _ in range(200):
        y, pred = rng.integers(0, 2, 30), rng.integers(0, 2, 30)
        assert macro_f1(y, pred) == pytest.approx(f1_score(y, pred, average="macro"))


def test_auc_matches_scikit_learn_including_ties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y, p = rng.integers(0, 2, 40), rng.integers(0, 6, 40) / 5
        assert auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_confidence_score_matches_the_worked_examples():
    # From Dr Hunter's notes: P = 0.8 and 0.2 gives D = 0.6, added when right, taken off when wrong.
    assert confidence_row([1], [0.2], [0.8])["confidence_score"] == 0.6
    assert confidence_row([0], [0.2], [0.8])["confidence_score"] == -0.6
    assert confidence_row([1, 0], [0.2, 0.2], [0.8, 0.8])["confidence_score"] == 0.0


def test_confusion_counts():
    row = confusion_row([0, 0, 1, 1, 1], [0.1, 0.9, 0.2, 0.8, 0.7])
    assert [row[k] for k in ("true_not", "false_hate", "missed_hate", "true_hate")] == [1, 1, 1, 2]
    assert row["hate_recall"] == 0.667


def test_rebuilt_tables_match_the_saved_ones(tmp_path):
    rebuild_tables(WRITING / "probabilities", tmp_path)
    for name in ("confusion_counts", "confidence_scores", "bootstrap_ci", "bootstrap_ci_drops",
                 "ranking_auc"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / f"{name}.csv"),
                                      pd.read_csv(WRITING / f"{name}.csv"))
