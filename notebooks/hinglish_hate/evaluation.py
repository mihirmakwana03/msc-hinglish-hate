"""The shared results tables, rebuilt from the saved probabilities.

Every model saves P(not hate) and P(hate) for every test post in
`writing/probabilities/`. This module turns those files into the tables used in the
dissertation, so adding a model means saving its probabilities and calling
`rebuild_tables` once.

The definitions are the ones from the earlier notebooks:

    confusion counts and Dr Hunter's confidence score    notebook 14
    95 percent bootstrap intervals                       notebook 22
    AUC, how well a model ranks hate above not-hate      notebook 26
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# File tag and display name. Only models with saved probabilities are used.
MODELS = [
    ("tfidf_logreg", "TF-IDF + LogReg"),
    ("xlm_roberta_base", "XLM-RoBERTa"),
    ("google_muril_base_cased", "MuRIL"),
    ("ai4bharat_indic_bert", "IndicBERT v1"),
    ("meta_llama_llama_3_2_3b", "Llama-3.2-3B + LoRA"),
    ("microsoft_phi_3_mini_4k_instruct", "Phi-3-mini + LoRA"),
]
SPLITS = ["within", "cross", "rom", "char"]


def mean_sd(values) -> str:
    """Mean and sample standard deviation, as in the report tables. One run has no spread."""
    values = pd.Series(values, dtype=float)
    return f"{values.mean():.3f}" + (f" ± {values.std():.3f}" if len(values) > 1 else "")


def counts(y, pred) -> tuple[int, int, int, int]:
    """True not-hate, false hate, missed hate, true hate."""
    y, pred = np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool)
    return (int(np.sum(~y & ~pred)), int(np.sum(~y & pred)),
            int(np.sum(y & ~pred)), int(np.sum(y & pred)))


def macro_f1(y, pred) -> float:
    """The mean of the not-hate F1 and the hate F1. Fast enough for a bootstrap."""
    tn, fp, fn, tp = counts(y, pred)
    f1_not = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.0
    f1_hate = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return (f1_not + f1_hate) / 2


def auc(y, p_hate) -> float:
    """The chance that a random hate post gets a higher P(hate) than a random not-hate post.

    0.5 is guessing and 1.0 is perfect. Unlike macro-F1 it does not depend on how often the
    model says hate, so it shows whether there is any signal to work with.
    """
    y, ranks = np.asarray(y, dtype=bool), rankdata(p_hate)
    hate, not_hate = y.sum(), (~y).sum()
    return float((ranks[y].sum() - hate * (hate + 1) / 2) / (hate * not_hate))


def confusion_row(y, p_hate) -> dict:
    """The four cells of the confusion matrix, with recall and precision."""
    tn, fp, fn, tp = counts(y, np.asarray(p_hate) >= 0.5)
    return {"true_not": tn, "false_hate": fp, "missed_hate": fn, "true_hate": tp,
            "hate_recall": round(tp / max(tp + fn, 1), 3),
            "hate_precision": round(tp / max(tp + fp, 1), 3),
            "not_recall": round(tn / max(tn + fp, 1), 3)}


def confidence_row(y, p_not, p_hate) -> dict:
    """Dr Hunter's confidence score and the numbers behind it.

    D is the higher probability minus the lower one. The score is the mean of +D for
    correct predictions and -D for wrong ones.
    """
    p = np.column_stack([p_not, p_hate]).astype(float)
    y = np.asarray(y, dtype=int)
    correct = p.argmax(axis=1) == y
    d = p.max(axis=1) - p.min(axis=1)
    ratio = p.max(axis=1) / np.clip(p.min(axis=1), 1e-12, None)
    wrong = d[~correct]
    return {
        "n": len(y),
        "accuracy": round(float(correct.mean()), 3),
        "macro_f1": round(macro_f1(y, p.argmax(axis=1)), 3),
        "confidence_score": round(float(np.where(correct, d, -d).mean()), 3),
        "mean_D_correct": round(float(d[correct].mean()), 3) if correct.any() else 0.0,
        "mean_D_wrong": round(float(wrong.mean()), 3) if len(wrong) else 0.0,
        "pct_errors_confident": round(float((wrong > 0.5).mean() * 100), 1) if len(wrong) else 0.0,
        "pct_all_unconfident": round(float((d < 0.2).mean() * 100), 1),
        "median_conf_ratio": round(float(np.median(ratio)), 2),
    }


def bootstrap(y, pred, rng, draws: int = 2000) -> np.ndarray:
    """Macro-F1 on `draws` random resamples of the test posts."""
    y, pred = np.asarray(y), np.asarray(pred)
    posts = np.arange(len(y))
    out = np.empty(draws)
    for i in range(draws):
        sample = rng.choice(posts, size=len(posts), replace=True)
        out[i] = macro_f1(y[sample], pred[sample])
    return out


def load_probabilities(folder, tag: str, split: str) -> pd.DataFrame | None:
    path = Path(folder) / f"{tag}__{split}.csv"
    return pd.read_csv(path, keep_default_na=False) if path.exists() else None


def rebuild_tables(probabilities, out, draws: int = 2000) -> dict[str, pd.DataFrame]:
    """Write the five shared tables from every saved probability file.

    Models are taken in a fixed order with one random generator, so adding a model at
    the end leaves the earlier rows exactly as they were.
    """
    models = [(t, n) for t, n in MODELS if load_probabilities(probabilities, t, "within") is not None]
    low_high = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

    confusion = [{"model": name, "split": split, **confusion_row(d["label"], d["p_hate"])}
                 for split in ["within", "cross"] for tag, name in models
                 if (d := load_probabilities(probabilities, tag, split)) is not None]
    confidence = [{"model": name, "split": split,
                   **confidence_row(d["label"], d["p_not"], d["p_hate"])}
                  for split in SPLITS for tag, name in models
                  if (d := load_probabilities(probabilities, tag, split)) is not None]

    rng = np.random.default_rng(42)
    intervals, drops = [], []
    for tag, name in models:
        resampled, score = {}, {}
        for split in ["within", "cross"]:
            d = load_probabilities(probabilities, tag, split)
            pred = (d["p_hate"] >= 0.5).astype(int).to_numpy()
            resampled[split] = bootstrap(d["label"].to_numpy(), pred, rng, draws)
            score[split] = round(macro_f1(d["label"], pred), 4)
            low, high = low_high(resampled[split])
            intervals.append({"model": name, "split": split, "n": len(d),
                              "macro_f1": score[split], "ci_lo": low, "ci_hi": high})
        low, high = low_high(resampled["within"] - resampled["cross"])
        drops.append({"model": name, "within": score["within"], "cross": score["cross"],
                      "drop": round(score["within"] - score["cross"], 4),
                      "drop_ci_lo": low, "drop_ci_hi": high, "excludes_zero": low > 0})

    ranking, rng = [], np.random.default_rng(42)
    for tag, name in models:
        for split in ["within", "cross"]:
            d = load_probabilities(probabilities, tag, split)
            y, p = d["label"].to_numpy(), d["p_hate"].to_numpy()
            samples = (rng.integers(0, len(y), len(y)) for _ in range(draws // 2))
            low, high = low_high([auc(y[s], p[s]) for s in samples])
            ranking.append({"model": name, "split": split, "auc": round(auc(y, p), 4),
                            "auc_lo": low, "auc_hi": high,
                            "says_hate": round(float((p >= 0.5).mean()), 3),
                            "true_hate_rate": round(float(y.mean()), 3)})

    tables = {"confusion_counts": pd.DataFrame(confusion),
              "confidence_scores": pd.DataFrame(confidence),
              "bootstrap_ci": pd.DataFrame(intervals),
              "bootstrap_ci_drops": pd.DataFrame(drops),
              "ranking_auc": pd.DataFrame(ranking)}
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(Path(out) / f"{name}.csv", index=False)
    return tables
