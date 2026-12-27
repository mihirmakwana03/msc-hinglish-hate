"""Fragility check: does respelling a post change the model's decision?

The attack experiments ask how much a model's score falls over a whole test set.
This module asks the same question about one post. It respells the post many times
using an attack from `attack.py`, scores every version, and counts how often the
decision changes.

One respelling is not enough, because the attack is random and a single draw can be
lucky or unlucky. Thirty draws give a share, and the share sets the flag:

    stable      no respelling changes the decision
    sensitive   some do, but fewer than half
    fragile     half or more do
    untested    the attack had nothing to respell (very short or non-Roman text)

Usage
-----
    from hinglish_hate.fragility import check_fragility

    result = check_fragility(predict, "Yaar I hate this weather")
    result.flag, result.flip_share

`predict` is any function that takes a list of texts and returns P(hate) for each,
so the check works for the baseline, the transformers and the LLM alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .attack import romanisation_attack

THRESHOLD = 0.5   # a post is called hate when P(hate) reaches this
FRAGILE_AT = 0.5  # share of flipped decisions that raises the fragile flag

Predictor = Callable[[Sequence[str]], np.ndarray]


@dataclass
class FragilityResult:
    """The score for one post as written, plus one row per respelling."""

    p_hate: float
    variants: pd.DataFrame  # columns: text, p_hate, changed, flipped

    @property
    def flip_share(self) -> float:
        return float(self.variants["flipped"].mean())

    @property
    def flag(self) -> str:
        if not self.variants["changed"].any():
            return "untested"
        return flag_for(self.flip_share)


def flag_for(flip_share: float) -> str:
    """Turn the share of flipped decisions into a flag."""
    if flip_share == 0:
        return "stable"
    return "fragile" if flip_share >= FRAGILE_AT else "sensitive"


def respell(text: str, attack=romanisation_attack, n: int = 30, rate: float = 1.0,
            seed: int = 0) -> list[str]:
    """Return `n` attacked versions of one post, each from its own random seed."""
    return [attack(text, rate=rate, seed=seed + i) for i in range(n)]


def check_fragility(predict: Predictor, text: str, attack=romanisation_attack,
                    n: int = 30, rate: float = 1.0, seed: int = 0) -> FragilityResult:
    """Score a post and `n` respellings of it, and record which decisions flip."""
    versions = respell(text, attack, n, rate, seed)
    p = np.asarray(predict([text] + versions), dtype=float)
    as_written, respelt = p[0], p[1:]
    variants = pd.DataFrame({
        "text": versions,
        "p_hate": respelt,
        "changed": [v != text for v in versions],
        "flipped": (respelt >= THRESHOLD) != (as_written >= THRESHOLD),
    })
    return FragilityResult(p_hate=float(as_written), variants=variants)


def check_corpus(predict: Predictor, texts: Sequence[str], attack=romanisation_attack,
                 n: int = 30, rate: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Run the same check over many posts. One row per post.

    All the versions are scored in one call, which is much faster than calling
    `check_fragility` in a loop.
    """
    texts = list(texts)
    p = np.asarray(predict(texts), dtype=float)
    versions = [v for t in texts for v in respell(t, attack, n, rate, seed)]
    respelt = np.asarray(predict(versions), dtype=float).reshape(len(texts), n)
    flipped = (respelt >= THRESHOLD) != (p[:, None] >= THRESHOLD)
    share = flipped.mean(axis=1)
    return pd.DataFrame({"p_hate": p, "flip_share": share,
                         "flag": [flag_for(s) for s in share]})
