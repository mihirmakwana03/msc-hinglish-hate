"""Word-level SHAP explanation for any model that turns text into P(hate).

SHAP (Lundberg and Lee, 2017) shares a prediction out between the inputs. Here the
inputs are the words of one post. The explainer deletes words in different
combinations, watches how P(hate) moves, and gives each word its average effect.

The effects add up exactly:

    P(hate) for an empty post + sum of the word effects = P(hate) for the full post

so an effect of +0.20 means that word added 20 percentage points.

Working in words, rather than in TF-IDF features or subword pieces, means the same
explanation can be read for every model in the project. A word's effect includes
everything the model takes from it: the word itself, its character n-grams and any
lexicon match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd


@dataclass
class Explanation:
    base: float          # P(hate) for an empty post
    words: pd.DataFrame  # columns: word, effect, in the order they were written

    @property
    def total(self) -> float:
        """The base plus every word effect. Equals the model's P(hate)."""
        return float(self.base + self.words["effect"].sum())


def explain_words(predict: Callable[[Sequence[str]], np.ndarray], text: str,
                  rounds: int = 10, seed: int = 42) -> Explanation:
    """Explain one prediction word by word.

    rounds : how many random word orders to average over. Each round scores about
             twice as many texts as the post has words, so lower it for slow models.
    """
    import shap  # imported here so the rest of the package works without it

    words = str(text).split()
    if not words:
        return Explanation(base=float(predict([""])[0]),
                           words=pd.DataFrame({"word": [], "effect": []}, dtype=float))

    def score_subsets(keep: np.ndarray) -> np.ndarray:
        """Each row of `keep` says which words stay (1) and which are deleted (0)."""
        return np.asarray(predict([" ".join(w for w, k in zip(words, row) if k)
                                   for row in keep]), dtype=float)

    all_deleted = np.zeros((1, len(words)))
    all_kept = np.ones((1, len(words)))
    explainer = shap.PermutationExplainer(
        score_subsets, shap.maskers.Independent(all_deleted), seed=seed)
    result = explainer(all_kept, max_evals=rounds * (2 * len(words) + 1), silent=True)

    return Explanation(base=float(np.ravel(result.base_values)[0]),
                       words=pd.DataFrame({"word": words, "effect": result.values[0]}))
