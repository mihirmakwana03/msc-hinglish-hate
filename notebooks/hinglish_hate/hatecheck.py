"""The Roman-script part of HateCheckHIn (Das et al., 2022).

HateCheckHIn is a set of 5,884 short test cases, each written to probe one ability.
Most of it cannot be used here: the 4,754 main cases are written in Devanagari, and
the models in this project only learnt from Roman-script posts.

Two of its functionalities are in Roman script, and those are what this file loads:

    MF1   hate expressed using Roman Hindi                          310 cases
    MF6   code-mixed sentence with the Hindi part in Roman text     160 cases

Every one of these 470 cases is hateful. That makes the result a recall figure (what
share of them does the model catch?) and nothing more. A model that called everything
hate would score 100 percent, so read it beside the macro-F1 on the main test set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

URL = ("https://raw.githubusercontent.com/hate-alert/HateCheckHIn/main/"
       "multilingual_functionalities.csv")
ROMAN_SCRIPT = {"MF1": "Hate in Roman Hindi",
                "MF6": "Code-mixed, Hindi part in Roman text"}

# Accuracy published in Table 5 of the paper for the same cases, in percent.
# mBERT was trained once on HASOC 2021 and once on CONSTRAINT 2021.
PUBLISHED = pd.DataFrame({
    "model": ["mBERT, HASOC 2021", "mBERT, CONSTRAINT 2021", "Perspective API"],
    "MF1": [0.0, 59.03, 25.48],
    "MF6": [5.0, 65.0, 46.25],
})


def load_hatecheck_romanised(data_dir: str | Path) -> pd.DataFrame:
    """Return the 470 Roman-script cases: text, label, functionality, target.

    The file is downloaded from the authors' repository the first time and kept in
    `data/hatecheckhin/` after that.
    """
    path = Path(data_dir) / "hatecheckhin" / "multilingual_functionalities.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(URL).to_csv(path, index=False, encoding="utf-8")
    cases = pd.read_csv(path)
    cases = cases[cases["functionality"].isin(ROMAN_SCRIPT)]
    return pd.DataFrame({
        "text": cases["test_case"].astype(str),
        "label": (cases["label"].str.lower() == "hateful").astype(int),
        "functionality": cases["functionality"],
        "target": cases["target"],
    }).reset_index(drop=True)
