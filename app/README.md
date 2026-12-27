# The demo

A Streamlit page that takes one post and shows three things about it:

1. **The prediction.** What the model decides, its probability of hate, and its confidence D
   (the higher probability minus the lower one).
2. **A SHAP explanation.** Which words pushed the decision towards hate and which pushed it away.
3. **A fragility flag.** The post is respelt 30 times with an attack from the dissertation. The flag
   says how many respellings change the decision.

## Run it

From the project folder:

```bash
pip install -U streamlit shap
streamlit run app/streamlit_app.py
```

It opens at http://localhost:8501. The first start takes about ten seconds while it fits the two
baseline models. It needs no GPU and no internet connection.

It needs these files, all of which are in this repository: `data/splits/`,
`data/hinglish_slur_lexicon.csv` and `writing/probabilities/tfidf_logreg__cross.csv`.

## What is on the page

| Part | What to do with it |
|---|---|
| Type a post | Type anything in Roman script and press **Check post** |
| Use a test post | Five chosen examples, or any row of the frozen test set, with its corpus label |
| Model | The baseline, the baseline with the defence, and any model saved in `models/` |
| How far to trust it | That model's scores, worked out when the page starts |
| Respelling test | Which attack to use, and how many of the words to respell |
| Star out offensive words | On by default |

The flag has three levels. **Stable** means no respelling changed the decision, **sensitive** means
fewer than half did, and **fragile** means half or more did. Notebook 26 checks what the flag is worth
on the 915 test posts.

## Adding a transformer or the LLM

Notebooks 24 and 25 save models into `models/`. Copy that folder here and restart the page, and they
appear in the model list. They need `torch` and `transformers`. The LLM also needs `peft`, a GPU and
access to its base model. Without a GPU the page uses 10 respellings instead of 30 to keep it usable.

## How it is built

| File | Job |
|---|---|
| `app/streamlit_app.py` | Draws the screen, nothing else |
| `app/demo_models.py` | Fits or loads the models, scores them, stars out words |
| `app/masked_words.txt` | The words to star out |
| `notebooks/hinglish_hate/explain.py` | SHAP, word by word |
| `notebooks/hinglish_hate/fragility.py` | Respells the post and counts the flips |
| `notebooks/hinglish_hate/attack.py` | The two attacks, unchanged from the experiments |

Every model is used through one function: a list of texts goes in and a probability of hate comes out
for each. That is why the same explanation and the same flag work for all of them.

## Limits

- The baseline is wrong about one post in three on its own test set, and does worse on other data.
  This is a research demo and must not be used to moderate people.
- The flag spots mistakes about as well as low confidence does, not better. It shows how easily a
  decision could be dodged, which confidence does not.
- The models learnt from Roman-script posts only. The page warns when a post is mostly Devanagari.
- Posts typed into the page are not saved. Run it on your own computer. Do not put it online,
  because it reads the training corpus.
