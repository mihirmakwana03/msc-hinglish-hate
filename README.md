# Hinglish hate speech detection

MSc Artificial Intelligence dissertation, Kingston University London.
**Mihir Makwana (K2558056).** Supervisor: Dr Gordon Hunter.

The project asks two questions about classifiers that detect hate speech in romanised Hindi-English
(Hinglish):

1. **Do they generalise?** What happens when a model trained on one corpus is tested on another?
2. **Can they be dodged?** What happens when someone respells a post on purpose?

Three families of classifier are compared: a statistical baseline, three transformer encoders
(XLM-RoBERTa, MuRIL and IndicBERT) and a small language model fine-tuned with LoRA.

## Results so far

Macro-F1, except where the column says AUC. The transformers are the mean and standard deviation over
three seeds. The AUC column uses the seed-42 runs.

| Model | Own test set (Bohra 2018) | HASOC 2022 | AUC on HASOC 2022 | Every word respelt | Character noise |
|---|---|---|---|---|---|
| TF-IDF, lexicon and logistic regression | 0.642 | 0.435 | 0.518 | 0.594 | 0.480 |
| XLM-RoBERTa | 0.654 ± 0.010 | 0.410 ± 0.057 | 0.518 | 0.641 ± 0.017 | 0.632 ± 0.031 |
| MuRIL | 0.660 ± 0.010 | 0.378 ± 0.032 | 0.496 | 0.607 ± 0.020 | 0.544 ± 0.028 |
| IndicBERT v1 | 0.656 ± 0.015 | 0.411 ± 0.036 | 0.518 | 0.589 ± 0.013 | 0.570 ± 0.008 |

Three things stand out:

- **On their own test set the models tie.** The three transformers are closer together than the spread
  between seeds, and the baseline's 95% bootstrap interval (0.610 to 0.674) covers all of them.
- **None of them transfers to HASOC 2022.** An AUC of 0.5 is guessing, and a coin toss scores macro-F1
  0.500 there. The same baseline does transfer between HASOC 2021 and 2022 (AUC 0.65 and 0.67), which
  points to the difference between the corpora and not to the method. See notebook 26.
- **Respelling works mostly one way.** A single random respelling gets 44% of the hate posts that the
  baseline catches past it. Training on respelt copies cuts that to 23%.

With five-fold cross-validation the baseline scores 0.657 ± 0.005. Notebook 24 adds the language model
to `writing/llm_results.csv` and to the shared tables.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py      # the demo, no GPU needed
python -m pytest                        # the tests, under a minute
```

The demo takes one post and shows the prediction, a SHAP explanation and a fragility flag.
See [app/README.md](app/README.md).

## Where things are

```
app/                          The Streamlit demo
data/                         Corpora, the frozen train/test split and the slur lexicon
notebooks/                    The experiments, numbered in the order they were run
notebooks/hinglish_hate/      The code the notebooks and the demo share
tests/                        Unit tests
writing/                      Every results table (CSV)
writing/figures/              Every figure
writing/probabilities/        Each model's probability for every test post
models/                       Saved models. Not in git, created by notebooks 24 and 25
defence_log.md                What went wrong during the project and what was learnt
MODEL_CITATIONS.md            Sources for every model, dataset and library
```

| Notebooks | What they do | GPU |
|---|---|---|
| 01 to 07 | Explore the data, build the lexicon, features and baseline, cross-validate | No |
| 08, 09, 13 | Fine-tune the three encoders: epochs, learning rate, three seeds | Yes |
| 10 | The two adversarial attacks | No |
| 11, 12, 15 | Collect results, analyse errors, build report tables | No |
| 14 | Save every model's probabilities. Confusion matrices and the confidence score | Yes |
| 16 to 21 | Why scores are limited: English control, learning curves, label noise, model capacity | No (18 and 20 have an optional GPU part) |
| 22, 23 | Bootstrap intervals, the defence on the baseline, feature importance | No |
| 24 | Llama-3.2-3B (or Phi-3-mini) fine-tuned with LoRA | Yes |
| 25 | Adversarial fine-tuning on XLM-RoBERTa and MuRIL | Yes |
| 26 | Final checks: transfer between all three corpora, how each was sampled, HateCheckHIn, the demo's flag | No |

| Module in `hinglish_hate` | Job |
|---|---|
| `loaders.py`, `preprocessing.py` | Read each corpus into one format, clean text, detect script |
| `features.py`, `baseline.py` | TF-IDF and lexicon features, logistic regression, metrics |
| `variants.py`, `attack.py` | Hindi respelling rules, and the two attacks |
| `neural.py` | One interface for the encoders and the LoRA language model |
| `evaluation.py` | Rebuild the shared results tables, including AUC, from saved probabilities |
| `explain.py`, `fragility.py` | SHAP explanation and fragility flag |
| `hatecheck.py` | The Roman-script part of HateCheckHIn |

## Reproducing the results

- **The split is frozen.** `data/splits/` holds 3,659 training and 915 test posts. Load it, never
  recreate it.
- **Seeds.** Single runs use 42. Repeated runs use 42, 1337 and 2024.
- **Hardware changes results slightly.** The same seed on another GPU can move macro-F1 by about 0.015,
  which is inside the spread between seeds.
- **Known limit.** The encoders' epochs were chosen on the test set, so their own-test scores are
  slightly flattering. The language model's settings are chosen on held-out training posts instead.
- **Finding the project.** Notebooks 14 and 24 to 26 look for the project folder in the environment
  variable `HINGLISH_HATE_ROOT`, then on the lab drive, next to the notebook, and in Google Drive.

## Data and ethics

The corpora contain real social media posts, some of them very offensive. They are used under their
authors' terms and must not be redistributed, so keep this repository private. No personal data
was collected. The demo stars out offensive words by default.
