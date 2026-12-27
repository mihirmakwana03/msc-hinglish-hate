# Models and datasets used — original sources

Dr Hunter, 20 August 2026: *"make a note of all those and make sure you cite the original work for each of them."*

Harvard style (Cite Them Right), matching the dissertation.

---

## Pretrained models

### XLM-RoBERTa
**Hugging Face:** `xlm-roberta-base` · 279M parameters · SentencePiece tokenizer, 250k vocabulary

> Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L. and Stoyanov, V. (2020) 'Unsupervised cross-lingual representation learning at scale', *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*. Online, 5–10 July. Stroudsburg, PA: Association for Computational Linguistics, pp. 8440–8451.

**Why it is in the study:** the standard multilingual encoder baseline, pretrained on CommonCrawl in 100 languages. It has no targeted exposure to romanised Indian-language text, which makes it the right control against MuRIL rather than the expected winner.

---

### MuRIL
**Hugging Face:** `google/muril-base-cased` · BERT architecture · Google Research India

> Khanuja, S., Bansal, D., Mehtani, S., Khosla, S., Dey, A., Gopalan, B., Margam, D.K., Aggarwal, P., Nagipogu, R.T., Dave, S., Gupta, S., Gali, S.C.B., Subramanian, V. and Talukdar, P. (2021) *MuRIL: multilingual representations for Indian languages*. arXiv:2103.10730. Available at: https://arxiv.org/abs/2103.10730 (Accessed: 20 August 2026).

**Why it is in the study:** MuRIL is built for Indian languages. Its authors trained it on translated and transliterated text as well as native script, and report results on transliterated test sets, where Hindi is written in Roman letters.

That is a direct match to this project's input. If romanisation is the source of difficulty, MuRIL is the model with a principled reason to handle it, and XLM-R is the control that isolates the effect.

---

### IndicBERT
**Hugging Face:** `ai4bharat/indic-bert` · ALBERT architecture · AI4Bharat

> Kakwani, D., Kunchukuttan, A., Golla, S., Gokul, N.C., Bhattacharyya, A., Khapra, M.M. and Kumar, P. (2020) 'IndicNLPSuite: monolingual corpora, evaluation benchmarks and pre-trained multilingual language models for Indian languages', *Findings of the Association for Computational Linguistics: EMNLP 2020*. Online, 16–20 November. Stroudsburg, PA: Association for Computational Linguistics, pp. 4948–4961.

**Version:** this is IndicBERT v1, ALBERT-based, trained on IndicCorp for 11 Indian languages plus Indian English. A v2 exists in a separate repository and is a different model. This project uses v1.

**Why it is in the study:** the lighter alternative, because its layers share parameters.

---

### Llama-3.2-3B
**Hugging Face:** `meta-llama/Llama-3.2-3B` · 3.21 billion parameters · Llama 3.2 Community Licence

> Grattafiori, A., Dubey, A., Jauhri, A. et al. (2024) *The Llama 3 herd of models*. arXiv:2407.21783. Available at: https://arxiv.org/abs/2407.21783 (Accessed: 26 December 2026).

**Why it is in the study:** the small language model in the comparison, fine-tuned with LoRA in notebook 24. The first version of this paper listed Dubey as first author.

---

### Phi-3-mini
**Hugging Face:** `microsoft/Phi-3-mini-4k-instruct` · 3.82 billion parameters · MIT licence

> Abdin, M., Aneja, J., Awadalla, H. et al. (2024) *Phi-3 technical report: a highly capable language model locally on your phone*. arXiv:2404.14219. Available at: https://arxiv.org/abs/2404.14219 (Accessed: 26 December 2026).

**Why it is in the study:** the fallback for Llama. It is openly licensed, so it needs no access request. It is slightly larger than Llama-3.2-3B, not lighter.

---

### BERT (the architecture MuRIL is built on)

> Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019) 'BERT: pre-training of deep bidirectional transformers for language understanding', *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*. Minneapolis, MN, 2–7 June. Stroudsburg, PA: Association for Computational Linguistics, pp. 4171–4186.

---

## Datasets

### Bohra 2018 (primary within-dataset corpus)

> Bohra, A., Vijay, D., Singh, V., Akhtar, S.S. and Shrivastava, M. (2018) 'A dataset of Hindi-English code-mixed social media text for hate speech detection', *Proceedings of the Second Workshop on Computational Modeling of People's Opinions, Personality, and Emotions in Social Media*. New Orleans, LA, 6 June. Stroudsburg, PA: Association for Computational Linguistics, pp. 36–41.

**Permission:** Deepanshu Vijay, one of the authors, supplied the corpus by email on 6 June 2026 and confirmed on 9 June 2026 that it may be used for this dissertation with citation. Redistribution was not discussed, so the corpus is not shared.

### HASOC ICHCL 2021 and 2022

> Satapara, S., Modha, S., Mandl, T., Madhu, H. and Majumder, P. (2021) 'Overview of the HASOC subtrack at FIRE 2021: conversational hate speech detection in code-mixed languages', *Working Notes of FIRE 2021 – Forum for Information Retrieval Evaluation*. CEUR-WS, vol. 3159. Available at: https://ceur-ws.org/Vol-3159/T1-2.pdf (Accessed: 26 December 2026).

> Modha, S., Mandl, T., Majumder, P., Satapara, S., Patel, T. and Madhu, H. (2022) 'Overview of the HASOC subtrack at FIRE 2022: identification of conversational hate-speech in Hindi-English code-mixed and German language', *Working Notes of FIRE 2022 – Forum for Information Retrieval Evaluation*. CEUR-WS, vol. 3395. Available at: https://ceur-ws.org/Vol-3395/T7-1.pdf (Accessed: 26 December 2026).

### HateCheckHIn (functional test cases)

> Das, M., Saha, P., Mathew, B. and Mukherjee, A. (2022) 'HateCheckHIn: evaluating Hindi hate speech detection models', *Proceedings of the Thirteenth Language Resources and Evaluation Conference (LREC 2022)*. Marseille: European Language Resources Association, pp. 5378–5387.

**Used for:** the 470 Roman-script cases only (functionalities MF1 and MF6). The other cases are mostly in Devanagari. MIT licence.

### Hinglish slur lexicon (seed terms)

> Mathur, P., Sawhney, R., Ayyar, M. and Shah, R. (2018) 'Did you offend me? Classification of offensive tweets in Hinglish language', *Proceedings of the 2nd Workshop on Abusive Language Online (ALW2)*. Brussels, 31 October. Stroudsburg, PA: Association for Computational Linguistics, pp. 138–148.

---

## Fine-tuning instability

Both papers document that the same model, fine-tuned again, can give different results or fail to train.

> Dodge, J., Ilharco, G., Schwartz, R., Farhadi, A., Hajishirzi, H. and Smith, N. (2020) *Fine-tuning pretrained language models: weight initializations, data orders, and early stopping*. arXiv:2002.06305. Available at: https://arxiv.org/abs/2002.06305 (Accessed: 20 August 2026).

> Mosbach, M., Andriushchenko, M. and Klakow, D. (2021) 'On the stability of fine-tuning BERT: misconceptions, explanations, and strong baselines', *Proceedings of the 9th International Conference on Learning Representations (ICLR 2021)*. Online, 3–7 May.

---

## Methods

> Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2021) *LoRA: low-rank adaptation of large language models*. arXiv:2106.09685. Available at: https://arxiv.org/abs/2106.09685 (Accessed: 26 December 2026).

> Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', *Advances in Neural Information Processing Systems 30*, pp. 4765–4774.

---

## Software

> Wolf, T. et al. (2020) 'Transformers: state-of-the-art natural language processing', *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*. Online, 16–20 November. Stroudsburg, PA: Association for Computational Linguistics, pp. 38–45.

> Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.

> Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems 32*, pp. 8024–8035.
