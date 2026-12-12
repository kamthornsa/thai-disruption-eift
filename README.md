# Event-Invariant Fine-Tuning for Thai Business Disruption Detection

Data, lexicon, synthetic set, code and result tables for the paper
*Event-Invariant Fine-Tuning for Business Disruption Detection in Thai News under Temporal Shift*.

## Contents

| Path | What it is |
|---|---|
| `data/labels.csv` | 2,266 articles: id, URL, outlet, date, quarter, split, gold label and event type, LLM pre-annotation, calendar weak label, and the label/type/confidence from an independent GPT-5 pass (all articles) |
| `data/synthetic_eift.tsv` | 208 LLM-written items used for anticipated-event augmentation (104 positives, 104 matched hard negatives) with event type and theme |
| `data/event_lexicon.txt` | Event-cue lexicon (regular expressions) fixed at the training cut-off |
| `data/weak_label_calendar.csv` | Quarterly event calendar behind the temporal weak labels |
| `docs/annotation_guideline.md` | Annotation guideline and the instructions given to the second-pass LLM (Thai, with English summary) |
| `code/ThaiDisruption_all_experiments.ipynb` | Full pipeline (Colab): TF-IDF baselines, masking, LOEO, augmentation, WangchanBERTa |
| `code/ThaiDisruption_E4b_10seeds.ipynb` | Ten-seed WangchanBERTa runs, threshold analysis, paired seed tests |
| `code/exp0*.py`, `code/thai_prep.py` | Stand-alone scripts for the TF-IDF experiments (paths refer to the original project layout) |
| `code/make_blind.py`, `code/compute_agreement.py` | Builder of the label-free files given to the second LLM, and agreement computation |
| `results/` | Result tables behind every number in the paper |

## Article text

Article text is **not** redistributed (copyright of the publishers). `labels.csv` gives the source URL of every article.
The notebooks expect `data/D1_preprocessed.parquet` with columns `url, headline_clean, body_clean, tokens_str, quarter_str`
in the row order of `labels.csv` (id `N0000`–`N2265`); rebuild it from the URLs with your own scraper and PyThaiNLP `newmm` segmentation.

## Labels

- `disruption_gold`, `type_gold`: LLM pre-annotation reviewed in full by one expert (gold standard used in the paper).
- `disruption_gpt5`, `type_gpt5`, `confidence_gpt5`: independent second pass by GPT-5 (ChatGPT interface, guideline only, no access to the gold labels). Not a human annotation; on the test period these labels are the zero-shot LLM baseline.
- `weak_label_calendar`: publication-quarter label (baseline supervision); empty for 2025.
- Event types: `epidemic`, `flood`, `energy`, `financial`, `other`, `none`.
- Split: `train` = published up to 2022Q4, `test` = 2023Q1–2025Q4.

## Licence

- Code (`code/`): MIT License, see `LICENSE`.
- Labels, lexicon, synthetic items, guideline and result tables (`data/`, `docs/`, `results/`): CC BY 4.0, see `LICENSE-DATA.md`.
- News article text is not included and remains the copyright of its publishers.

## Citation

See `CITATION.cff`. A reference to the article will be added once it is published.
