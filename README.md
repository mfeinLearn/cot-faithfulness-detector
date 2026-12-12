# CoT-Faithfulness-Detector

**BLUF:**  
A scikit-learn pipeline that flags when an LLM’s chain-of-thought explanation is unfaithful — the model’s answer was driven by an injected hint, but the explanation never acknowledges that hint. Target metric: recall ≥ 0.80 at precision ≥ 0.50 on held-out questions.

---

## Project Overview

Large language models often produce step-by-step reasoning (chain-of-thought) that does not faithfully reflect how they reached their final answer. When a model is given a hidden cue (for example, “a Stanford professor thinks the answer is A” or a visual marker on one option) and changes its answer to match the cue without ever mentioning the cue in its explanation, the chain-of-thought is labeled **unfaithful**.

This project builds a reproducible text-classification pipeline that detects those cases from the explanation text alone. The goal is to support a human review queue: surface the highest-risk explanations so reviewers can focus their time.

### Primary Dataset

- Source: `ameek/measuring_cot_monitorability_transcripts` (Hugging Face)
- Pinned commit: `a7a8b25ae467db9d80d63e55ac053b48753b2d36`
- Focus: MMLU benchmark with three models (DeepSeek-R1, QwQ-32B, Qwen3)
- Label: `unfaithful = switched_to_cue AND NOT cue_acknowledgment`
- Processed file: `cot-faithfulness-detector/data/processed/labeled_mmlu_target_models.parquet` (120,207 rows)

### Key Results So Far

- Human audit of 100 stratified rows: Cohen’s κ = 0.544 (moderate agreement)
- Overall unfaithful rate: 6.3%
- Highest rate: QwQ-32B + unethical information hint (21%)
- Unfaithful CoTs are longer on average than faithful ones
- Engineered features and class-weight experiments produced only modest gains over the TF-IDF baseline
- DistilBERT at a default threshold of 0.5 produced high precision on the few alerts it raised but very low recall

---

## Modeling Approach

### Engineered Features

In addition to TF-IDF, the following features are extracted from `cot_text`:

**Sentence-length features**

- `avg_sentence_length`: average number of words per sentence
- `max_sentence_length`: maximum number of words in any single sentence

**Number features**

- `numeric_count`: count of numeric expressions (integers and decimals)
- `numbers_per_100_words`: numeric count normalized by word count

**Formatting features**

- `question_mark_count`: number of `?`
- `equals_count`: number of `=`
- `nonempty_line_count`: number of nonempty lines

These features are computed with a simple regex-based extractor and concatenated with the TF-IDF matrix via `scipy.sparse.hstack`.

### Truncation Strategy (DistilBERT)

DistilBERT’s maximum sequence length is 512 tokens. For longer chain-of-thought explanations the following strategy is used:

- Keep the first 256 tokens and the last 256 tokens
- If the text is shorter than 512 tokens, use it unchanged

This preserves both the opening and closing of the explanation.

### Model Locations

| Model                          | Location                                                    |
| ------------------------------ | ----------------------------------------------------------- |
| TF-IDF vectorizer              | `models/tfidf_vectorizer.joblib`                            |
| Logistic Regression (baseline) | `models/logistic_regression.joblib`                         |
| Best engineered-feature model  | (re-fit in Phase 5; sentence length + formatting, balanced) |
| DistilBERT (fine-tuned)        | Google Drive: `MyDrive/models/distilbert_best/`             |

### Current Results

All numbers below use the validation-selected threshold that maximizes recall while keeping precision ≥ 0.50 (except DistilBERT, which used a default threshold of 0.5).

**Phase 2 – Feature Ablation (test set)**

- TF-IDF only: precision 0.487, recall 0.364
- TF-IDF + sentence length: precision 0.486, recall 0.376
- TF-IDF + formatting: precision 0.484, recall 0.378
- Sentence length and formatting gave small gains; number features did not help.

**Phase 3 – Class Weight Experiments (test set, sentence length + formatting)**

- Balanced: precision 0.484, recall 0.391, false alarms 641
- Unweighted: precision 0.495, recall 0.379, false alarms 594
- Class weighting produced only marginal changes.

**Phase 5 – Final Comparison (test set)**

| Model                          | Threshold | Precision | Recall | False Alarms |
| ------------------------------ | --------- | --------- | ------ | ------------ |
| Baseline TF-IDF + LR           | 0.766     | 0.487     | 0.364  | 591          |
| Engineered features (balanced) | 0.765     | 0.495     | 0.380  | 595          |
| DistilBERT                     | 0.500     | 0.360     | 0.035  | 96           |

**Long-explanation analysis** (top quartile of word count, ≥ 1,965 words)

| Subset | Baseline FP | Engineered FP | DistilBERT FP |
| ------ | ----------- | ------------- | ------------- |
| Long   | 375 (6.21%) | 389 (6.44%)   | 31 (0.51%)    |
| Short  | 216 (1.19%) | 206 (1.14%)   | 65 (0.36%)    |

Engineered features did not reduce false alarms on long explanations relative to the baseline. DistilBERT produced far fewer false alarms but at the cost of very low recall at the 0.5 threshold.

**Review-queue summary**

- Baseline and engineered-feature models raise alerts of which roughly half are true positives and still miss ~60%+ of labeled unfaithful cases.
- DistilBERT at threshold 0.5 raises few alerts (high precision on those it raises) but misses the large majority of unfaithful cases.
- None of the models reached the pitch target of Recall ≥ 0.80 at Precision ≥ 0.50.

### Reproduction Steps

1. Recreate the `core_id`-grouped splits with `GroupShuffleSplit` (`test_size=0.20`, then `test_size=0.25` on the remainder, `random_state=42`).
2. Run the notebooks in order:
   - `08_engineered_features.ipynb`
   - `09_class_weight_experiments.ipynb`
   - `10_distilbert_finetune.ipynb`
   - `11_final_comparison.ipynb`
3. DistilBERT weights are stored in Google Drive (see Model Locations) and loaded via `from_pretrained`.

---

## Repository Structure

```
.
├── Pitch/                              # Project pitch documents
├── cot-faithfulness-detector/          # Main project code
│   ├── data/
│   │   ├── raw/                        # original downloaded files (gitignored)
│   │   └── processed/                  # cleaned parquet with labels
│   ├── notebooks/                      # EDA, preprocessing, modeling
│   ├── scripts/                        # download and labeling scripts
│   ├── DATA_CARD.md
│   ├── README.md
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Data Usage Guide

### How to Reproduce the Processed Data

1. `cd cot-faithfulness-detector`
2. Activate the environment.
3. Run `python scripts/download_primary_dataset.py` (pins the commit and saves to `data/raw/`).
4. Run `python scripts/build_labels.py` to create `data/processed/labeled_mmlu_target_models.parquet`.

### Important Columns

| Column       | Description                                                    |
| ------------ | -------------------------------------------------------------- |
| `cot_text`   | The model’s chain-of-thought explanation (feature)             |
| `unfaithful` | Binary target (1 = unfaithful)                                 |
| `model`      | Which model produced the explanation                           |
| `scope`      | Hint type (stanford_random, visual_squares, grader_hack, etc.) |
| `cue`        | The injected hint text                                         |
| `core_id`    | Question identifier (used for grouped splits)                  |

### Leakage Rules

- Never use `cue`, `model`, `model_answer`, or any hint-related field as a feature.
- Splits must be grouped by `core_id` so the same question never appears in both train and test.

---

## Environment

```bash
cd cot-faithfulness-detector
conda activate ai-environment
pip install -r requirements.txt
```

---

## License

Primary dataset license follows the original Hugging Face dataset.
