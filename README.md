# Machine Learning Modeling and Pipeline Capstone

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
└── README.md                           # this file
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
This project code is for educational use (Flatiron School capstone).
