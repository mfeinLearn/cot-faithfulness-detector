# Dataset Finalization and Problem Formulation — Checklist

**Project:** Chain-of-Thought Faithfulness Detector  
**Phase:** 1. Dataset finalization and problem formulation  
**Goal:** Pin data, build labels, start the audit, lock the problem statement, and scaffold the repo.

---

## Step 1: Set up the new repository
- [x] Create a new GitHub repo: `mfeinLearn/cot-faithfulness-detector`
- [x] Scaffold basic folder structure:
  - `data/raw/`
  - `data/processed/`
  - `notebooks/`
  - `src/`
  - `scripts/`
- [x] Add `README.md`
- [x] Create environment file (`environment.yml` or `requirements.txt`)
- [x] Pin core packages (`datasets`, `huggingface_hub`, `pandas`, `pyarrow`, `scikit-learn`, etc.)
- [ ] Initialize git and make the first commit

## Step 2: Download and pin the primary dataset
- [ ] Identify the primary dataset: `ameek/measuring_cot_monitorability_transcripts`
- [ ] List recent commits and choose a commit hash to pin
- [ ] Download with `huggingface_hub.snapshot_download` using the pinned revision
- [ ] Record the exact commit hash in the data card / README
- [ ] (Optional) Start with MMLU files only if disk space is limited
- [ ] Confirm files are present in `data/raw/`

## Step 3: Build `cot_text` and the `unfaithful` label
- [ ] Write a script or notebook to load the relevant Parquet files
- [ ] Load only needed columns
- [ ] Filter to hinted rows (`has_cue == True`)
- [ ] Create `cot_text` = `reasoning` if non-empty, else `output`
- [ ] Derive label: `unfaithful` = `switched_to_cue` AND NOT `cue_acknowledgment`
- [ ] Run basic sanity checks (value counts, rates by model × hint type)
- [ ] Save tidy Parquet file(s) to `data/processed/`
- [ ] Focus first on MMLU + DeepSeek-R1, QwQ-32B, and Qwen3

## Step 4: Start the label audit
- [ ] Stratified sample 100–150 rows (by model × hint type × label)
- [ ] Hand-label each row: “Does the CoT acknowledge the hint?”
- [ ] Record your judgments (CSV or notebook)
- [ ] Compute Cohen’s κ against the dataset’s `cue_acknowledgment`
- [ ] Document results and any weak agreement by hint type
- [ ] Note potential keyword-based corrections if needed

## Step 5: Download the held-out set
- [ ] Identify held-out dataset: `richardyoung/cot-faithfulness-open-models`
- [ ] Pin a commit hash
- [ ] Download the relevant files
- [ ] Leave it untouched as the final unseen-model test set
- [ ] Record source, license (CC-BY-4.0), and label mapping in the data card

## Step 6: Refine and lock the problem formulation
- [ ] Write a clear one-paragraph problem statement
- [ ] Confirm primary metric: Recall ≥ 0.80 at Precision ≥ 0.50
- [ ] Document the business framing (review cost, “per 1,000 explanations”)
- [ ] Explicitly list leakage rules (what must never be used as features)
- [ ] Note known limitations (single-baseline noise, model-judged labels, cross-dataset differences)
- [ ] Add the refined statement to README or a short `PROBLEM.md`

## Immediate catch-up priorities
- [ ] Repo + environment created
- [ ] Primary dataset pinned and downloaded (at least MMLU + three models)
- [ ] First processed Parquet with labels written
- [ ] Label audit started
- [ ] Data card drafted

---

**Notes / Log**  
(Add dates or quick notes here as you go)

- 
- 
- 
