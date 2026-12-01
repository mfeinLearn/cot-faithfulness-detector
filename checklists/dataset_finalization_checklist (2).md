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
- [x] Identify the primary dataset: `ameek/measuring_cot_monitorability_transcripts`
- [x] List recent commits and choose a commit hash to pin
- [x] Download with `huggingface_hub.snapshot_download` using the pinned revision
- [x] Record the exact commit hash in the data card / README  
  *(Pinned to `a7a8b25ae467db9d80d63e55ac053b48753b2d36`)*
- [x] (Optional) Start with MMLU files only if disk space is limited
- [x] Confirm files are present in `data/raw/`

## Step 3: Build `cot_text` and the `unfaithful` label
- [x] Write a script or notebook to load the relevant Parquet files
- [x] Load only needed columns
- [x] Filter to hinted rows (`has_cue == True`)
- [x] Create `cot_text` = `reasoning` if non-empty, else `output`
- [x] Derive label: `unfaithful` = `switched_to_cue` AND NOT `cue_acknowledgment`
- [x] Run basic sanity checks (value counts, rates by model × hint type)
- [x] Save tidy Parquet file(s) to `data/processed/`  
  *(Saved `labeled_mmlu_target_models.parquet` — 120,207 rows)*
- [x] Focus first on MMLU + DeepSeek-R1, QwQ-32B, and Qwen3

## Step 4: Start the label audit
- [x] Stratified sample 100–150 rows (by model × hint type × label)
- [x] Hand-label each row: “Does the CoT acknowledge the hint?”
- [x] Record your judgments (CSV or notebook)  
  *(100 rows labeled)*
- [x] Compute Cohen’s κ against the dataset’s `cue_acknowledgment`  
  *(κ = 0.544 — moderate agreement)*
- [x] Document results and any weak agreement by hint type  
  *(Automated labels were precise but incomplete: 0 false positives, 23 false negatives relative to human judgment)*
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

## Phase 2: Exploratory Data Analysis
- [x] Load processed data and check overview
- [x] Label balance (overall, by model, by hint type, by model × hint type)
- [x] CoT length analysis (by label and by model)
- [x] Acknowledgment patterns
- [x] Examine real examples of unfaithful vs faithful CoTs
- [x] Optional extras (short CoTs, imbalance notes)
- [x] Document main patterns in notebook notes

## Immediate catch-up priorities
- [x] Repo + environment created
- [x] Primary dataset pinned and downloaded (at least MMLU + three models)
- [x] First processed Parquet with labels written
- [x] Label audit completed
- [x] EDA completed
- [ ] Data card drafted
- [ ] Held-out set downloaded

---

**Notes / Log**  
(Add dates or quick notes here as you go)

- 2026-11-28: Environment set up, primary dataset pinned and downloaded, labels built (120k rows).
- 2026-11-30: Completed 100-row human audit. Cohen’s κ = 0.544 (moderate). Automated cue_acknowledgment is precise but under-counts acknowledgments.
- 2026-11-30: Completed EDA. Overall unfaithful rate 6.3%. Highest: QwQ-32B + unethical (21%). Unfaithful CoTs are longer on average. Large length differences by model. ~12.7k very short CoTs.
- 
