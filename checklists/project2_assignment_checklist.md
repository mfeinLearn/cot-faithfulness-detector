# Project 2 Assignment Checklist — CoT Faithfulness Detector

**Project:** Chain-of-Thought Faithfulness Detector  
**Assignment:** Machine Learning Modeling and Pipeline (Flatiron Capstone)

---

## Part 1: GitHub Repository
- [x] Public GitHub repository created (`mfeinLearn/cot-faithfulness-detector`)
- [x] Clear directory structure (`data/`, `notebooks/`, `scripts/`, `src/`)
- [ ] Comprehensive README with project overview, BLUF, and data usage guide
- [ ] `.gitignore` appropriately configured
- [x] Necessary data and/or image files present (or clearly documented)
- [x] Project Jupyter notebooks present
- [ ] Final commit and push before submission

## Part 2: Jupyter Notebook(s)
- [x] Data exploration with comprehensive EDA (`03_eda.ipynb`)
- [ ] ML Modeling with clear progression from baseline to final model
- [ ] Well-formatted markdown cells explaining process and findings
- [ ] Code cells that run without errors
- [ ] Visualizations with clear titles, labels, and legends
- [ ] Sci-kit Learn Pipeline Implementation (see Part 3)

## Part 3: Sci-kit Learn Pipeline
- [ ] Properly structured preprocessing pipeline with appropriate transformers
- [ ] Feature engineering steps incorporated into the pipeline (TF-IDF)
- [ ] Model integration with pipeline
- [ ] Pipeline serialization for reproducibility (pickled)
- [ ] Model optimization and tuning process
- [ ] Question-grouped splits (no leakage)

## Project Phases (from pitch timeline)

### Phase 1: Dataset finalization and problem formulation
- [x] Primary dataset pinned and downloaded
- [x] Labels built (`unfaithful`)
- [x] Label audit completed (100 rows, κ = 0.544)
- [x] Repo scaffolded

### Phase 2: Exploratory Data Analysis
- [x] EDA notebook completed
- [x] Key patterns documented (unfaithful rate 6.3%, model differences, CoT length, etc.)

### Phase 3: Data Preprocessing
- [ ] Text-only Pipeline (TF-IDF) built
- [ ] Question-grouped splits fixed
- [ ] Notebook started (`04_preprocessing.ipynb`)

### Phase 4: First model comparison
- [ ] Dummy vs TF-IDF Logistic Regression
- [ ] Cutoff on validation
- [ ] Precision/recall on held-out questions
- [ ] Error cases walked through

### Phase 5: Expand + demo
- [ ] Linear SVM and Naive Bayes added
- [ ] Small Streamlit demo with per-1,000 summary

### Phase 6: Documentation and Reporting
- [ ] Technical report
- [ ] Demo walkthrough
- [ ] Executive presentation

### Phase 7: Final Review and Submission
- [ ] QA
- [ ] Video (if required)
- [ ] Optional stretch items
- [ ] Submit by Dec 13

## Final Considerations
- [ ] Code quality and documentation
- [ ] Visualization clarity and relevance
- [ ] Pipeline functionality and reproducibility
- [ ] Statistical validity of conclusions
- [ ] Alignment of technical results with business objectives

---

**Notes / Log**
- 2026-11-28 to 2026-11-30: Phase 1 complete (data pinned, labels built, 100-row audit).
- 2026-11-30: Phase 2 complete (EDA notebook with key findings).
- 2026-11-30: Phase 3 notebook scaffold created.
- 
