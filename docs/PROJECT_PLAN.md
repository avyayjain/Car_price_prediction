# Project Plan — CarDekho Used-Car Price Intelligence

Authoritative reference: [`docs/MASTER_DEVELOPMENT_SPEC.md`](MASTER_DEVELOPMENT_SPEC.md)

---

## Phase Roadmap, Objectives, Deliverables & Acceptance Criteria

### Phase 00: Project Setup and Environment `[COMPLETED — Commit 0ca5547]`
- **Objectives:** Inspect existing repository and Python environments; preserve existing `.venv` (Python 3.9.6); create dedicated Python 3.10.17 environment (`.venv-cardekho`); establish exact directory structure, importable `cardekho` package, centralized YAML config, structured logging, reproducible dependencies, Ruff/pytest/pre-commit tooling, and core documentation.
- **Deliverables:** Directory tree with `.gitkeep` placeholders, `src/cardekho/*`, `configs/config.yaml`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.env.example`, `.pre-commit-config.yaml`, `Makefile`, `LICENSE`, `README.md`, `tests/test_project_setup.py`, and initial `docs/*` files.
- **Acceptance Criteria:** `cardekho` imports from `src/cardekho`, all dependencies import cleanly on Python 3.10.17, `pytest` passes 100%, `ruff check` and `ruff format --check` pass with zero errors, `.venv` remains untouched, and tracking docs reflect actual verified results.

### Phase 01: Business Understanding and Dataset Acquisition `[COMPLETED — Commit c20252e]`
- **Objectives:** Formalize business success criteria and pricing intelligence use cases; acquire the CarDekho raw dataset into `data/raw/`; inspect raw schema without data leakage; update `configs/config.yaml` and `docs/DATA_DICTIONARY.md` with observed facts.
- **Deliverables:** Verified raw CSV (`data/raw/cardekho_dataset.csv`), `notebooks/01_Business_Understanding.ipynb`, `notebooks/02_Dataset_Acquisition_and_Initial_Inspection.ipynb`, `docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md`, `docs/DATA_DICTIONARY.md`, `reports/dataset_source.md`, `reports/dataset_suitability_report.md`, and `tests/test_phase01_acquisition.py`.
- **Acceptance Criteria:** Raw file integrity verified (`15,411 × 14`, byte size and SHA-256 checksum documented); zero unverified schema assumptions; executed notebooks succeed reproducibly; `DATA_DICTIONARY.md` reflects actual CSV columns.

### Phase 02: Data Understanding and Exploratory Data Analysis (EDA) `[COMPLETED — Commit cb6cb7f / 54977db]`
- **Objectives:** Profile distributions, missingness, duplicates, outliers, unit inconsistencies, target (`selling_price`) skewness, age/depreciation patterns, brand resale signals, and all 7 flagged data-quality anomalies without altering raw data.
- **Deliverables:** Read-only helper module `src/cardekho/eda.py`, unit tests `tests/test_eda.py`, executed notebook `notebooks/03_Exploratory_Data_Analysis.ipynb` (Sections A–H), `22` summary CSV tables in `reports/tables/`, `12` static PNG figures + `1` interactive HTML chart in `reports/figures/`, `reports/eda_findings.md`, and `reports/data_quality_issue_register.md`.
- **Acceptance Criteria:** All findings backed by executed notebook/script outputs; raw CSV SHA-256 verified unchanged; anomalies and Phase 03 preparation implications explicitly catalogued in `reports/data_quality_issue_register.md`, `docs/DATA_DICTIONARY.md`, and `docs/DECISIONS.md`.

### Phase 03: Data Cleaning and Preparation `[COMPLETED — Commits dbd2b69 / 7593c80]`
- **Objectives:** Implement deterministic, idempotent, testable cleaning functions in `src/cardekho/` handling `DQ-01` through `DQ-07` without mutating raw data or fitting data-dependent imputers/scalers across split boundaries.
- **Deliverables:** Modular cleaning modules (`src/cardekho/cleaning_rules.py`, `cleaning_validation.py`, `cleaning.py`), unit/edge-case/integration tests (`tests/test_cleaning.py`), gitignored interim dataset (`data/interim/cardekho_cleaned.csv`, `15,244 × 17`), audit reports (`reports/cleaning_report.md`, `duplicate_audit.csv`, `odometer_anomaly_audit.csv`, `category_normalisation_mapping.csv`, `figures/cleaning_before_after_summary.png`), and updated `docs/DATA_DICTIONARY.md` / `docs/DECISIONS.md`.
- **Acceptance Criteria:** Cleaning pipeline is deterministic, idempotent (`f(f(x)) == f(x)`), verified against unaltered raw SHA-256, and covered by passing unit & edge-case tests.

### Phase 04: Train/Validation/Test Splitting and Leakage-Safe Data Preparation `[COMPLETED — Commit 1c08164]`
- **Objectives:** Perform reproducible 70% / 15% / 15% two-stage price-quantile stratified partitioning (`random_state=42`, `pd.qcut` with `q=10` and deterministic fallback), deterministic `record_id` & `split_manifest.csv`, training-only 5-fold shuffled KFold CV configuration, and strict split/leakage validation while deferring imputation/scaling/encoding to downstream training pipelines.
- **Deliverables:** Splitting module (`src/cardekho/splitting.py`), unit/edge-case/integration tests (`tests/test_splitting.py`), executed notebook (`notebooks/04_Data_Splitting_and_Preparation.ipynb`), gitignored processed splits & manifest (`data/processed/{train,validation,test,split_manifest}.csv`), `reports/split_report.md`, and updated `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md` (`DEC-016`), `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Acceptance Criteria:** Zero row overlap across splits; complete dataset coverage; proportions verified (`10,670 / 2,287 / 2,287`); zero leakage (`record_id` and `dq_flag_*` excluded from predictors); raw and cleaned CSV SHA-256 unchanged; reload validation passes 100%.

### Phase 05: Feature Engineering and Leakage-Safe Preprocessing `[COMPLETED — Commit 8e8277e / d71903f]`
- **Objectives:** Build reusable sklearn-compatible feature engineering (`DomainFeatureEngineer`), numeric/categorical/outlier-clipping preprocessing pipelines (`PREPROCESSING_CONFIG_SPECS` A–J), training-fold-only regression feature selection (`VarianceThreshold`, `f_regression`, `mutual_info_regression`), and numerical-only PCA dimensionality reduction experiments strictly inside `data/processed/train.csv` CV folds.
- **Deliverables:** Modular Python modules (`src/cardekho/feature_engineering.py`, `preprocessing.py`, `feature_selection.py`, `dimensionality_reduction.py`), 4 comprehensive test suites (`tests/test_feature_engineering.py`, `test_preprocessing.py`, `test_feature_selection.py`, `test_dimensionality_reduction.py`), executed notebook (`notebooks/05_Feature_Engineering_and_Preprocessing.ipynb`), 4 figures in `reports/figures/phase05_*.png`, 4 detailed Markdown reports (`reports/feature_engineering_report.md`, `preprocessing_experiments.md`, `feature_selection_report.md`, `dimensionality_reduction_report.md`), and updated `docs/DECISIONS.md` (`DEC-017`) / `docs/DATA_DICTIONARY.md`.
- **Acceptance Criteria:** All fitting/selection/PCA strictly confined to 5-fold CV training splits inside `train.csv`; `validation.csv` and `test.csv` never touched; no global pre-CV feature selection; PCA treated strictly as experimental; zero final models trained.

### Phase 06: Regression Model Development `[COMPLETED — Pending Approval]`
- **Objectives:** Implement and compare all 7 candidate regression models (`DummyRegressor`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `SVR`, `XGBRegressor`, `CatBoostRegressor`) across 33 rational experiments under both `raw` `selling_price` and `log1p(selling_price)` target formulations, using fold-isolated `Pipeline` and `ColumnTransformer` preprocessing without touching `test.csv`.
- **Deliverables:** Modular Python modules (`src/cardekho/model_registry.py`, `modeling.py`, `model_evaluation.py`, `model_experiments.py`), executed notebook (`notebooks/06_Regression_Model_Development.ipynb`), `15` Phase 06 unit/contract tests (`tests/test_phase06_modeling.py`, `test_phase06_evaluation.py`), CSV/Markdown artifacts (`reports/model_benchmark_report.md`, `model_selection_decision.md`, `cross_validation_results.csv`, `validation_model_comparison.csv`, `model_experiment_register.csv`, `experiment_log.csv`, `tables/phase06_cv_fold_results.csv`), `4` figures (`reports/figures/phase06_*.png`), and provisional validation artifact (`models/provisional_phase06_candidate.joblib` + metadata JSON).
- **Acceptance Criteria:** All 7 model families benchmarked via 5-fold CV on `train.csv` and shortlisted models compared on `validation.csv` using INR-scale metrics (`MAE`, `RMSE`, `R²`, `MdAPE`); `data/processed/test.csv` completely untouched; `models/final_model.joblib` intentionally not created.

### Phase 07: Cross-Validation, Hyperparameter Tuning and Final Evaluation
- **Objectives:** Run 5-fold shuffled KFold CV (`random_state=42`) on the training partition; tune top models with Optuna on training CV/validation; select final model on validation performance; refit final pipeline on train + validation; evaluate **once** on the untouched test set; persist complete preprocessing + model artifact and metadata.
- **Deliverables:** Tuned pipeline, `reports/experiment_log.csv` entries, final test evaluation table, persisted `models/final_model.joblib` and `models/model_metadata.json`.
- **Acceptance Criteria:** Test set evaluated strictly once after model selection; final artifact bundles preprocessing + estimator and passes serialization roundtrip tests.

### Phase 08: Explainability, Clustering and Business Intelligence
- **Objectives:** Compute permutation importance, SHAP explanations, and feature ablation; run exploratory clustering for market segmentation (separate from predictive pipeline); deliver depreciation-by-age, brand-resale retention, and asking-vs-predicted price intelligence analyses.
- **Deliverables:** Explainability plots (`reports/figures/`), segmentation & business intelligence tables (`reports/tables/`), and business insights summary.
- **Acceptance Criteria:** Explanations align with domain sanity checks; business intelligence outputs directly support Streamlit decision features.

### Phase 09: Streamlit Application and Final Delivery
- **Objectives:** Build modular Streamlit application in `app/` consuming the persisted pipeline for single-car price prediction, market deal assessment (asking vs. estimated price), depreciation/brand insights, and explainability views; validate user inputs; complete `docs/USER_GUIDE.md` and final QA.
- **Deliverables:** Working Streamlit app in `app/`, input validation tests, complete `docs/USER_GUIDE.md`, updated `README.md`, and final project review report.
- **Acceptance Criteria:** App launches cleanly, rejects invalid inputs gracefully, produces predictions matching saved pipeline tests, and all documentation/tests pass.
