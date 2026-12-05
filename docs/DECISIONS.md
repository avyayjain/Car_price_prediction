# Architectural & Methodological Decisions (`DECISIONS.md`)

This log records significant technical, tooling, and methodological decisions made throughout the CarDekho Used-Car Price Intelligence project.

---

## DEC-001: Dedicated Python 3.10.17 Environment (`.venv-cardekho`)
- **Date:** 2026-12-05
- **Phase:** Phase 00
- **Status:** Approved (per Master Development Specification Section 2)
- **Context:** The repository initially contained a PyCharm-created `.venv` running Python 3.9.6 (`pip` + `setuptools` only). Python 3.10.17 is available locally via `uv`.
- **Decision:** Create a separate project virtual environment `.venv-cardekho` using Python 3.10.17 (`uv venv .venv-cardekho --python 3.10.17`), and leave the pre-existing `.venv` completely untouched.
- **Rationale:** Satisfies modern typing and library compatibility across `scikit-learn`, `catboost`, `xgboost`, `shap`, and `streamlit` while honoring the strict requirement not to delete or overwrite `.venv`.

## DEC-002: `src/` Package Layout with Package Name `cardekho`
- **Date:** 2026-12-05
- **Phase:** Phase 00
- **Status:** Approved
- **Context:** The project must be importable, modular, and testable without accidental relative-import leakage from the repository root.
- **Decision:** Configure `pyproject.toml` with `setuptools` package discovery rooted at `src/` (`cardekho` package) and install in editable mode (`--no-deps -e .`), alongside `pythonpath = ["src"]` in pytest configuration.
- **Rationale:** Guarantees consistent imports across tests, notebooks, scripts, and the future Streamlit application.

## DEC-003: Pinned Reproducible Dependencies in `requirements.txt` and `requirements-dev.txt`
- **Date:** 2026-12-05
- **Phase:** Phase 00
- **Status:** Approved
- **Context:** Spec Section 4 requires compatible, reproducible dependency versions rather than unpinned or blindly newest releases.
- **Decision:** Resolve and pin verified compatible versions for Python 3.10.17 via `uv pip compile` (`pandas==2.2.3`, `numpy==2.0.2`, `scipy==1.14.1`, `scikit-learn==1.6.1`, `matplotlib==3.10.9`, `xgboost==2.1.4`, `catboost==1.2.10`, `shap==0.49.1`, `optuna==4.1.0`, `streamlit==1.42.2`, etc.) and verify runtime imports in `tests/test_project_setup.py`.
- **Rationale:** Prevents silent breakage across transitive dependencies (`numba`, `llvmlite`, `pyarrow`) and guarantees repeatable environment recreation.

## DEC-004: Centralized YAML Configuration and Namespace Logging
- **Date:** 2026-12-05
- **Phase:** Phase 00
- **Status:** Approved
- **Context:** Spec Sections 4 & 10 require centralized configuration, explicit validation, logging in reusable modules, and zero hardcoded absolute paths.
- **Decision:** Store project, data, split, CV, experiment, artifact, and logging settings in `configs/config.yaml`, loaded into frozen dataclasses via `cardekho.config.load_config()`, with relative paths resolved from repository root and optional `.env` overrides. Logging is centralized in `cardekho.logging_config`.
- **Rationale:** Provides type-safe, validated access to project settings across all future modules without path fragility.

## DEC-005: Regression-Only Framing & 70/15/15 Split Strategy
- **Date:** 2026-12-05
- **Phase:** Phase 00
- **Status:** Approved (per Master Development Specification Sections 7–8)
- **Context:** `selling_price` is a continuous target in INR.
- **Decision:** Enforce 70% train / 15% validation / 15% test splitting (`random_state=42`) with 5-fold shuffled KFold CV on training data only, and restrict modeling to the 7 specified regression algorithms evaluated on the original INR scale (MAE, RMSE, R², MdAPE).
- **Rationale:** Eliminates data leakage and ensures academically defensible regression evaluation.

## DEC-006: Upgrade `matplotlib` (`3.10.9`) and `shap` (`0.49.1`) to Eliminate Deprecation Warnings
- **Date:** 2026-12-05
- **Phase:** Phase 00 (Review Housekeeping)
- **Status:** Approved
- **Context:** Initial `pytest` execution surfaced 923 deprecation warnings: 14 `PyparsingDeprecationWarning`s from `matplotlib==3.9.4` with `pyparsing==3.3.3`, and 909 NumPy 2.0 `DeprecationWarning`s (`np.dtype(np.inexact)` / `np.floating`) from `shap==0.46.0` with `numpy==2.0.2`.
- **Decision:** Upgrade `matplotlib` to `3.10.9` and `shap` to `0.49.1` (instead of suppressing warnings) and update `requirements.txt`, `pyproject.toml`, and `README.md`.
- **Rationale:** Resolves root causes upstream while remaining fully compatible with Python `3.10.17`, `numpy==2.0.2`, `scipy==1.14.1`, `scikit-learn==1.6.1`, `catboost==1.2.10`, and `xgboost==2.1.4` (`uv pip check` reports 166 compatible packages; `pytest` runs with 0 warnings).

## DEC-007: Preserve Raw Kaggle Filename (`cardekho_dataset.csv`) & Immutability in `data/raw/`
- **Date:** 2026-12-05
- **Phase:** Phase 01
- **Status:** Approved
- **Context:** The Kaggle source `manishkr1754/cardekho-used-car-data` (Version 2) distributes `cardekho_dataset.csv` (`1,359,890` bytes, `15,411 × 14`).
- **Decision:** Store the file unchanged under `data/raw/cardekho_dataset.csv` (preserving the original filename), set `data.raw_filename: "cardekho_dataset.csv"` in `configs/config.yaml`, and enforce read-only SHA-256 checksum verification (`72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`) in `tests/test_phase01_acquisition.py`.
- **Rationale:** Preserves exact provenance and prevents accidental mutation of the raw source file across subsequent phases.

## DEC-008: Reconcile Active Python 3.10.17 `.venv` Environment After Pre-Phase-02 Changes
- **Date:** 2026-12-05
- **Phase:** Phase 02
- **Status:** Adopted (User-Initiated Environment Consolidation)
- **Context:** Between Phase 01 approval and Phase 02 execution, `.venv-cardekho` was removed locally, `requirements.txt` was unpinned in the working tree, and `.venv` was recreated on Python `3.10.17` with newer unpinned runtime packages (`pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `plotly==7.2.0`, `statsmodels==0.15.0`, `xgboost==3.2.0`, `catboost==1.2.10`, `shap==0.49.1`, `optuna==5.1.0`, `streamlit==1.65.0`, `joblib==1.6.0`).
- **Decision:** Preserve the active Python `3.10.17` `.venv` without overwriting its runtime packages, install `pytest`/`ruff`/`pre-commit`/`nbconvert`/`jupyter` plus editable `cardekho` (`--no-deps -e .`) into `.venv`, re-register the `cardekho-py310` Jupyter kernel to `.venv\Scripts\python.exe`, and keep the `requirements.txt` and `pyproject.toml` pin discrepancy explicitly documented for project-owner review (no silent overwrite of `pyproject.toml` pins).
- **Rationale:** Ensures all Phase 02 tests, notebooks, and linters run cleanly on the active `.venv` while maintaining full transparency about runtime package versions (`uv pip check` reports 10 pin mismatches against `pyproject.toml`, zero import/test failures).

## DEC-009: Track EDA Summary Tables (`reports/tables/*.csv`) in Git
- **Date:** 2026-12-05
- **Phase:** Phase 02
- **Status:** Approved
- **Context:** Root `.gitignore` originally ignored all `*.csv` files except `!reports/experiment_log.csv`, which inadvertently excluded Phase 02 EDA summary CSV tables in `reports/tables/` while `reports/figures/*.png` were tracked.
- **Decision:** Add `!reports/tables/*.csv` to `.gitignore` so non-sensitive, aggregated EDA and evaluation tables under `reports/tables/` are version-controlled, while `data/raw/*`, `data/interim/*`, `data/processed/*`, and arbitrary `*.csv` files remain strictly ignored.
- **Rationale:** Keeps analytical tables reproducible and paired with `reports/figures/` and `reports/eda_findings.md` without risking dataset leakage into Git.

## DEC-010: Pre-Phase-03 Environment Reconciliation Completed
- **Date:** 2026-12-05
- **Phase:** Pre-Phase-03 Reconciliation / Phase 03 Start
- **Status:** Approved & Completed (Confirmed by Project Owner)
- **Context:** Following Phase 02 (`cb6cb7f`), `requirements.txt` pins were restored to the Phase 00 baseline (`0ca55479a25cf643f0c8374eddf6ce11417b94ee`) in `54977db`, and `.venv-cardekho` was rebuilt on Python `3.10.17` from `requirements-dev.txt` with editable `cardekho` while preserving `.venv` untouched.
- **Decision:** Restore `.venv-cardekho` (Python `3.10.17`) as the active reproducible project environment (`uv pip check`: `166` compatible packages; `cardekho-py310` Jupyter kernel and `.git/hooks/pre-commit` rebound to `.venv-cardekho`), retain `DEC-008` in history for transparency, and proceed with Phase 03 as approved.
- **Rationale:** Re-establishes full Phase 00 dependency pin reproducibility before data cleaning and downstream modeling.

## DEC-011: Pre-Split Deterministic Deduplication & Non-Destructive Canonicalization (`DQ-01`, `DQ-02`, `DQ-07`)
- **Date:** 2026-12-05
- **Phase:** Phase 03
- **Status:** Approved / Implemented
- **Context:** `Unnamed: 0` (`DQ-01`) is an exported upstream row index (`0..19,543`) that masks `167` duplicate listings across `162` identical feature+target groups (`DQ-02`), while `car_name` (`DQ-07`) is `100%` identical to `brand + " " + model` (`15,411/15,411`) and `brand` contains `'ISUZU'` (`2` rows) alongside `'Isuzu'` (`8` rows).
- **Decision:** Drop `Unnamed: 0` immediately; verify `car_name == brand + " " + model` and drop `car_name`; apply non-destructive canonicalization (`ISUZU -> Isuzu`, preserving acronyms/hyphens such as `BMW`, `MG`, `Mercedes-AMG`, `Rolls-Royce`, and all `model` strings); then deduplicate deterministically using `keep="first"` across the 12 domain columns (`15,411 -> 15,244` rows), writing `reports/duplicate_audit.csv` and `reports/category_normalisation_mapping.csv`.
- **Rationale:** Prevents train/validation/test split leakage across identical listings while keeping every transformation 100% deterministic, idempotent, and auditable.

## DEC-012: Defer Imputation of Invalid `seats == 0` (`DQ-03`) to Training-Only Pipelines
- **Date:** 2026-12-05
- **Phase:** Phase 03
- **Status:** Approved / Implemented
- **Context:** Two post-dedup listings (`Honda City`, `Nissan Kicks`) report physically impossible `seats == 0`.
- **Decision:** Convert `seats == 0` deterministically to `np.nan` during Phase 03 cleaning without performing global or model-level imputation in the interim CSV.
- **Rationale:** Preserves split hygiene so Phase 04/06 `ColumnTransformer` pipelines fit imputers strictly on training partitions without leakage or hardcoded assumptions.

## DEC-013: Preserve Uncertain Odometer Anomalies, Zero-Age Cars, and `Electric` Camry Labels with `dq_flag_*` Audit Columns (`DQ-04`, `DQ-05`, `DQ-06`)
- **Date:** 2026-12-05
- **Phase:** Phase 03
- **Status:** Approved / Implemented
- **Context:** Post-dedup data includes `4` `vehicle_age == 0` listings (`1` with `30,000` km), `12` listings with `km_driven > 500,000` (max `3,800,000` km), `22` listings where `km_driven == selling_price`, and `4` `Toyota Camry` listings (`2,494` cc) labeled `fuel_type == 'Electric'`. Deleting or overwriting these values before Phase 04/06 risks hiding real-world noise or injecting speculative labels.
- **Decision:** Retain all original `vehicle_age`, `km_driven`, `fuel_type`, and `selling_price` (INR) values untouched, add five explicit boolean audit columns prefixed `dq_flag_*` (`dq_flag_age_zero_high_km`, `dq_flag_km_gt_500k`, `dq_flag_km_eq_selling_price`, `dq_flag_km_extreme_1m`, `dq_flag_electric_review`), and write `reports/odometer_anomaly_audit.csv`.
- **Rationale:** Enables transparent, reproducible row-filtering and error-slicing sensitivity comparisons in Phase 06 while keeping raw domain measurements and the INR target uncorrupted. Downstream Phase 04–07 pipelines strictly exclude all five `dq_flag_*` columns from predictor matrices and feature selection (`dq_flag_km_eq_selling_price` is target-derived and barred unconditionally).

## DEC-014: Track Phase 03 Root Report Audit CSVs (`!reports/*.csv`) in `.gitignore`
- **Date:** 2026-12-05
- **Phase:** Phase 03
- **Status:** Approved / Implemented
- **Context:** Phase 03 generates three small audit CSVs directly under `reports/` (`duplicate_audit.csv`, `odometer_anomaly_audit.csv`, `category_normalisation_mapping.csv`), whereas `.gitignore` previously allowed only `!reports/experiment_log.csv` and `!reports/tables/*.csv`.
- **Decision:** Add `!reports/*.csv` to `.gitignore` so report-level audit CSVs are version-controlled while `data/raw/*`, `data/interim/*`, and `data/processed/*` remain strictly ignored.
- **Rationale:** Keeps cleaning provenance and audit trails reproducible alongside `reports/cleaning_report.md` without exposing dataset files in Git.

## DEC-015: Reusable Diagnostic Leakage Guards & Configurable Deduplication Sensitivity (`deduplicate=False`)
- **Date:** 2026-12-05
- **Phase:** Phase 03 (Final Review Verification)
- **Status:** Approved / Implemented
- **Context:** Final Phase 03 leakage and reproducibility review verified that `dq_flag_km_eq_selling_price` is target-derived and that candidate duplicates across 12 domain columns (`167` excess rows across `162` groups) represent identical domain+target tuples rather than proven duplicate physical vehicles.
- **Decision:**
  1. Formalize `CLEANED_COLUMN_ROLES`, `DIAGNOSTIC_ONLY_COLUMNS`, `TARGET_DERIVED_DIAGNOSTIC_FLAGS`, `assert_no_diagnostic_or_target_leakage()`, `get_model_predictor_columns()`, and `extract_model_predictors()` in `src/cardekho/cleaning_rules.py` so no `dq_flag_*` column can enter predictor matrices or feature selection.
  2. Add `deduplicate: bool = True` to `clean_cardekho_dataframe()`, `clean_cardekho_with_audit()`, `deduplicate_candidate_records()`, and `run_cleaning_pipeline()` (plus `--retain-duplicates` CLI flag writing `data/interim/cardekho_cleaned_with_duplicates.csv` without overwriting `cardekho_cleaned.csv`).
- **Rationale:** Enforces programmatic zero-leakage boundaries for Phases 04–07 while enabling reproducible deduplication sensitivity analysis without altering the primary deduplicated dataset.

## DEC-016: Deterministic `record_id`, Two-Stage `pd.qcut` Stratification (`q=10`), and Zero-Fallback Rule
- **Date:** 2026-12-05
- **Phase:** Phase 04
- **Status:** Approved / Implemented
- **Context:** `data/interim/cardekho_cleaned.csv` (`15,244 × 17`) intentionally dropped `Unnamed: 0` (`DQ-01`) and carries no upstream listing primary key. Reproducible 70/15/15 splitting requires stable non-predictor record identification across CSV reloads and regression-aware stratification across heavily right-skewed INR prices (`skewness = 10.1089`).
- **Decision:**
  1. Generate a deterministic content-derived `record_id` (`cdk_<sha256_prefix_16>`) from the canonical 12-domain-column payload plus within-group occurrence counter (`occ`), store `record_id` alongside `source_row_index`, `partition`, `price_bin`, `price_bin_label`, and `selling_price` in `data/processed/split_manifest.csv` and the three split CSVs (`train.csv`, `validation.csv`, `test.csv`), and exclude `record_id` via `RECORD_ID_COLUMN` in `src/cardekho/cleaning_rules.py` leakage guards.
  2. Perform two-stage stratified splitting (`random_state=42` for Stage A `70/30` and Stage B `50/50`) using `pd.qcut(selling_price, q=10, duplicates="drop")`. If any stratum fails two-stage minimum population counts (`min_total >= 4` and `min_holdout >= 2`), deterministically reduce `q` down to `2`; if even `q=2` fails, raise `ValueError` rather than silently switching to unstratified splitting.
  3. Configure `KFold(n_splits=5, shuffle=True, random_state=42)` strictly on `train_df` (`10,670` rows) while deferring all imputation (`seats`), scaling, encoding, outlier handling, and modeling to later pipelines.
- **Rationale:** Guarantees bit-for-bit reproducible splits across reloads, eliminates `Unnamed: 0` and random-UUID fragility, preserves `selling_price` in untransformed INR, and enforces strict split-boundary leakage safety.

## DEC-017: Phase 05 Candidate Domain Features, Fold-Isolated Preprocessing, Selection, and Experimental PCA
- **Date:** 2026-12-05
- **Phase:** Phase 05
- **Status:** Approved / Implemented
- **Context:** The `train.csv` partition (`10,670` rows) exhibits extreme right-skew in numeric predictors (`km_driven` skewness `31.3027`), high categorical cardinality (`model`: `117` unique, `52` with `<20` rows; `brand`: `29` unique, `11` with `<20` rows, while `2` brands and `3` models appear only in holdout splits), and collinear engine/power features (`6` base numeric features).
- **Decision:**
  1. Implement `DomainFeatureEngineer` generating six deterministic, target-free candidate features (`km_per_year` with `vehicle_age == 0 -> NaN`, `log1p_km_driven`, `log1p_engine`, `log1p_max_power`, `age_x_km`, and `power_to_engine_ratio`) while retaining originals and rejecting negative inputs or forbidden leakage columns.
  2. Build ten cloneable `ColumnTransformer` + `Pipeline` configurations (`config_a`–`config_j`) comparing unscaled vs `StandardScaler` vs `RobustScaler`, numeric missingness indicators, explicit all-missing column handling (`keep_empty_features=True`), categorical `most_frequent` vs `constant` (`"Unknown"`), standard OHE vs fold-scoped rare-category grouping (`min_frequency=20`, `handle_unknown="infrequent_if_exist"` reducing mean fold dims `159.4 -> 94.4`), and fold-fitted `QuantileOutlierClipper` (`1%–99%`) without deleting rows or touching `selling_price`. Target encoding is intentionally postponed.
  3. Restrict feature selection (`VarianceThreshold`, `SelectKBest(f_regression)`, `SelectKBest(mutual_info_regression, random_state=42)`) strictly inside 5 training CV folds (`KFold(n_splits=5, shuffle=True, random_state=42)`), avoiding global pre-CV ranking and documenting why low Bernoulli OHE variance does not invalidate rare luxury brand/model indicators.
  4. Restrict exploratory PCA (`no_pca` vs `0.90`, `0.95`, `0.99`) strictly to numerical predictors inside training CV folds and keep PCA **experimental only** (retaining `no_pca` raw/engineered features as the interpretable baseline; deferred to Phase 06 validation comparisons before choosing any winner).
- **Rationale:** Guarantees zero leakage across `train` CV folds and untouched `validation`/`test` partitions while providing modular, cloneable preprocessing/feature-engineering options ready for Phase 06 multi-model evaluation.

## DEC-018: Phase 06 Multi-Family Regression Benchmark, `log1p` Target Modeling, Negative Prediction Policy & Provisional Validation Selection
- **Date:** 2026-12-05
- **Phase:** Phase 06
- **Status:** Implemented (Pending Phase 06 Review before Phase 07 Tuning)
- **Context:** Phase 05 produced cloneable preprocessing/feature-engineering pipelines (`config_a`–`config_j`, PCA) without fitting any predictive estimator. Phase 06 requires benchmarking 7 model families (`DummyRegressor`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `SVR`, `XGBRegressor`, `CatBoostRegressor`) under both `raw` INR and `log1p(selling_price)` formulations strictly on `train.csv` (5-fold CV) and `validation.csv`, while keeping `data/processed/test.csv` untouched.
- **Decisions:**
  1. **Target Formulation & Transparent Negative Prediction Policy:** Wrap `log1p` target experiments via `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` and compute all metrics (`MAE`, `RMSE`, `R²`, `MdAPE`) on the original INR scale. Raise `ValueError` on `NaN`/`inf` predictions and record `negative_pred_count` and `min_pred_inr` transparently **without silent clamping** (`P06-04-LINEAR-STD-RAW` produced `377` negative CV predictions, down to `-2,541,895.27 INR`, eliminated completely by `log1p`).
  2. **Rational Benchmark Matrix (`33` Experiments):** Combine scale-sensitive learners (`LinearRegression`, `SVR(rbf)`) with scaled/clipped/PCA pipelines and tree ensembles (`DecisionTreeRegressor`, `RandomForestRegressor`, `XGBRegressor`, `CatBoostRegressor`) with unscaled OHE, rare-category OHE (`min_frequency=20`), `engineered_no_log1p` vs `engineered_all` (`log1p_*` ablation), and native CatBoost categorical handling (passing `cat_features` as an immutable `tuple` to preserve `sklearn.base.clone()` invariants in `catboost==1.2.10`).
  3. **Provisional Validation Champion & Multi-Family Phase 07 Tuning Plan:** Select `P06-25-XGB-BASE-LOG1P` (`val_mae = 100,071.25 INR`, `+1.08%` CV-to-val gap, `val_mdape = 9.77%`, `0` negative predictions) as the provisional Phase 06 candidate stored exclusively at `models/provisional_phase06_candidate.joblib` and `models/provisional_phase06_candidate_metadata.json`, while carrying `XGBRegressor` (`RARE` vs `BASE`), `RandomForestRegressor` (`val_rmse = 586,548 INR`, `val_r2 = 0.7318`), and `CatBoostRegressor` into Phase 07 Optuna hyperparameter optimization.
- **Rationale:** Preserves untouched `test.csv` and `models/final_model.joblib` for Phase 07 while establishing rigorous fold-isolated INR benchmarks and diagnosing luxury-tail RMSE sensitivity (`validation.csv` contains an extreme `3.95 Cr` outlier).

## DEC-019: Phase 07 Optuna Bounds, Controlled Config Promotion, Pre-Test Lock & Single-Pass Evaluation
- **Date:** 2026-12-05
- **Phase:** Phase 07
- **Status:** Approved / Published (`be7bc6e3b6b6e6c241b28625faee45aa16712cf6`)
- **Context:** Phase 06 left `P06-25-XGB-BASE-LOG1P` (`val_mae = 100,071.25 INR`) as the provisional benchmark while preserving `data/processed/test.csv` untouched. Phase 07 required multi-family Optuna tuning strictly inside `data/processed/train.csv` 5-fold CV, controlled preprocessing/target sensitivity checks, validation comparison against Phase 06, immutable pre-test model locking, concatenated `train + validation` refitting, and strictly one-time `test.csv` evaluation.
- **Decisions:**
  1. **Empirical CPU-Bounded Search Spaces & Batch Resumability:** Tighten `CatBoostRegressor` bounds (`iterations: 300–700`, `depth: 4–7`, `n_trials = 30`) and `RandomForestRegressor` `n_estimators` (`300–800`, `n_trials = 40`) while keeping `XGBRegressor` (`n_estimators: 300–1500`, `max_depth: 3–10`, `n_trials = 60`) unadjusted, based on measured 5-fold CPU timings (`CatBoost` `iterations=887, depth=6` required `290.4s`/trial; `RF >1,000` trees required `80.6–97.4s`/trial). Support SQLite-backed batch resumption (`max_trials_per_call`) with deterministic `ConvergenceStopper`.
  2. **Controlled `train.csv` CV Config Promotion (`>= 250 INR`, Zero Negatives):** Evaluate `14` controlled preprocessing/target combinations on `train.csv` CV (`SHA-256`-keyed JSON cache) and automatically promote configs beating each family's Optuna best by at least `250.0 INR` CV MAE with `0` negative predictions (`P07-CFG-CAT-OHE-LOG1P` `93,988.02 INR` and `P07-CFG-XGB-BASE-RAW` `94,653.84 INR`) into validation comparison alongside Optuna champions and `P06-25-XGB-BASE-LOG1P`.
  3. **Validation Selection, Immutable Pre-Test Lock & Refit:** Lock `P07-TUNED-XGB-T012` (`XGBRegressor`, `config_a_baseline`, `log1p`, `n_estimators=1461`, `max_depth=7`, `lr=0.0237`) as final model (`val_mae = 97,431.17 INR`, `+2,640.08 INR` over `P06-25-XGB-BASE-LOG1P`, `3/4` secondary metrics improved, `0` negatives) in `models/model_selection_lock.json` (`lock_immutable = true`, `test_set_accessed = false`) before loading `test.csv`, then refit on all `12,957` `train + validation` rows (`167` fitted features, `models/final_model.joblib`) and evaluate `test.csv` **strictly once** (`90,195.75 INR` MAE, `177,981.96 INR` RMSE, `0.9493` R², `9.54%` MdAPE, `0` negative predictions).
- **Rationale:** Balances complete Optuna exploration on CPU without trial timeouts or cherry-picking, avoids overfitting selection to `train.csv` CV alone (`P07-CFG-CAT-OHE-LOG1P` led on train CV but trailed `P07-TUNED-XGB-T012` on `validation.csv`), and guarantees a single uncontaminated final test estimate.

## DEC-020: Phase 08 Explainability Scope, Heuristic Interactions, Unsupervised Clustering Without Target & Out-of-Sample Pricing Signals
- **Date:** 2026-12-05
- **Phase:** Phase 08
- **Status:** Implemented (Awaiting Local Commit Approval / Push; Phase 09 Not Started)
- **Context:** Phase 07 locked and evaluated `P07-TUNED-XGB-T012` (`models/final_model.joblib`, `12,957` `train+validation` rows, `167` fitted features) on untouched `test.csv`. Phase 08 must explain model behavior, run controlled ablations, segment the market via unsupervised clustering, and produce age, brand, and market pricing BI without ever accessing `data/processed/test.csv` or modifying any Phase 07 artifact.
- **Decisions:**
  1. **Zero `test.csv` Access & Immutable Artifact Audit:** Enforce explicit `assert_non_test_path()` guards across all four Phase 08 modules (`explainability.py`, `feature_ablation.py`, `clustering.py`, `business_intelligence.py`), verify SHA-256 checksums of `train.csv`, `validation.csv`, `test.csv`, `models/final_model.joblib`, `models/final_model_metadata.json`, `models/model_selection_lock.json`, and `models/provisional_phase06_candidate.joblib`, and persist `reports/phase08_data_access_audit.json`.
  2. **`log1p`-Space Interventional SHAP + Train-Only Diagnostic Permutation:** Compute `shap.TreeExplainer(feature_perturbation="interventional")` on stratified non-test samples (`500` background / `1,000` explain rows) in `log1p(selling_price)` space (avoiding invalid naive INR conversion of log attributions and using `shap.approximate_interactions` + conditional regime splits in place of quadratic exact `167 × 167` interactions across `1,461` trees), paired with `10`-repeat permutation importance evaluated via a separate train-only (`10,670` rows) clone scored on `validation.csv` (`2,287` rows).
  3. **Unsupervised Clustering Strictly Excluding `selling_price`:** Exclude `selling_price`, `record_id`, `Unnamed: 0`, `car_name`, and `dq_flag_*` prior to preprocessing; compare `numeric_plus_compact_cat_no_model`, `numeric_plus_weighted_brand_model`, and `numeric_only` representations (`QuantileOutlierClipper(0.5%-99.5%) + RobustScaler` + √dim-scaled OHE) across `k=2..7`, selecting `k >= 3` and `min_cluster_share >= 3%` via multi-metric composite ranking (`MiniBatchKMeans`, `k=3`, Silhouette `0.4703`, ARI `0.5824`) with `selling_price` joined only post-hoc.
  4. **Cross-Sectional Age Framing, Valid `(brand, model)` Counterfactual Guard & Compact OOF Signals:** Frame age patterns strictly as cross-sectional age-price variation rather than causal longitudinal depreciation; enforce `validate_brand_model_combinations()` plus `n >= 30` and `>= 40%` matched-spec overlap before computing counterfactual brand medians (`11` qualifying mainstream brands, `6` luxury/niche brands kept observational); and generate strictly out-of-sample pricing deviations (`10,670` 5-fold train OOF + `2,287` validation diagnostic, `±15%` band, compacted in `reports/market_pricing_signals.csv` to `884.6 KB` under the `1,024 KB` pre-commit limit).
- **Rationale:** Prevents post-test leakage, prevents physically invalid `(brand, model)` counterfactuals and luxury-brand extrapolation, keeps every exported Phase 08 report reproducible under CI/pre-commit bounds, and supplies transparent risk bounds for Phase 09 Streamlit delivery.

## DEC-021: Phase 09 Presentation-Style Streamlit Architecture, Non-Test Reference Schema & Deployment Artifact Strategy
- **Date:** 2026-12-05
- **Phase:** Phase 09
- **Status:** Implemented (Local Commit Ready; Pending Project-Owner Review)
- **Context:** Phases 00–08 delivered locked model `P07-TUNED-XGB-T012` (`models/final_model.joblib`, `4.99 MB`, gitignored binary) alongside verified reports and figures (`reports/`), while keeping `data/processed/{train,validation,test}.csv` gitignored and `test.csv` strictly off-limits. Phase 09 requires an editorial, presentation-style Streamlit web application suitable for academic defense and technical demos, without retraining models, touching `test.csv`, or duplicating domain logic in UI files.
- **Decisions:**
  1. **Coherent Session-State Presentation Architecture (`app/Home.py` + Modular Chapters/Components):** Implement a single coordinated Streamlit entrypoint (`app/Home.py`) dispatching an editorial Landing view (`app/chapters/landing.py`) and 11 narrative chapters (`app/chapters/ch01_*.py`–`ch11_*.py`) via `app/components/navigation.py`. Using `st.session_state` with optional `?chapter=0..11` URL sync enables true **Presentation mode** (`← Previous` / `Next →`, progress indicator, distraction-free focus toggle) and **Explore mode** (direct chapter rail) while preserving Chapter 10 user inputs across navigation without Streamlit multipage boilerplate resets.
  2. **Precomputed Non-Test UI Schema (`configs/app_reference_schema.json`):** Extract dropdown options (`31` brands, `120` brand-mapped models, categorical levels, numeric `p01`–`p99` / `min`–`max` bounds, per-model median profiles, and `3` aggregate presets) **strictly once from `train.csv + validation.csv` (`12,957` rows)** via `build_reference_schema_from_non_test_splits()` with explicit `assert_non_test_path()` and SHA-256 verification. Tracking this compact JSON schema in `configs/` decouples cloud deployment from gitignored raw/processed CSVs and prevents reading 13k rows on every startup.
  3. **Strict Artifact Integrity & Decoupled Validation (`src/cardekho/app_data.py`, `app_validation.py`):** Isolate all SHA-256 verification (`9fe7c8b07865...` for `final_model.joblib`, `4d10be0bda85...` for metadata, `7f7c580801d1...` for selection lock), report CSV schema guards, Indian INR formatting, dependent `(brand, model)` state reconciliation, and `model.predict()` execution in `src/cardekho/`, failing gracefully if `models/final_model.joblib` is missing/corrupted in deployment while keeping Chapters 01–09 and 11 interactive.
- **Rationale:** Satisfies editorial storytelling UX requirements, guarantees strict zero `test.csv` access and zero runtime training/SHAP recomputation, allows thorough headless `AppTest` + unit testing, and provides a clear cloud binary delivery strategy (`CARDEKHO_MODEL_PATH` / release mount) without Git bloat or secrets.

## DEC-022: Centralized ECB INR-to-EUR Presentation-Boundary Conversion
- **Date:** 2026-12-05
- **Phase:** Phase 09 (Display Currency Conversion)
- **Status:** Implemented Locally (Pending Review)
- **Context:** While the historical CarDekho dataset (`selling_price` in INR), trained Phase 07 model (`models/final_model.joblib`), and audited Phase 00–08 CSV/PNG/Markdown artifacts operate strictly in Indian Rupees (INR), user-facing presentation in the Streamlit storytelling application (`app/`) needed complete Euro (`EUR` / `€`) currency display for target audience accessibility without modifying trained artifacts, retraining models, or mutating upstream datasets/reports.
- **Decisions:**
  1. **Single Centralized FX Configuration (`src/cardekho/currency.py`):** Store `CurrencyDisplayConfig` (`CURRENCY_CONFIG`) with `inr_per_eur = 100.427`, `source = "European Central Bank (ECB) reference rate"`, `effective_date = "4 December 2026"`, and `iso_date = "2026-12-04"` alongside finite-numeric validation, `convert_inr_to_eur` (`eur_price = inr_price / 100.427`), `convert_eur_to_inr`, Series/DataFrame conversion helpers, and EUR formatters (`format_eur`, `format_eur_compact`, `format_inr_as_eur`, `format_inr_as_eur_compact`). An AST/source guard prevents hardcoding `100.427` outside `src/cardekho/currency.py`.
  2. **Strict Internal-INR / Boundary-EUR Separation:** Keep `models/final_model.joblib`, internal `.predict()` outputs (`PredictionResult.predicted_price_inr`), and `compute_asking_price_signal()` strictly in native INR. Convert live user asking prices (`Seller Asking Price (EUR)`) to INR strictly for model-scale comparison and convert monetary results, error metrics (`MAE`, `RMSE`, confidence intervals, quartiles), tables, and downloadable JSON/CSV payloads (`cardekho_valuation_eur.json`, `*_eur.csv`) strictly **once** at the presentation/export boundary.
  3. **Interactive EUR Plotly Replacements for INR-Labeled Static PNGs:** Replace static Phase 02–08 figures that carried baked-in `INR` / `₹` axes (`eda_selling_price_distribution.png`, `phase06_*`, `phase07_test_*`, `shap_local_waterfall_examples.png`, `cluster_price_profiles.png`, `brand_adjusted_price_comparison.png`, etc.) with interactive Plotly EUR charts sourced from approved report CSVs—leaving underlying Phase 00–08 files untouched on disk while retaining currency-free static PNGs (`shap_summary_bar.png`, `cluster_visualization.png`, `price_deviation_distribution.png`, etc.).
  4. **Explicit Attribution & Methodological Caveats:** Disclose `1 EUR = 100.427 INR (European Central Bank (ECB) reference rate, dated 4 December 2026)` across pages and footers alongside the caveat that EUR figures are converted estimates of historical Indian used-car listings (`selling_price` in INR), not native European market prices, and highlight invariance of `R²`, `MdAPE`, counts, ratios, and `pct_deviation` percentages.
- **Rationale:** Guarantees mathematical consistency (zero double-conversion, exact ratio invariance), preserves Phase 00–08 immutability and cryptographic artifact checksums, and maintains full auditability and clarity for reviewers and users.
