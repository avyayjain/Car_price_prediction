# Development Log — CarDekho Used-Car Price Intelligence

---

## 2026-12-05 — Phase 00: Project Setup and Environment

- **Phase:** Phase 00 (Project Setup and Environment)
- **Work Completed:**
  - Inspected existing workspace (`C:\Users\avyay\Documents\code folder\Car_price_prediction`) containing `.idea/`, `.venv/` (Python `3.9.6`, `pip==26.0.1`, `setuptools==82.0.1`), and PyCharm default `main.py` (no `.git` repository present).
  - Preserved existing `.venv` (Python `3.9.6`) untouched and created dedicated `.venv-cardekho` with Python `3.10.17` via `uv`.
  - Created full project directory layout (`data/raw`, `data/interim`, `data/processed`, `notebooks`, `src/cardekho`, `app`, `models`, `reports/figures`, `reports/tables`, `tests`, `configs`, `docs`) with `.gitkeep` placeholders.
  - Saved authoritative specification to `docs/MASTER_DEVELOPMENT_SPEC.md`.
  - Created dependency, packaging, configuration, quality, and documentation files (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `configs/config.yaml`, `.gitignore`, `.env.example`, `.pre-commit-config.yaml`, `Makefile`, `LICENSE`, `README.md`, `docs/PROJECT_PLAN.md`, `docs/METHODOLOGY.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`, `docs/DECISIONS.md`, `docs/DATA_DICTIONARY.md`, `docs/USER_GUIDE.md`).
  - Implemented `src/cardekho` package (`__init__.py`, `config.py`, `logging_config.py`, `data_loader.py`, `validation.py`, `utils.py`) with type hints, docstrings, explicit validation/error handling, logging, and relative path resolution.
  - Created initial Phase 00 setup tests in `tests/test_project_setup.py`.
  - Resolved and installed 165 runtime/dev packages plus editable `cardekho==0.1.0` into `.venv-cardekho`.
- **Files Created:**
  - `.gitkeep` files in `data/raw/`, `data/interim/`, `data/processed/`, `notebooks/`, `app/`, `models/`, `reports/figures/`, `reports/tables/`
  - `src/cardekho/__init__.py`, `config.py`, `data_loader.py`, `validation.py`, `logging_config.py`, `utils.py`
  - `tests/__init__.py`, `tests/test_project_setup.py`
  - `configs/config.yaml`, `.env.example`, `.gitignore`, `.pre-commit-config.yaml`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `Makefile`, `LICENSE`, `README.md`
  - `docs/MASTER_DEVELOPMENT_SPEC.md`, `PROJECT_PLAN.md`, `METHODOLOGY.md`, `PROJECT_STATUS.md`, `DEVELOPMENT_LOG.md`, `DECISIONS.md`, `DATA_DICTIONARY.md`, `USER_GUIDE.md`
- **Files Modified:**
  - `src/cardekho/config.py`, `src/cardekho/validation.py` (fixed Ruff `E501` and `UP038` findings)
  - `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md` (updated with verified execution results)
- **Commands Executed:**
  - `uv venv .venv-cardekho --python 3.10.17` -> exit code 0
  - `uv pip install --python .\.venv-cardekho\Scripts\python.exe -r requirements-dev.txt` -> exit code 0 (165 packages installed)
  - `uv pip install --python .\.venv-cardekho\Scripts\python.exe --no-deps -e .` -> exit code 0 (`cardekho==0.1.0`)
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> initial run: 25 passed (90% coverage)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> initial run found 5 lint issues (4x `E501`, 1x `UP038`) and `ruff format --check` flagged 2 files
  - Fixed lint/formatting issues in `src/cardekho/config.py` and `src/cardekho/validation.py`
  - Re-ran `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> `All checks passed!` (exit code 0)
  - Re-ran `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests` -> `8 files already formatted` (exit code 0)
  - Re-ran `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **25 passed, 923 warnings in 6.01s**, 90% coverage (exit code 0)
  - `.\.venv-cardekho\Scripts\python.exe -m pre_commit validate-config .pre-commit-config.yaml` -> exit code 0
  - `.\.venv-cardekho\Scripts\python.exe -c "import cardekho; ..."` -> verified `cardekho=0.1.0`, `seed=42`
  - `.\.venv\Scripts\python.exe --version` & `pip list` -> confirmed existing `.venv` remains untouched at Python `3.9.6` (`pip==26.0.1`, `setuptools==82.0.1`)
- **Actual Test Results:**
  - 25/25 unit & setup tests passed (`90%` statement coverage on `src/cardekho`).
  - Ruff lint and format checks passed with 0 errors.
  - Pre-commit config schema validation passed.
- **Issues and Resolutions:**
  - *Issue 1:* Initial `ruff check` flagged 4 long lines (`E501`) and 1 Python 3.10 union-isinstance rule (`UP038`) in `config.py` and `validation.py`. *Resolution:* Refactored lines and `isinstance(value, int | float)`; re-verified with `ruff check` and `ruff format --check` (0 errors).
  - *Observation 1:* `make` is not installed in the Windows PATH, so Windows users should execute the explicit PowerShell commands documented in `README.md`.
  - *Observation 2:* No `.git` repository exists yet, so `pre-commit run --all-files` was not executed; `.pre-commit-config.yaml` was verified using `pre_commit validate-config`.
- **Next Steps:** Stop after Phase 00, submit the Phase 00 completion report, and await project-owner approval before starting Phase 01.


---

## 2026-12-05 — Phase 00 Review Housekeeping (Git, Warnings, Out-of-Root Verification)

- **Phase:** Phase 00 (Final Housekeeping)
- **Work Completed:**
  - **Task 1 (Git Initialization & Pre-commit):**
    - Initialized Git repository (`git init`) on branch `master`.
    - Verified `.gitignore` with `git status --ignored` and `git check-ignore -v`: `.venv/`, `.venv-cardekho/`, `.env`, `.idea/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.coverage`, `src/cardekho.egg-info/`, datasets (`*.csv`, `*.parquet`, `data/raw/*`, `data/processed/*`), model binaries (`*.joblib`, `models/*`), `logs/`, and `*.tmp` are ignored, while all 8 `.gitkeep` files are tracked.
    - Installed pre-commit Git hook (`.git/hooks/pre-commit`) and ran `pre_commit run --all-files`: all 9 hooks passed.
  - **Task 2 (Dependency Warning Investigation):**
    - Investigated the 923 `DeprecationWarning`s using `python -W default`:
      - 14 `PyparsingDeprecationWarning`s originated in `matplotlib==3.9.4` calling deprecated `pyparsing==3.3.3` camelCase APIs (`oneOf`, `parseString`, `resetCache`, `enablePackrat`).
      - 909 `DeprecationWarning`s originated in `shap==0.46.0` (`shap/plots/colors/_colorconv.py:819`) passing `np.inexact`/`np.floating` to `np.dtype()` under `numpy==2.0.2`.
    - Upgraded `matplotlib` to `3.10.9` and `shap` to `0.49.1` (no warnings suppressed) and updated `requirements.txt`, `pyproject.toml`, `README.md`, and `docs/DECISIONS.md` (`DEC-006`).
    - Verified `uv pip check`: 166 installed packages compatible; `pytest` warnings dropped from 923 to 0.
  - **Task 3 (Configuration & Outside-Root Verification):**
    - Added `test_load_config_from_outside_repo_cwd` in `tests/test_project_setup.py`.
    - Verified imports, logging, repository-root-relative path resolution, and full `pytest` suite execution from `C:\Users\avyay\AppData\Local\Temp` (outside the repository root).
- **Files Modified:**
  - `requirements.txt`, `pyproject.toml`, `README.md`, `tests/test_project_setup.py`, `docs/DECISIONS.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Actual Test Results:**
  - Inside repo root: `pytest --cov=cardekho --cov-report=term-missing` -> **26 passed, 0 warnings** in 5.22s (`90%` coverage).
  - Outside repo root (`C:\Users\avyay\AppData\Local\Temp`): `pytest` -> **26 passed, 0 warnings** in 3.01s.
  - `ruff check src tests` -> **All checks passed!** (0 errors).
  - `ruff format --check src tests` -> **8 files already formatted** (0 errors).
  - `pre_commit run --all-files` -> **9/9 hooks Passed**.
- **Next Steps:** Re-run final checks after tracking updates, commit as `chore: complete phase 00 project setup`, and submit final Phase 00 report for review.


---

## 2026-12-05 — Phase 01: Business Understanding and Dataset Acquisition

- **Phase:** Phase 01 (Business Understanding and Dataset Acquisition)
- **Work Completed:**
  - Authored business understanding framework in `notebooks/01_Business_Understanding.ipynb` and `docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md` (business problem, 3 objectives, stakeholders, 6 research questions, 6 testable hypotheses, scope, assumptions, limitations, evaluation objectives).
  - Verified source availability at `https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data` (Version 2) and downloaded `cardekho_dataset.csv` unchanged via `kagglehub` in an isolated `uv` run into `data/raw/cardekho_dataset.csv` (`1,359,890` bytes; SHA-256 `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`).
  - Updated `configs/config.yaml` (`data.raw_filename: "cardekho_dataset.csv"`).
  - Registered Jupyter kernel `cardekho-py310` pointing to `.venv-cardekho` (Python `3.10.17`).
  - Created and executed `notebooks/02_Dataset_Acquisition_and_Initial_Inspection.ipynb` inspecting `(15411, 14)` shape, dtypes, `0` missing values, `0` exact / `167` feature-level duplicates, `selling_price` stats (`mean=774,971.12`, `median=556,000`, `min=40,000`, `max=39,500,000`, `skewness=10.0470`), numeric/categorical summaries, `Unnamed: 0` index column (`0..19543`), and quality concerns (`seats == 0` in 2 rows, `vehicle_age == 0` in 5 rows, `km_driven > 500,000` in 12 rows, `Electric` in 4 rows).
  - Created/updated `docs/DATA_DICTIONARY.md`, `reports/dataset_source.md`, `reports/dataset_suitability_report.md`, `docs/PROJECT_PLAN.md`, `docs/DECISIONS.md`, `README.md`, and `tests/test_phase01_acquisition.py`.
- **Files Created:**
  - `data/raw/cardekho_dataset.csv` (gitignored raw artifact)
  - `notebooks/01_Business_Understanding.ipynb`, `notebooks/02_Dataset_Acquisition_and_Initial_Inspection.ipynb`
  - `docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md`
  - `reports/dataset_source.md`, `reports/dataset_suitability_report.md`
  - `tests/test_phase01_acquisition.py`
- **Files Modified:**
  - `configs/config.yaml`, `docs/DATA_DICTIONARY.md`, `docs/PROJECT_PLAN.md`, `docs/DECISIONS.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`, `README.md`
- **Commands Executed:**
  - `uv run --with kagglehub --python 3.10.17 --no-project python -c "import kagglehub; ..."` -> downloaded version 2 archive (`235,058` bytes)
  - `Copy-Item ... data\raw\cardekho_dataset.csv` + `Get-FileHash -Algorithm SHA256` -> verified `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
  - `.\.venv-cardekho\Scripts\python.exe -m ipykernel install --user --name cardekho-py310 --display-name "Python 3.10.17 (cardekho)"` -> exit code 0
  - `.\.venv-cardekho\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\01_Business_Understanding.ipynb` -> exit code 0
  - `.\.venv-cardekho\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\02_Dataset_Acquisition_and_Initial_Inspection.ipynb` -> exit code 0
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> `All checks passed!` (exit code 0)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests` -> `9 files already formatted` (exit code 0)
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **29 passed, 0 warnings** in `5.03s` (`90%` coverage)
- **Issues and Resolutions:**
  - *Issue:* `python -m jupyter nbconvert` initially invoked global Python 3.9 `jupyter-nbconvert.EXE` on `PATH`, failing with `ModuleNotFoundError: No module named 'cardekho'`. *Resolution:* Registered `.venv-cardekho` as kernel `cardekho-py310`, set notebook `kernelspec` metadata to `cardekho-py310`, and invoked `.\.venv-cardekho\Scripts\python.exe -m nbconvert`. Both notebooks then executed cleanly.
- **Next Steps:** Commit Phase 01 deliverables cleanly, provide Phase 01 completion report, and await approval before Phase 02.


---

## 2026-12-05 — Phase 02: Data Understanding and Exploratory Data Analysis

- **Phase:** Phase 02 (Data Understanding and Exploratory Data Analysis)
- **Work Completed:**
  - Verified raw dataset integrity (`data/raw/cardekho_dataset.csv`, `1,359,890` bytes, `15,411 × 14`, SHA-256 `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`) unchanged before and after all EDA runs.
  - Reconciled active Python environment after pre-Phase-02 workspace change (`.venv-cardekho` removed locally, `requirements.txt` unpinned in working tree, and `.venv` recreated on Python `3.10.17` with unpinned runtime packages); preserved `.venv`, installed dev/notebook tools + editable `cardekho` (`--no-deps -e .`), re-registered `cardekho-py310` kernel to `.venv`, restored Phase 01 notebooks from `HEAD` after IDE output stripping, and logged `DEC-008`.
  - Implemented read-only exploratory helpers in `src/cardekho/eda.py` (`classify_feature_types`, `compute_numeric_summary`, `compute_categorical_summary`, `compute_bivariate_correlations`, `compute_grouped_target_summary`, `compute_correlation_matrix`, `inspect_duplicate_candidates`) and 7 unit tests in `tests/test_eda.py`.
  - Created and executed `notebooks/03_Exploratory_Data_Analysis.ipynb` covering Sections A–H: reproducibility/validation, structure/cardinality, univariate numerical (+ `log1p(selling_price)` view), univariate categorical, bivariate numerical & categorical (`brand`, `model`, `fuel_type`, `transmission_type`, `seller_type`, `seats`), multivariate correlations & interactions, all 7 data-quality checks (`DQ-01`–`DQ-07`), and evidence-based Phase 03–06 recommendations.
  - Exported `22` CSV summary tables in `reports/tables/` (added `!reports/tables/*.csv` in `.gitignore`, logged `DEC-009`), `12` PNG figures + `1` interactive Plotly HTML chart in `reports/figures/`, and authored `reports/eda_findings.md` and `reports/data_quality_issue_register.md`.
  - Updated `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Files Created:**
  - `src/cardekho/eda.py`, `tests/test_eda.py`
  - `notebooks/03_Exploratory_Data_Analysis.ipynb`
  - `reports/eda_findings.md`, `reports/data_quality_issue_register.md`
  - `reports/tables/eda_*.csv` (`22` summary tables)
  - `reports/figures/eda_*.png` (`12` figures) and `reports/figures/eda_interactive_price_power_age.html`
- **Files Modified:**
  - `.gitignore` (`!reports/tables/*.csv`), `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md` (plus pre-existing unstaged `requirements.txt` modification from user environment consolidation)
- **Commands Executed:**
  - `.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\03_Exploratory_Data_Analysis.ipynb` -> exit code 0 (`<1` MB executed notebook)
  - `.\.venv\Scripts\python.exe -m ruff check src tests` -> `All checks passed!` (exit code 0)
  - `.\.venv\Scripts\python.exe -m ruff format --check src tests` -> `11 files already formatted` (exit code 0)
  - `.\.venv\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **36 passed, 0 warnings** in `5.37s` (`91%` statement coverage)
  - `uv pip check --python .\.venv\Scripts\python.exe` -> `168` packages checked; surfaced `10` version-pin mismatches between `.venv`'s unpinned runtime installs and `pyproject.toml` `==` pins (documented in `DEC-008`)
- **Next Steps:** Run `pre-commit run --all-files`, commit Phase 02 deliverables, deliver the Phase 02 completion report, and await project-owner approval before starting Phase 03.


---

## 2026-12-05 — Pre-Phase-03 Reconciliation & Phase 03: Data Cleaning and Preparation

- **Phase:** Pre-Phase-03 Environment Reconciliation + Phase 03 (Data Cleaning and Preparation)
- **Work Completed:**
  - Verified restored Phase 00 dependency pins (`54977db`) and rebuilt `.venv-cardekho` (Python `3.10.17`, `166` compatible packages via `uv pip check`, `cardekho==0.1.0` editable installed, `cardekho-py310` kernel & `.git/hooks/pre-commit` rebound; `.venv` untouched), logged in `DEC-010`.
  - Implemented modular, deterministic, and idempotent Phase 03 cleaning architecture in `src/cardekho/`:
    - `src/cardekho/cleaning_rules.py`: SHA-256 integrity checks, strict/idempotent schema checks, whitespace/empty-string normalization, finite/non-negative/positive-target numeric validation, `DQ-01` (`Unnamed: 0` audit & removal), `DQ-07` (`car_name == brand + " " + model` verification/drop + `ISUZU -> Isuzu` canonicalization preserving `BMW`, `MG`, `Mercedes-AMG`, `Rolls-Royce`, and all `model` strings), `DQ-02` (deterministic `keep="first"` deduplication across 12 domain columns), `DQ-03` (`seats == 0 -> np.nan` without global imputation), `DQ-04` (`vehicle_age == 0` retention + `dq_flag_age_zero_high_km`), `DQ-05` (raw `km_driven` retention + `dq_flag_km_gt_500k`, `dq_flag_km_eq_selling_price`, `dq_flag_km_extreme_1m`), `DQ-06` (raw `'Electric'` retention + `dq_flag_electric_review`).
    - `src/cardekho/cleaning_validation.py`: Post-cleaning structural, dtype, missingness, duplicate, and INR-target preservation validator (`validate_cleaned_dataset`).
    - `src/cardekho/cleaning.py`: `clean_cardekho_with_audit`, `clean_cardekho_dataframe`, `generate_cleaning_summary_figure`, `build_cleaning_report`, and `run_cleaning_pipeline` CLI (`python -m cardekho.cleaning`).
  - Added `!reports/*.csv` to `.gitignore` (`DEC-014`) so Phase 03 audit CSVs under `reports/` are tracked while `data/raw/*` and `data/interim/*` stay ignored.
  - Executed `python -m cardekho.cleaning`, generating gitignored `data/interim/cardekho_cleaned.csv` (`15,244 × 17`, SHA-256 `7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57`), `reports/cleaning_report.md`, `reports/duplicate_audit.csv` (`329` rows across `162` groups), `reports/odometer_anomaly_audit.csv` (`30` rows), `reports/category_normalisation_mapping.csv` (`162` rows), and `reports/figures/cleaning_before_after_summary.png`.
  - Created 7 unit, edge-case, validation, and integration tests in `tests/test_cleaning.py`.
  - Updated `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md` (`DEC-010`–`DEC-014`), `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Files Created:**
  - `src/cardekho/cleaning_rules.py`, `src/cardekho/cleaning_validation.py`, `src/cardekho/cleaning.py`
  - `tests/test_cleaning.py`
  - `data/interim/cardekho_cleaned.csv` (gitignored)
  - `reports/cleaning_report.md`, `reports/duplicate_audit.csv`, `reports/odometer_anomaly_audit.csv`, `reports/category_normalisation_mapping.csv`, `reports/figures/cleaning_before_after_summary.png`
- **Files Modified:**
  - `.gitignore`, `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Commands Executed:**
  - `.\.venv-cardekho\Scripts\python.exe -m cardekho.cleaning` -> exit code 0 (`15,411 × 14 -> 15,244 × 17`; raw SHA-256 verified unchanged)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> `All checks passed!` (exit code 0)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests` -> `15 files already formatted` (exit code 0)
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **43 passed, 0 warnings** in `8.06s` (`94%` statement coverage)
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` packages compatible (exit code 0)
- **Next Steps:** Run `pre-commit run --all-files`, commit Phase 03 deliverables (`feat: complete phase 03 data cleaning and preparation`), submit Phase 03 completion report, and await project-owner approval before starting Phase 04.


---

## 2026-12-05 — Phase 03 Final Review: Leakage, Deduplication Sensitivity, Idempotence & Remote State Verification

- **Phase:** Phase 03 (Final Review Verification)
- **Work Completed:**
  - **Task 1 (Diagnostic Feature Leakage):** Formalized `CLEANED_COLUMN_ROLES`, `DIAGNOSTIC_ONLY_COLUMNS`, `TARGET_DERIVED_DIAGNOSTIC_FLAGS` (`("dq_flag_km_eq_selling_price",)`), `DIAGNOSTIC_FLAG_METADATA`, `assert_no_diagnostic_or_target_leakage()`, `get_model_predictor_columns()`, and `extract_model_predictors()` in `src/cardekho/cleaning_rules.py` (re-exported in `src/cardekho/cleaning.py`) so all five `dq_flag_*` columns remain in the cleaned dataset as diagnostic-only markers while being programmatically barred from model predictors and feature selection.
  - **Task 2 (Deduplication Sensitivity):** Verified `deduplicate_candidate_records()` excludes `Unnamed: 0`, compares all 12 domain columns including `selling_price`, retains deterministically via `keep="first"`, and reconciles `167` excess rows (`329` rows across `162` groups). Added configurable `deduplicate: bool = True` to `deduplicate_candidate_records()`, `clean_cardekho_with_audit()`, `clean_cardekho_dataframe()`, `run_cleaning_pipeline()`, `validate_cleaned_dataset(..., expect_deduplicated=...)`, and `--retain-duplicates` CLI flag generating `data/interim/cardekho_cleaned_with_duplicates.csv` (`15,411 × 17`) without overwriting `data/interim/cardekho_cleaned.csv`.
  - **Task 3 (Idempotence & Output Integrity):** Added `test_diagnostic_feature_leakage_guards_and_roles` and `test_deduplication_sensitivity_and_idempotence_integrity` verifying shuffled/non-default input index normalization, exact column order, exact dtypes across CSV reload, `selling_price` preserved as `int64` INR, and zero imputation/scaling/encoding/target transformation.
  - **Task 4 (Repository State):** Verified via `git ls-remote origin master` and `git fetch origin` that `dbd2b692583624cf8471f1e2ef6124c4209bd224` is present on GitHub `origin/master` (not rewritten; documented accurately in `docs/PROJECT_STATUS.md` with follow-up verification commit stacked cleanly on top).
- **Files Modified:**
  - `src/cardekho/cleaning_rules.py`, `src/cardekho/cleaning_validation.py`, `src/cardekho/cleaning.py`
  - `tests/test_cleaning.py`
  - `reports/cleaning_report.md`, `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md` (`DEC-015`), `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Verified Outputs & Checksums:**
  - `data/raw/cardekho_dataset.csv`: `15,411 × 14`, SHA-256 `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0` (unmodified)
  - `data/interim/cardekho_cleaned.csv`: `15,244 × 17`, SHA-256 `7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57` (unchanged)
  - `data/interim/cardekho_cleaned_with_duplicates.csv`: `15,411 × 17`, SHA-256 `5006cac995986f631df30c56695a9ed6d578912d17b09f108b13f2d39e15b132` (gitignored sensitivity variant)
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **45 passed, 0 warnings** (`94%` coverage)
- **Next Steps:** Commit Phase 03 final review updates cleanly on top of `dbd2b69` (without rewriting history), report `master` / `origin/master` status, and await Phase 04 approval.


---

## 2026-12-05 — Phase 04: Train/Validation/Test Splitting and Leakage-Safe Data Preparation

- **Phase:** Phase 04 (Train/Validation/Test Splitting and Leakage-Safe Data Preparation)
- **Work Completed:**
  - Extended `src/cardekho/cleaning_rules.py` with `RECORD_ID_COLUMN = "record_id"` so Phase 03's authoritative leakage guards (`assert_no_diagnostic_or_target_leakage()`, `get_model_predictor_columns()`, `extract_model_predictors()`) block `record_id` alongside `selling_price`, `Unnamed: 0`, `car_name`, and all five `dq_flag_*` columns.
  - Implemented reproducible two-stage price-quantile stratified splitting in `src/cardekho/splitting.py`:
    - `validate_splitting_input()`, `generate_deterministic_record_ids()` (`cdk_<sha256_prefix_16>` over canonical 12 domain columns + occurrence counter), `compute_price_quantile_bins()` (`pd.qcut` with deterministic reduction from `q=10` down to `2` and explicit `ValueError` instead of silent unstratified fallback), `split_cleaned_dataset()` (`70/15/15`, Stage A & Stage B `random_state=42`), `create_training_cv_splitter()` + `validate_cv_splits()` (5-fold shuffled KFold on `train` only), `validate_split_integrity()`, `validate_saved_split_files()`, `build_split_report()`, and `run_splitting_pipeline()`.
  - Generated gitignored `data/processed/` outputs: `train.csv` (`10,670 × 18`, `69.9948%`), `validation.csv` (`2,287 × 18`, `15.0026%`), `test.csv` (`2,287 × 18`, `15.0026%`), and `split_manifest.csv` (`15,244 × 6`). Preserved `selling_price` in untransformed `int64` INR and left the `2` `NaN` `seats` rows untouched inside `train.csv` (zero imputation/scaling/encoding/model training).
  - Created and executed `notebooks/04_Data_Splitting_and_Preparation.ipynb` (`10/10` code cells, `0` errors) and authored `reports/split_report.md`.
  - Created `8` comprehensive unit, edge-case, leakage-prevention, CV-index, reload-reproducibility, and real-dataset tests in `tests/test_splitting.py`.
  - Updated `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md` (`DEC-016`), `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Files Created:**
  - `src/cardekho/splitting.py`, `tests/test_splitting.py`
  - `notebooks/04_Data_Splitting_and_Preparation.ipynb`, `reports/split_report.md`
  - `data/processed/train.csv`, `data/processed/validation.csv`, `data/processed/test.csv`, `data/processed/split_manifest.csv` (all gitignored under `data/processed/*`)
- **Files Modified:**
  - `src/cardekho/cleaning_rules.py` (`RECORD_ID_COLUMN` exclusion)
  - `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m cardekho.splitting` -> exit code `0` (`10,670 / 2,287 / 2,287`, `10` price-quantile bins, reload integrity verified)
  - `.\.venv-cardekho\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\04_Data_Splitting_and_Preparation.ipynb` -> exit code `0` (`10/10` code cells executed, `0` errors)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests` -> `17 files already formatted`
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **53 passed, 0 warnings** (`92%` coverage)
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` packages compatible
  - Raw (`72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`) and cleaned (`7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57`) SHA-256 checksums verified unmodified.
- **Next Steps:** Commit Phase 04 (`feat: complete phase 04 data splitting and preparation`), deliver handover report, and wait for approval before Phase 05.


---

## 2026-12-05 — Phase 05: Feature Engineering and Leakage-Safe Preprocessing

- **Phase:** Phase 05 (Feature Engineering and Leakage-Safe Preprocessing)
- **Work Completed:**
  - Implemented [`src/cardekho/feature_engineering.py`](../src/cardekho/feature_engineering.py) (`DomainFeatureEngineer`, `validate_feature_engineering_input`, `engineer_domain_features`, `summarize_engineered_features`, `build_feature_engineering_report`) generating six deterministic candidate features (`km_per_year` with `vehicle_age == 0 -> NaN`, `log1p_km_driven`, `log1p_engine`, `log1p_max_power`, `age_x_km`, `power_to_engine_ratio`) without mutating inputs, touching `selling_price`, or performing global imputation.
  - Implemented [`src/cardekho/preprocessing.py`](../src/cardekho/preprocessing.py) (`StrictColumnValidator`, `QuantileOutlierClipper`, `build_numeric_pipeline`, `build_categorical_pipeline`, `build_preprocessing_pipeline`, `build_named_preprocessing_pipeline`, `PREPROCESSING_CONFIG_SPECS` A–J, `analyze_categorical_cardinality`, `run_preprocessing_experiments`, `build_preprocessing_report`) enforcing zero silent column drops, `keep_empty_features=True` all-missing column safety, `StandardScaler` vs `RobustScaler`, `most_frequent` vs `constant` (`"Unknown"`), rare-category OHE (`min_frequency=20`, `handle_unknown="infrequent_if_exist"`), and fold-fitted `1%–99%` winsorization without dropping rows.
  - Implemented [`src/cardekho/feature_selection.py`](../src/cardekho/feature_selection.py) (`deterministic_mutual_info_regression`, `compute_pairwise_jaccard`, `build_feature_selection_pipeline`, `run_feature_selection_experiments`, `build_feature_selection_report`) evaluating `VarianceThreshold` (`0.0`, `0.001`, `0.01`) and `SelectKBest` (`f_regression`, `mutual_info_regression(random_state=42)`, `k ∈ {10, 25, 50, 100}`) strictly inside 5 training CV folds (`KFold(n_splits=5, shuffle=True, random_state=42)` on `train.csv` only).
  - Implemented [`src/cardekho/dimensionality_reduction.py`](../src/cardekho/dimensionality_reduction.py) (`build_numerical_pca_pipeline`, `run_pca_experiments`, `build_dimensionality_reduction_report`) running numerical-only `SimpleImputer(median)` + `StandardScaler` + `PCA` (`no_pca` vs `0.90`, `0.95`, `0.99`) across base-6 and engineered-12 numeric spaces strictly inside training CV folds.
  - Created and executed [`notebooks/05_Feature_Engineering_and_Preprocessing.ipynb`](../notebooks/05_Feature_Engineering_and_Preprocessing.ipynb) (`10/10` code cells, `0` errors), writing 4 Markdown reports and 4 charts under `reports/figures/phase05_*.png`.
  - Created 4 comprehensive test modules (`tests/test_feature_engineering.py`, `test_preprocessing.py`, `test_feature_selection.py`, `test_dimensionality_reduction.py`) bringing total passing tests from `53` to `81`.
  - Updated `docs/DECISIONS.md` (`DEC-017`), `docs/DATA_DICTIONARY.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Files Created:**
  - `src/cardekho/feature_engineering.py`, `preprocessing.py`, `feature_selection.py`, `dimensionality_reduction.py`
  - `tests/test_feature_engineering.py`, `test_preprocessing.py`, `test_feature_selection.py`, `test_dimensionality_reduction.py`
  - `notebooks/05_Feature_Engineering_and_Preprocessing.ipynb`
  - `reports/feature_engineering_report.md`, `preprocessing_experiments.md`, `feature_selection_report.md`, `dimensionality_reduction_report.md`
  - `reports/figures/phase05_engineered_distributions.png`, `phase05_preprocessing_dims.png`, `phase05_feature_selection_stability.png`, `phase05_pca_explained_variance.png`
- **Files Modified:**
  - `docs/DATA_DICTIONARY.md`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\05_Feature_Engineering_and_Preprocessing.ipynb` -> exit code `0` (`10/10` code cells, `0` errors)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests` -> `25 files already formatted`
  - `.\.venv-cardekho\Scripts\python.exe -m pre_commit run --all-files` -> all 9 hooks passed
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **81 passed, 0 warnings** (`93%` coverage)
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` packages compatible
  - Verified all raw, cleaned interim, and processed split SHA-256 checksums unchanged; `models/` still holds `.gitkeep` only.
- **Next Steps:** Phase 05 commit `8e8277e` (`8e8277e38e9ea61f63789ed81c8939b098629974`) has been pushed to GitHub (`origin/master`). Project review identified no blocking implementation issues. Phase 06 awaits formal project-owner approval.

---

## 2026-12-05 — Phase 05 Status & GitHub Push Reconciliation

- **Phase:** Phase 05 (Status Reconciliation)
- **Summary:**
  - Verified Phase 05 commit `8e8277e` (`8e8277e38e9ea61f63789ed81c8939b098629974`) is pushed to GitHub (`origin/master`).
  - Recorded that project review identified no blocking implementation issues across `src/cardekho/`, tests, notebook outputs, or reports.
  - Confirmed Phase 06 (`Regression Model Development`) remains Not Started and awaits formal project-owner approval.

---

## 2026-12-05 — Phase 06: Regression Model Development & Benchmarking

- **Phase:** Phase 06 (Regression Model Development & Benchmarking)
- **Work Completed:**
  - Implemented [`src/cardekho/model_registry.py`](../src/cardekho/model_registry.py) (`ModelExperimentSpec`, `build_estimator_from_spec`, `get_phase06_experiment_registry`) defining `33` rational experiments across all `7` required regression families (`DummyRegressor`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `SVR`, `XGBRegressor`, `CatBoostRegressor`) with `raw` INR and `log1p(selling_price)` formulations; passed CatBoost `cat_features` as an immutable `tuple` to preserve `sklearn.base.clone()` invariants in `catboost==1.2.10`.
  - Implemented [`src/cardekho/modeling.py`](../src/cardekho/modeling.py) (`NativeCategoricalPreprocessor`, `build_preprocessing_for_mode`, `build_model_pipeline`, `extract_fitted_feature_names`) composing Phase 05 transformers inside fold-isolated `Pipeline` + `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` wrappers.
  - Implemented [`src/cardekho/model_evaluation.py`](../src/cardekho/model_evaluation.py) (`validate_prediction_array`, `compute_mae`, `compute_rmse`, `compute_r2`, `compute_mdape`, `compute_regression_metrics`, `prepare_modeling_xy`, `verify_train_validation_disjoint`, `evaluate_experiment_cv`, `evaluate_candidate_on_validation`) enforcing exact `11` approved predictors, zero `dq_flag_*`/`record_id`/`selling_price` leakage, non-finite rejection, transparent negative prediction accounting without silent clamping, OOF coverage assertions, and strict `train`/`validation` isolation (`test.csv` never read).
  - Implemented [`src/cardekho/model_experiments.py`](../src/cardekho/model_experiments.py) (`run_phase06_cv_benchmark`, `select_cv_shortlist`, `run_phase06_validation_comparison`, `select_provisional_champion`, `save_provisional_candidate`, `generate_phase06_figures`, `build_model_benchmark_report`, `build_model_selection_decision_report`, `run_phase06_pipeline`).
  - Created and executed [`notebooks/06_Regression_Model_Development.ipynb`](../notebooks/06_Regression_Model_Development.ipynb) end-to-end (`33/33` CV experiments succeeded on `train.csv`; `8` shortlisted candidates evaluated on `validation.csv`). Selected `P06-25-XGB-BASE-LOG1P` (`val_mae = 100,071.25 INR`, `val_rmse = 643,997.26 INR`, `val_r2 = 0.6767`, `val_mdape = 9.77%`, `0` negative predictions) as the provisional Phase 06 validation candidate (`models/provisional_phase06_candidate.joblib` & metadata JSON) while keeping `models/final_model.joblib` and `data/processed/test.csv` untouched.
  - Created `15` comprehensive synthetic/contract unit tests across `tests/test_phase06_modeling.py` and `tests/test_phase06_evaluation.py`, raising the total suite from `81` to `96` passing tests (`92%` coverage).
  - Generated reports & figures: `reports/model_benchmark_report.md`, `reports/model_selection_decision.md`, `reports/cross_validation_results.csv`, `reports/validation_model_comparison.csv`, `reports/model_experiment_register.csv`, `reports/experiment_log.csv`, `reports/tables/phase06_cv_fold_results.csv`, and `reports/figures/phase06_*.png` (`4` PNG figures).
  - Updated `docs/DECISIONS.md` (`DEC-018`), `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=550 notebooks\06_Regression_Model_Development.ipynb` -> exit code `0` (`33/33` CV experiments succeeded, `0` failures)
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **96 passed, 0 warnings** (`92%` statement coverage)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests notebooks/06_Regression_Model_Development.ipynb` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests notebooks/06_Regression_Model_Development.ipynb` -> `0` formatting issues
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` packages compatible
  - Verified all dataset & split SHA-256 checksums unchanged; `data/processed/test.csv` untouched; `models/final_model.joblib` absent.
- **Next Steps:** Phase 06 commit `d7deb65` (`d7deb655f94a0fb686732e9d8a9de56316e26271`) has been published to GitHub (`origin/master`). Implementation review passed, `data/processed/test.csv` remains untouched, and Phase 07 has not started.

---

## 2026-12-05 — Phase 06 Review & GitHub Push Reconciliation

- **Phase:** Phase 06 (Final Documentation Reconciliation)
- **Summary:**
  - Recorded Phase 06 implementation commit `d7deb655f94a0fb686732e9d8a9de56316e26271` (`d7deb65`) as published to `origin/master`.
  - Recorded that the Phase 06 implementation review passed and Phase 06 is formally approved and complete.
  - Confirmed the provisional Phase 06 validation champion remains `P06-25-XGB-BASE-LOG1P` (`val_mae = 100,071.25 INR`, `0` negative predictions, `models/provisional_phase06_candidate.joblib`).
  - Confirmed `data/processed/test.csv` (SHA-256 `0768be6ed361309d9f421acc50b5d7dbd7802e39ade9e4dbf1a89d3dd8dd9b10`) remains completely untouched and locked, and `models/final_model.joblib` has not been created.
  - Confirmed Phase 07 (`Cross-Validation, Hyperparameter Tuning and Final Evaluation`) has not started and awaits explicit project-owner approval.

---

## 2026-12-05 — Phase 07: Hyperparameter Optimization, Final Model Selection & Test Evaluation

- **Phase:** Phase 07 (Hyperparameter Optimization, Final Model Selection & Single-Use Test Evaluation)
- **Work Completed:**
  - Implemented Phase 07 modular pipeline: [`src/cardekho/model_artifacts.py`](../src/cardekho/model_artifacts.py) (pre-test selection lock persistence/immutability verification, `final_model.joblib` & `final_model_metadata.json` save/load, SHA-256 verification), [`src/cardekho/optuna_objectives.py`](../src/cardekho/optuna_objectives.py) (bounded search spaces with empirical CPU-safe CatBoost/RF upper bounds per `DEC-019`, fold-isolated 5-fold CV `train.csv`-only objectives with cumulative `MedianPruner`), [`src/cardekho/optimization.py`](../src/cardekho/optimization.py) (SQLite-persisted `TPESampler(seed=42)` batch resumption, stateless `ConvergenceStopper`, stability/fANOVA diagnostics, SHA-256-cached controlled CV config comparison), [`src/cardekho/final_model.py`](../src/cardekho/final_model.py) (parsimony-guarded validation selection, lock creation, `train + validation` `12,957`-row refit, strict single-pass `test.csv` evaluation & roundtrip verification), and [`src/cardekho/final_evaluation.py`](../src/cardekho/final_evaluation.py) (end-to-end orchestration, controlled winner promotion `>= 250 INR` CV MAE, reports, segment diagnostics, and `7` `phase07_*.png` plots).
  - Executed three Optuna TPE studies strictly inside `data/processed/train.csv` (`10,670` rows) 5-fold CV (`logs/optuna_studies.db`):
    - `XGBRegressor` (`config_a_baseline`, `log1p`): `60/60` (`43` completed, `17` pruned, `0` failed); Best Trial `#12` (`cv_mae_mean = 95,614.06 ± 1,126.00 INR`, `cv_rmse_mean = 243,286.71 INR`, `cv_r2_mean = 0.9186`, `cv_mdape_mean = 9.50%`, stable region `True`, `141.48s`).
    - `CatBoostRegressor` (`native_catboost_base`, `log1p`): `30/30` (`25` completed, `5` pruned, `0` failed); Best Trial `#22` (`cv_mae_mean = 97,359.06 ± 1,401.42 INR`, `cv_rmse_mean = 235,608.49 INR`, `cv_r2_mean = 0.9241`, `cv_mdape_mean = 9.55%`, stable region `True`, `2,907.71s`).
    - `RandomForestRegressor` (`config_a_baseline`, `log1p`): `40/40` (`23` completed, `17` pruned, `0` failed); Best Trial `#23` (`cv_mae_mean = 100,135.76 ± 1,872.66 INR`, `cv_rmse_mean = 273,984.71 INR`, `cv_r2_mean = 0.8952`, `cv_mdape_mean = 9.90%`, stable region `True`, `1,332.39s`).
  - Executed `14/14` controlled `train.csv` CV config checks (`0` negative predictions) and auto-promoted `P07-CFG-CAT-OHE-LOG1P` (`93,988.02 INR`) and `P07-CFG-XGB-BASE-RAW` (`94,653.84 INR`) to validation comparison.
  - Compared `6` candidates on `data/processed/validation.csv` (`2,287` rows) with `test.csv` unread: selected **`P07-TUNED-XGB-T012`** (`val_mae = 97,431.17 INR`, `val_rmse = 638,098.87 INR`, `val_r2 = 0.6826`, `val_mdape = 9.46%`, `0` negative preds; `+2,640.08 INR` gain and `3/4` secondary metric wins over preserved `P06-25-XGB-BASE-LOG1P` `100,071.25 INR`).
  - Locked immutable decision in `models/model_selection_lock.json` (`2026-12-05T07:52:27.529199+00:00`, `test_set_accessed = false`), refitted on `12,957` unique `train + validation` rows (`4.17s`, `167` fitted features) into `models/final_model.joblib` & `models/final_model_metadata.json`, and evaluated `data/processed/test.csv` **strictly once**: **`test_mae = 90,195.75 INR`**, **`test_rmse = 177,981.96 INR`**, **`test_r2 = 0.9493`**, **`test_mdape = 9.54%`**, **`negative_pred_count = 0`** (range `85,682.09`–`8,489,623.00 INR`), joblib reload max abs diff `0.000e+00 INR`.
  - Executed [`notebooks/07_Hyperparameter_Optimization_and_Final_Evaluation.ipynb`](../notebooks/07_Hyperparameter_Optimization_and_Final_Evaluation.ipynb) cleanly via `nbconvert` (`646,806` bytes; read-only display of single-pass test evaluation artifacts without re-opening `test.csv`).
  - Generated reports & figures: `reports/optuna_optimization_report.md`, `optuna_trial_results.csv`, `phase07_candidate_comparison.csv`, `final_model_selection_decision.md`, `final_test_evaluation_report.md`, `phase07_test_predictions.csv`, updated `reports/experiment_log.csv`, and `7` `reports/figures/phase07_*.png` plots.
  - Added Phase 07 unit/contract suites (`tests/test_phase07_optimization.py`, `tests/test_phase07_final_model.py`, plus `test_phase06_evaluation.py` coverage), verified all `103` tests passing.
- **Files Created:**
  - `src/cardekho/model_artifacts.py`, `optuna_objectives.py`, `optimization.py`, `final_model.py`, `final_evaluation.py`
  - `tests/test_phase07_optimization.py`, `tests/test_phase07_final_model.py`
  - `notebooks/07_Hyperparameter_Optimization_and_Final_Evaluation.ipynb`
  - `reports/optuna_optimization_report.md`, `optuna_trial_results.csv`, `phase07_candidate_comparison.csv`, `final_model_selection_decision.md`, `final_test_evaluation_report.md`, `phase07_test_predictions.csv`, `reports/figures/phase07_*.png` (`7` files)
  - Local gitignored artifacts: `models/model_selection_lock.json`, `models/final_model.joblib`, `models/final_model_metadata.json`, `logs/optuna_studies.db`, `logs/phase07_config_comparison_cache.json`
- **Files Modified:**
  - `src/cardekho/model_evaluation.py` (backward-compatible `.get("cv_*_std", 0.0)` lookup for Optuna validation comparison), `reports/experiment_log.csv`, `tests/test_phase06_evaluation.py`, `docs/DECISIONS.md`, `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, `docs/DEVELOPMENT_LOG.md`
- **Next Steps:** Phase 07 commit `be7bc6e` (`be7bc6e3b6b6e6c241b28625faee45aa16712cf6`) was approved and published to GitHub (`origin/master`), and Phase 08 (`Explainability, Clustering and Business Intelligence`) was authorized. Note: `models/model_selection_lock.json` and `models/final_model_metadata.json` remain ignored under `models/*` in `.gitignore`; recommend adding explicit tracking exceptions for these small JSON audit records while keeping `.joblib` model binaries ignored.

---

## 2026-12-05 — Phase 08: Explainability, Clustering & Business Intelligence

- **Phase:** Phase 08 (Explainability, Clustering & Business Intelligence; `test.csv` strictly untouched)
- **Work Completed:**
  - Implemented 4 Phase 08 source modules plus a dependency-free Markdown table utility:
    - [`src/cardekho/explainability.py`](../src/cardekho/explainability.py) (Workstreams 1 & 2 + Data-Access Audit): `assert_non_test_path()` safeguard, SHA-256 verification of non-test CSVs and Phase 07 locked artifacts, `shap.TreeExplainer(feature_perturbation="interventional")` on stratified `500` background / `1,000` explain rows (`log1p(selling_price)` space, `base_value = 13.4081` / `665,394.00 INR`, max additivity diff `3.43e-05 <= 1e-03`), `shap.approximate_interactions` + conditional regime splits, `4` representative local waterfall examples, `10`-repeat validation permutation importance using a separate train-only clone (`baseline val MAE = 97,431.17 INR`), and `reports/phase08_data_access_audit.json`.
    - [`src/cardekho/feature_ablation.py`](../src/cardekho/feature_ablation.py) (Workstream 3): `5` controlled experiments (`P08-ABL-ALL11`, `NO-IDENTITY`, `NO-USAGE`, `NO-MECH`, `NO-TRANS`) trained from scratch with locked Phase 07 `XGBRegressor` hyperparameters under identical `KFold(n_splits=5, shuffle=True, random_state=42)` CV (`10,670` rows) + `validation.csv` holdout (`2,287` rows).
    - [`src/cardekho/clustering.py`](../src/cardekho/clustering.py) (Workstream 4): `12,957`-row unsupervised clustering strictly excluding `selling_price`, `record_id`, `Unnamed: 0`, `car_name`, and `dq_flag_*`; compared `3` feature representations (`numeric_plus_compact_cat_no_model`, `numeric_plus_weighted_brand_model`, `numeric_only`) across `k=2..7`; selected `MiniBatchKMeans` (`numeric_plus_compact_cat_no_model`, `k=3`, Silhouette `0.4703`, DB `1.1286`, CH `6,672.5`, ARI `0.5824`, min cluster share `9.42%`) and profiled segments post-hoc (`C0`: `5.0L INR`, `C2`: `9.5L INR`, `C1`: `17.5L INR`).
    - [`src/cardekho/business_intelligence.py`](../src/cardekho/business_intelligence.py) (Workstreams 5–7 & Integrated BI Report): cross-sectional age-price association (`Spearman rho = -0.4809`, `Pearson r = -0.2414`, `p < 1e-100`) with bootstrap 95% CIs and fixed-spec age counterfactuals; brand resale comparison (`n >= 30`, `validate_brand_model_combinations()` preventing invalid `(brand, model)` counterfactuals, `11` matched-spec brands + `6` observational luxury/niche brands); strictly out-of-sample pricing signals (`10,670` 5-fold train OOF + `2,287` validation diagnostic, `70.11%` `near_reference`, `12.98%` `below_reference`, `16.91%` `above_reference` under `±15%` reference band, compacted in `reports/market_pricing_signals.csv` to `905,824` bytes `< 1,024 KB`); and 12-section `reports/phase08_business_intelligence_report.md`.
    - [`src/cardekho/utils.py`](../src/cardekho/utils.py): added dependency-free `dataframe_to_markdown()` helper (avoiding unnecessary runtime dependency on `tabulate`).
  - Added `13` unit and contract tests in [`tests/test_phase08_explainability_and_ablation.py`](../tests/test_phase08_explainability_and_ablation.py) and [`tests/test_phase08_clustering_and_bi.py`](../tests/test_phase08_clustering_and_bi.py).
  - Executed [`notebooks/08_Explainability_Clustering_and_Business_Intelligence.ipynb`](../notebooks/08_Explainability_Clustering_and_Business_Intelligence.ipynb) end-to-end cleanly via `nbconvert`, generating all `9` CSVs, `7` Markdown reports, `1` audit JSON, and `16` PNG figures in `reports/figures/`.
  - Updated `docs/DECISIONS.md` (`DEC-020`), `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, and `docs/DEVELOPMENT_LOG.md`.
- **Verification Summary:**
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **116 passed** (`86%` statement coverage across `4,974` statements)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src/ tests/ notebooks/08_Explainability_Clustering_and_Business_Intelligence.ipynb` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src/ tests/` -> all files formatted
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` compatible packages
  - All Phase 07 locked model artifacts and `data/processed/{train,validation,test}.csv` SHA-256 checksums verified bit-for-bit unchanged.
- **Next Steps:** Phase 08 commit `3173a150459c64284101672c41184e4e9a8ab019` (`3173a15`) is published on GitHub (`origin/master`).

---

## 2026-12-05 — Phase 08 Review Reconciliation: Audit JSON Tracking, Age Mean CI Semantics & GitHub Status

- **Phase:** Phase 08 (Review Corrections)
- **Summary:**
  - Updated [`.gitignore`](../.gitignore) to retain `models/*` and model-binary ignores (`*.joblib`, `*.pkl`, etc.) while adding explicit negation exceptions `!models/model_selection_lock.json` and `!models/final_model_metadata.json`, bringing both immutable Phase 07 JSON audit files under Git version control without modifying their contents (`7f7c580801d1055d9b811c40f09115797e935b0df7295d5590cb7a7b82b40d61` and `4d10be0bda852967cc8398c31e55c7bc32fb6c30fb6af7eb8ec2a113bec98611`).
  - Fixed `model_estimated_pdp_age` in [`src/cardekho/business_intelligence.py`](../src/cardekho/business_intelligence.py) so `mean_ci95_low_inr` and `mean_ci95_high_inr` compute genuine percentile bootstrap 95% confidence intervals of the cohort mean (`bootstrap_stat_ci(..., stat_fn=np.mean)`), preserving the existing median bootstrap CI (`median_ci95_*`) and keeping `q25_price_inr` / `q75_price_inr` as distribution quartiles; aligned `reports/age_price_report.md`, `reports/age_price_analysis.csv`, `reports/phase08_business_intelligence_report.md`, and `notebooks/08_Explainability_Clustering_and_Business_Intelligence.ipynb` terminology accordingly.
  - Added interval-semantics assertions in [`tests/test_phase08_clustering_and_bi.py`](../tests/test_phase08_clustering_and_bi.py) verifying bootstrap 95% CIs vs raw prediction quartiles.
  - Reconciled `docs/PROJECT_STATUS.md`, `docs/PROJECT_PLAN.md`, and `docs/DEVELOPMENT_LOG.md` to record Phase 08 commit `3173a150459c64284101672c41184e4e9a8ab019` as published on GitHub (`origin/master`), with Phase 09 remaining `Not Started` awaiting explicit approval.

---

## 2026-12-05 — Phase 09: Streamlit Application, Presentation Experience & Final Delivery

- **Phase:** Phase 09 (Streamlit Application, Presentation Experience & Final Delivery)
- **Work Completed:**
  - Implemented strict read-only data/model governance and live validation backend in `src/cardekho/`:
    - [`src/cardekho/app_data.py`](../src/cardekho/app_data.py): `assert_non_test_path()` blocking `test.csv`, SHA-256 verification (`verify_artifact_integrity()`, `load_final_model_verified()`) for `models/final_model.joblib`, `models/final_model_metadata.json`, and `models/model_selection_lock.json`, optional `CARDEKHO_MODEL_PATH` override support, validated `APPROVED_REPORT_SCHEMAS` CSV/Markdown/PNG loaders (`load_approved_report_csv()`, `load_approved_report_md()`, `get_figure_path()`), and `build_reference_schema_from_non_test_splits()`.
    - [`src/cardekho/app_validation.py`](../src/cardekho/app_validation.py): Indian comma grouping (`format_inr()`, `format_inr_compact()`), dependent Brand→Model filtering & automatic reset (`resolve_brand_model_selection()`), strict 11-predictor validation + non-blocking DQ/training-range warnings (`validate_vehicle_inputs()`), Phase 08 `±15%` asking-price comparison (`compute_asking_price_signal()`), age-cohort reference context (`AGE_BAND_MDAPE_REFERENCE`), and `.predict()` wrapper enforcing finite positive INR output (`predict_vehicle_price()`).
    - Generated Git-tracked UI reference schema [`configs/app_reference_schema.json`](../configs/app_reference_schema.json) strictly from `data/processed/train.csv` + `data/processed/validation.csv` (`12,957` non-test rows; `31` brands, `120` `(brand, model)` reference profiles, `3` quick presets, numeric quantiles/bounds) so UI controls work without exposing `test.csv` or processed splits.
  - Built editorial presentation-style Streamlit frontend (`app/` + `.streamlit/config.toml`):
    - [`.streamlit/config.toml`](../.streamlit/config.toml): clean editorial light theme, `gatherUsageStats = false`, `showErrorDetails = false`, `toolbarMode = "minimal"`, `headless = true`, `enableXsrfProtection = true`.
    - [`app/Home.py`](../app/Home.py) & [`app/styles/theme.css`](../app/styles/theme.css): session-state chapter routing (`0..11`), `?chapter=N` deep-link sync, light editorial typography/KPI badges, distraction-free Presentation mode hiding sidebar cleanly.
    - [`app/components/`](../app/components/): `navigation.py` (Presentation & Explore state machine, sidebar outline, top utility bar, bottom `← Previous` / Progress / `Next →`), `presentation_header.py`, `metric_cards.py` (`Test` / `Validation` / `5-Fold CV` / `OOF + Val` / `Dataset` scope pills), `charts.py` (`@st.cache_resource` / `@st.cache_data` loaders + editorial Plotly charts & safe PNG renderer), `prediction_form.py` (presets, dependent Brand→Model reset, `Fill Typical Specs`, validation, `Reset Inputs`, asking-price comparison, formatted INR result, cohort context, global SHAP drivers, and disclaimers), `footers.py`.
    - [`app/chapters/`](../app/chapters/): [`landing.py`](../app/chapters/landing.py) + Chapters `01`–`11` (`ch01_business_problem.py` through `ch11_conclusions.py`) narrating Phases 00–08, live interactive valuation (`ch10`), and limitations/roadmap (`ch11`).
  - Added `11` comprehensive unit, integrity, validation, inference, navigation, governance-AST, and `AppTest` UI tests in [`tests/test_phase09_app.py`](../tests/test_phase09_app.py).
  - Updated [`pyproject.toml`](../pyproject.toml) (`src = ["src", "tests", "app"]`, `per-file-ignores` for `app/Home.py` `N999` and `app/chapters/*.py` prose `E501`), [`README.md`](../README.md), [`docs/USER_GUIDE.md`](../docs/USER_GUIDE.md), [`docs/DECISIONS.md`](../docs/DECISIONS.md) (`DEC-021`), [`docs/PROJECT_PLAN.md`](../docs/PROJECT_PLAN.md), [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md), and [`docs/DEVELOPMENT_LOG.md`](../docs/DEVELOPMENT_LOG.md).
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **127 passed** (`85%` statement coverage across `5,447` statements)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests app` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests app` -> `69 files already formatted`
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` compatible packages
  - `.\.venv-cardekho\Scripts\python.exe -m pre_commit run --all-files` -> all hooks passed cleanly
  - Verified live local Streamlit server rendering in headless Chromium CDP across Landing + Chapters `02`, `04`, `06`, `07`, `08`, `09`, `10` (form + settled valuation output), and `11` (`0` Streamlit/runtime exceptions).
  - Verified all Phase 04/07/08 dataset and model artifact SHA-256 checksums (`final_model.joblib`, `final_model_metadata.json`, `model_selection_lock.json`, `train.csv`, `validation.csv`, `test.csv`) remain bit-for-bit unchanged.
  - **Test Data Integrity Audit (Phase 09):** During Phase 09, the test dataset was not loaded into a DataFrame, analysed, used for inference, training, feature selection, or application decisions. The file was read only for a SHA-256 integrity verification to confirm that its contents remained unchanged.
- **Next Steps:** Phase 09 committed locally (`e13c868`, `feat: complete phase 09 presentation-style streamlit application`) plus documentation audit clarification (`docs: clarify phase 09 test data integrity audit`); stop cleanly with no automatic remote push.

---

## 2026-12-05 — Phase 09 Enhancement: Centralized ECB INR-to-EUR Display Conversion

- **Phase:** Phase 09 (Display Currency Conversion Across Streamlit UI, Charts & Exports)
- **Work Completed:**
  - Created [`src/cardekho/currency.py`](../src/cardekho/currency.py) as the sole centralized exchange-rate configuration (`CurrencyDisplayConfig` / `CURRENCY_CONFIG`: `1 EUR = 100.427 INR`, `European Central Bank (ECB) reference rate`, dated `4 December 2026`), providing finite/non-boolean numeric conversion (`convert_inr_to_eur()`, `convert_eur_to_inr()`, `convert_inr_series_to_eur()`, `convert_inr_columns_to_eur()`), `-0.0` normalization, EUR formatting (`format_eur()`, `format_eur_compact()`, `format_inr_as_eur()`, `format_inr_as_eur_compact()`), `EXCHANGE_RATE_DISCLOSURE`, and `INDIAN_MARKET_ORIGIN_NOTE`.
  - Updated [`src/cardekho/app_data.py`](../src/cardekho/app_data.py) (`APPROVED_REPORT_SCHEMAS` extended strictly for approved Phase 02/03/07 non-test report CSVs `tables/eda_bivariate_grouped_{fuel_type,transmission_type,seller_type}.csv`, `odometer_anomaly_audit.csv`, and `phase07_test_predictions.csv` while keeping `assert_non_test_path()` blocking `test.csv`) and [`src/cardekho/app_validation.py`](../src/cardekho/app_validation.py) (keeping `.predict()` and `compute_asking_price_signal()` strictly in INR while converting `predicted_price_eur`, `asking_price_eur`, `AGE_BAND_MDAPE_REFERENCE` test MAE, and formatted outputs once at the boundary).
  - Updated all Streamlit presentation layers (`app/components/{charts,footers,navigation,prediction_form}.py` and `app/chapters/{landing,ch01..ch04,ch06..ch11}.py`): replaced INR-labeled static figures with interactive EUR Plotly charts (`build_price_distribution_chart`, `build_bivariate_categorical_price_chart`, `build_dq_highlights_chart`, `build_cleaning_summary_chart`, `build_cv_benchmark_chart`, `build_validation_shortlist_chart`, `build_phase07_validation_chart`, `build_phase07_test_diagnostic_charts`, `build_optuna_history_chart`, `build_local_shap_chart`, `build_permutation_importance_chart`, `build_feature_ablation_chart`, `build_cluster_price_chart`, `build_age_curve_chart`, `build_brand_resale_chart`) while retaining currency-free static PNGs (`shap_summary_bar.png`, `cluster_visualization.png`, `price_deviation_*.png`, `phase05_*.png`, etc.), switched live inputs/downloads to EUR (`Seller Asking Price (EUR)`, `Estimate Selling Price (EUR)`, `cardekho_valuation_eur.json`, `age_price_analysis_eur.csv`, `brand_resale_intelligence_eur.csv`, `market_pricing_signals_eur.csv`), preserved `R²`, `MdAPE`, counts, and `pct_deviation` percentages unchanged, and displayed ECB exchange-rate disclosures + historical Indian listing caveats throughout.
  - Updated [`tests/test_phase09_app.py`](../tests/test_phase09_app.py) (`14` Phase 09 tests including AST single-source-of-truth enforcement confirming `100.427` appears nowhere outside `currency.py`, zero `₹`/`Lakh`/`Crore` in UI code, rounding/boundary edge cases, metric invariance, Plotly chart EUR verification, and full `AppTest` navigation/live prediction verification), [`README.md`](../README.md), [`docs/USER_GUIDE.md`](../docs/USER_GUIDE.md), [`docs/DECISIONS.md`](../docs/DECISIONS.md) (`DEC-022`), [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md), and [`docs/DEVELOPMENT_LOG.md`](../docs/DEVELOPMENT_LOG.md).
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **130 passed** (`85%` coverage across `5,527` statements)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests app` -> `All checks passed!`
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests app` -> `70 files already formatted`
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `166` compatible packages
  - `.\.venv-cardekho\Scripts\python.exe -m pre_commit run --all-files` -> all hooks passed cleanly
  - Verified all immutable dataset (`train.csv`, `validation.csv`, `test.csv`) and locked model (`final_model.joblib`, `final_model_metadata.json`, `model_selection_lock.json`, `provisional_phase06_candidate.joblib`) SHA-256 hashes remain bit-for-bit unchanged; during Phase 09, `test.csv` was read only for SHA-256 verification.
- **Next Steps:** EUR display conversion committed locally; stop cleanly with no automatic remote push.

---

## 2026-12-06 — Phase 09 Enhancement: Private Hugging Face Hub Bootstrap for Streamlit Community Cloud

- **Phase:** Phase 09 (Streamlit Community Cloud Artifact Hosting & Integrity Enforcement)
- **Work Completed:**
  - Pinned `huggingface-hub==2.6.0` in [`requirements.txt`](../requirements.txt) and [`pyproject.toml`](../pyproject.toml) (verified `172` compatible packages under Python `3.10.17` via `uv pip check`).
  - Implemented [`src/cardekho/model_artifact_bootstrap.py`](../src/cardekho/model_artifact_bootstrap.py) (`APPROVED_HF_REPO_ID = "AvyayJain/cardekho-price-intelligence"`, `DEFAULT_HF_REVISION = "main"`, `REMOTE_ARTIFACT_SPECS`, `ArtifactBootstrapError`, `BootstrappedArtifactsResult`, `sanitize_secret_text()`, `resolve_model_cache_dir()`, `resolve_hf_credentials()`, `_download_and_verify_single_artifact()`, thread-safe `ensure_all_model_artifacts()`):
    - Preserves local development workflow (`source="local"`, zero HF secrets or network calls when all four local binaries match SHA-256).
    - For cloud/clean clones, checks persistent cache (`~/.cache/cardekho/models/` or `CARDEKHO_MODEL_CACHE_DIR`), re-verifies SHA-256 before reuse, discards corrupted cached copies, and downloads missing `.joblib` root files (`final_model.joblib`, `svr_rbf.joblib`, `random_forest.joblib`, `catboost.joblib`) using `HF_TOKEN` + `HF_REPO_ID` (+ optional `HF_REVISION`) from `st.secrets` or environment variables.
    - Enforces SHA-256 verification inside temp staging before atomic `os.replace`, refuses partial `<4` model availability, and redacts any token patterns (`hf_...`) from diagnostic errors and logs.
  - Updated [`src/cardekho/app_data.py`](../src/cardekho/app_data.py) (`EXPECTED_COMPARISON_MODEL_SHA256S`, `enforce_approved_hashes=True`, `require_all_available=True`, and committed `models/comparison/*_metadata.json` resolution when `.joblib` binaries reside in external cache paths).
  - Updated [`app/components/charts.py`](../app/components/charts.py) (`@st.cache_resource` `cached_bootstrap_artifacts()`, wired `cached_load_final_model()`, `cached_comparison_registry()`, and `cached_integrity_status()`) and [`app/components/prediction_form.py`](../app/components/prediction_form.py) (safe UI degradation on Chapter 10 with `HF_TOKEN`/`HF_REPO_ID` cloud setup guidance while leaving Chapters `01`–`09` and `11` interactive).
  - Created [`tests/test_hf_bootstrap.py`](../tests/test_hf_bootstrap.py) (`11` test functions covering all `18` mocked HF Hub, SHA-256 rejection, cache reuse/recovery, 4-model enforcement, local dev fallback, metadata/lock validation, zero-`data/` cloud simulation, and zero-token-leakage scenarios) and updated [`tests/test_phase09_app.py`](../tests/test_phase09_app.py) AST governance scan and clean-clone Chapter 10 check.
  - Updated [`docs/USER_GUIDE.md`](../docs/USER_GUIDE.md), [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md), and [`docs/DEVELOPMENT_LOG.md`](../docs/DEVELOPMENT_LOG.md) with Streamlit Secrets instructions and explicit warnings never to commit real tokens or `.streamlit/secrets.toml`.
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing` -> **151 passed** (`86%` coverage across `6,114` statements)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests app` -> `All checks passed!` (`0` errors)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests app` -> `73 files already formatted` (`0` errors)
  - `uv pip check --python .\.venv-cardekho\Scripts\python.exe` -> `172` compatible packages
  - `.\.venv-cardekho\Scripts\python.exe -m pre_commit run --all-files` -> all hooks passed cleanly
  - Verified all four model binaries, `final_model_metadata.json`, `model_selection_lock.json`, and `data/processed/test.csv` SHA-256 hashes remain bit-for-bit unchanged.
- **Next Steps:** Stop cleanly after verification without committing or pushing; await project-owner review.

---

## 2026-12-06 — Phase 09 Enhancement: Local `.env` Hugging Face Credential Configuration

- **Phase:** Phase 09 (Dual-Environment Credential Resolution: Local `.env` + Streamlit Cloud `st.secrets`)
- **Work Completed:**
  - Verified [`.gitignore`](../.gitignore) already excludes `.env` and `.env.*` while tracking `!.env.example` (`git ls-files .env` empty; `git check-ignore .env` exits `0`), and verified `python-dotenv==1.2.4` is already pinned in [`requirements.txt`](../requirements.txt) and [`pyproject.toml`](../pyproject.toml).
  - Updated [`src/cardekho/model_artifact_bootstrap.py`](../src/cardekho/model_artifact_bootstrap.py) with `load_project_dotenv(project_root, dotenv_path_override=None)` loading the explicit project-root `.env` (`resolve_project_root(project_root) / ".env"`) via `load_dotenv(..., override=False)` independent of `os.getcwd()`, and updated `resolve_hf_credentials()` + `ensure_all_model_artifacts()` to enforce `st.secrets` -> environment variables -> project-root `.env` while never creating/modifying `.env` or leaking token values.
  - Updated [`.env.example`](../.env.example) with placeholder `HF_TOKEN=your_huggingface_read_token` and `HF_REPO_ID=AvyayJain/cardekho-price-intelligence` alongside existing `CARDEKHO_*` and `KAGGLE_*` templates.
  - Updated [`app/components/prediction_form.py`](../app/components/prediction_form.py), [`docs/USER_GUIDE.md`](../docs/USER_GUIDE.md), [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md), and [`docs/DEVELOPMENT_LOG.md`](../docs/DEVELOPMENT_LOG.md) to reflect local `.env` + cloud App Secrets precedence.
  - Extended [`tests/test_hf_bootstrap.py`](../tests/test_hf_bootstrap.py) (`test_dotenv_credential_loading_precedence_and_cwd_independence`, `test_dotenv_missing_file_missing_keys_and_no_token_leakage`, `test_dotenv_git_security_and_cloud_secrets_compatibility`) covering all 12 `.env` loading, precedence, CWD-independence, missing-file/key, zero-leakage, `.gitignore`, and Streamlit Cloud simulation assertions.
- **Commands Executed & Actual Results:**
  - `.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing -q` -> **154 passed** (`86%` coverage across `6,124` statements)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff check src tests app` -> `All checks passed!` (`0` errors)
  - `.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests app` -> `73 files already formatted` (`0` errors)
  - Verified `.env` is absent on disk in workspace root (user must populate local `.env` with their token if testing remote bootstrap), `.streamlit/secrets.toml` is absent, and all model/metadata/lock/`test.csv` SHA-256 hashes remain unchanged.
- **Next Steps:** Run `pre-commit run --all-files`, `uv pip check`, and security/checksum verification; await project-owner review without committing or pushing.
