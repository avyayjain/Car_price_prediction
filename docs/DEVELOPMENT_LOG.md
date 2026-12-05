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
