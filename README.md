# CarDekho Used-Car Price Intelligence

A reproducible, modular, and academically defensible machine learning system for predicting used-car selling prices (`selling_price` in INR) in India, analysing age- and brand-driven resale patterns, and providing market pricing intelligence via a Streamlit application.

---

## 1. Project Overview

**CarDekho Used-Car Price Intelligence** (`cardekho`) follows the CRISP-DM lifecycle across ten structured phases (Phase 00 through Phase 09), enforcing strict train/validation/test isolation, centralized YAML configuration, unit testing, code-quality checks, and experiment tracking.

> **Current Stage:** Phase 00 (Project Setup and Environment). Dataset acquisition, exploratory data analysis, and model training are intentionally deferred to subsequent phases.

---

## 2. Business Objectives

- **Primary Objective:** Predict used-car selling prices (`selling_price`, continuous target in INR) accurately on unseen listings.
- **Secondary Objective 1 — Depreciation & Brand Resale Analytics:** Quantify age-related resale depreciation curves and brand-level resale value retention differences.
- **Secondary Objective 2 — Market Pricing Intelligence:** Compare listing asking prices against model-estimated fair values to highlight underpriced, fairly priced, and overpriced listings.

---

## 3. Project Architecture

```text
Car_price_prediction/
├── data/
│   ├── raw/                  # Immutable raw dataset files (ignored by Git; .gitkeep tracked)
│   ├── interim/              # Intermediate cleaned artifacts (ignored by Git; .gitkeep tracked)
│   └── processed/            # Train/val/test and feature artifacts (ignored by Git; .gitkeep tracked)
├── notebooks/                # Exploratory and analytical Jupyter notebooks
├── src/
│   └── cardekho/             # Importable Python package (src layout)
│       ├── __init__.py
│       ├── config.py         # Centralized YAML + .env configuration loader
│       ├── data_loader.py    # Validated CSV I/O helpers
│       ├── validation.py     # Schema, split, and target validation helpers
│       ├── logging_config.py # Structured console + file logging
│       └── utils.py          # Filesystem and JSON/YAML utilities
├── app/                      # Streamlit web application (Phase 09)
├── models/                   # Serialized pipeline + model artifacts (ignored by Git)
├── reports/
│   ├── figures/              # Saved charts and explainability plots
│   └── tables/               # Summary tables and evaluation metrics
├── tests/                    # Pytest unit and integration tests
├── configs/
│   └── config.yaml           # Centralized project, split, CV, and artifact config
├── docs/                     # Specification, plan, methodology, status, logs, and guides
├── .env.example              # Safe environment variable template
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── Makefile
├── README.md
└── LICENSE
```

---

## 4. Technology Stack

- **Selected Python Version:** **Python 3.10.17** (isolated in `.venv-cardekho/` via `uv`; the pre-existing PyCharm `.venv/` using Python 3.9.6 is left untouched).
- **Data & Scientific Computing:** `pandas==2.2.3`, `numpy==2.0.2`, `scipy==1.14.1`, `statsmodels==0.14.6`
- **Machine Learning & Tuning:** `scikit-learn==1.6.1`, `xgboost==2.1.4`, `catboost==1.2.10`, `optuna==4.1.0`, `joblib==1.4.2`
- **Explainability & Visualization:** `shap==0.49.1`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `plotly==5.24.1`
- **Application & Configuration:** `streamlit==1.42.2`, `pyyaml==6.0.4`, `python-dotenv==1.2.4`
- **Quality Assurance & Tooling:** `pytest==8.4.2`, `pytest-cov==6.3.0`, `ruff==0.9.10`, `pre-commit==4.6.2`, `jupyter==1.1.1`, `ipykernel==6.31.0`

---

## 5. Python Environment Setup

Create and activate the dedicated **Python 3.10.17** environment (`.venv-cardekho`) using `uv` without modifying the pre-existing `.venv`:

### Windows (PowerShell)

```powershell
uv venv .venv-cardekho --python 3.10.17
.\.venv-cardekho\Scripts\Activate.ps1
python --version
```

### Linux / macOS

```bash
uv venv .venv-cardekho --python 3.10.17
source .venv-cardekho/bin/activate
python --version
```

---

## 6. Dependency Installation

Install pinned runtime and development dependencies, then install `cardekho` in editable mode:

### Windows (PowerShell)

```powershell
uv pip install --python .\.venv-cardekho\Scripts\python.exe -r requirements-dev.txt
uv pip install --python .\.venv-cardekho\Scripts\python.exe --no-deps -e .
```

### Linux / macOS / Makefile

```bash
make install-dev
```

*(For runtime-only installation without dev tools, use `requirements.txt` instead of `requirements-dev.txt`.)*

Optional environment file setup:

```powershell
Copy-Item .env.example .env
```

---

## 7. Notebook Execution Instructions

Register the `.venv-cardekho` kernel and launch Jupyter:

```powershell
.\.venv-cardekho\Scripts\python.exe -m ipykernel install --user --name cardekho-py310 --display-name "Python 3.10.17 (cardekho)"
.\.venv-cardekho\Scripts\python.exe -m jupyter lab
```

Select the **`Python 3.10.17 (cardekho)`** kernel when running notebooks under `notebooks/`.

---

## 8. Testing & Code Quality Instructions

Run the test suite, coverage, Ruff linter, and formatter:

```powershell
# Run all tests
.\.venv-cardekho\Scripts\python.exe -m pytest

# Run tests with coverage
.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing

# Lint source and tests
.\.venv-cardekho\Scripts\python.exe -m ruff check src tests

# Check formatting
.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests

# Auto-format code
.\.venv-cardekho\Scripts\python.exe -m ruff format src tests
```

---

## 9. Streamlit Launch Instructions

The Streamlit application (`app/streamlit_app.py`) will be built in **Phase 09**. Once implemented, launch it with:

```powershell
.\.venv-cardekho\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 10. Dataset Acquisition Instructions

Dataset acquisition is scheduled for **Phase 01 (Business Understanding and Dataset Acquisition)** and is **not** executed during Phase 00.

When Phase 01 begins:
1. Obtain the approved CarDekho used-car CSV dataset (either via manual download or Kaggle API using local `.env` credentials—never commit credentials or raw CSVs).
2. Place the raw CSV file inside `data/raw/`.
3. Update `data.raw_filename` in `configs/config.yaml` and document exact column schemas in `docs/DATA_DICTIONARY.md` after inspecting the actual CSV.

---

## 11. Project Limitations

- **Current Phase Limitation:** Phase 00 establishes engineering scaffolding only; no dataset has been inspected, cleaned, or modeled yet.
- **Geographic & Temporal Scope:** Predictions will reflect historical Indian used-car listings represented in the CarDekho dataset once acquired, and may not generalize outside those vehicle segments, cities, or market periods without periodic retraining.
- **Listing vs. Transaction Price:** Listing-based datasets reflect advertised selling/asking prices rather than unobserved final negotiated transaction prices unless explicitly documented in the source dataset.
- **Platform Note:** `Makefile` `clean` target uses POSIX shell commands (`rm`, `find`); Windows users should run the explicit PowerShell equivalents documented above.
