# CarDekho Used-Car Price Intelligence

A reproducible, leakage-safe machine learning and storytelling presentation system for predicting used-car selling prices (`selling_price` originally recorded in INR in India, displayed in EUR across the application), analyzing cross-sectional age and brand resale patterns, and surfacing out-of-sample pricing signals via a Streamlit web application.

---

## 1. Project Overview

**CarDekho Used-Car Price Intelligence** (`cardekho`) spans all ten structured CRISP-DM phases (**Phase 00 through Phase 09**), enforcing strict train/validation/test isolation, centralized YAML configuration, centralized ECB display currency conversion ([`src/cardekho/currency.py`](src/cardekho/currency.py)), unit and UI testing, Ruff/pre-commit quality checks, cryptographic artifact locking, and presentation-style Streamlit delivery.

> **Current Stage:** **Phase 09 Complete** — Locked final model `P07-TUNED-XGB-T012` (`Test MAE €898.12`, `Test RMSE €1,772.25`, `MdAPE 9.54%`, `R² 0.9493` under `1 EUR = 100.427 INR`, ECB reference rate dated `4 December 2026`), Phase 08 explainability/BI reports, and the 11-chapter interactive Streamlit presentation application (`app/Home.py`) are implemented and verified locally.

---

## 2. Business Objectives

- **Primary Objective:** Predict used-car `selling_price` accurately on unseen listings from 11 approved vehicle and listing predictors (internal inference strictly in native INR; converted once at the UI presentation boundary to EUR via `1 EUR = 100.427 INR`).
- **Secondary Objective 1 — Market Segmentation, Age & Brand Analytics:** Segment the market strictly from vehicle specifications (`k=3`), quantify cross-sectional age-price patterns, and evaluate valid `(brand, model)` matched-specification brand comparisons without causal overclaiming.
- **Secondary Objective 2 — Out-of-Sample Pricing Intelligence:** Compare listing asking prices against model point estimates using the documented currency-invariant `±15%` reference band (`below_reference`, `near_reference`, `above_reference`).

---

## 3. Repository Architecture

```text
Car_price_prediction/
├── .streamlit/
│   └── config.toml               # Clean light editorial theme & headless settings
├── app/
│   ├── Home.py                   # Streamlit presentation entrypoint (Landing + Chapters 01–11)
│   ├── chapters/                 # landing.py + ch01_...py through ch11_conclusions.py
│   ├── components/               # navigation.py, presentation_header.py, metric_cards.py, charts.py, prediction_form.py, footers.py
│   └── styles/theme.css          # Editorial typography, KPI strip, callout & focus-mode CSS
├── configs/
│   ├── config.yaml               # Project, split, CV, and artifact settings
│   └── app_reference_schema.json # Non-test UI dropdowns, brand-model pairs & percentile bounds
├── data/
│   ├── raw/                      # Immutable Kaggle CSV (gitignored; .gitkeep tracked)
│   ├── interim/                  # Phase 03 cleaned dataset (gitignored)
│   └── processed/                # Phase 04 train/validation/test & manifest (gitignored; test.csv locked)
├── models/
│   ├── final_model.joblib        # Frozen Phase 07 XGBRegressor bundle (gitignored, SHA-256 verified)
│   ├── final_model_metadata.json # Tracked JSON audit record (SHA-256 verified)
│   └── model_selection_lock.json # Tracked immutable pre-test lock (SHA-256 verified)
├── notebooks/                    # Executed Jupyter notebooks 01 through 08
├── reports/
│   ├── figures/                  # Approved Phase 02–08 PNG charts & interactive HTML
│   ├── tables/                   # Phase 02–06 summary tables
│   └── *.md, *.csv, *.json       # Audited reports, metrics, SHAP/BI outputs & access logs
├── src/cardekho/                 # Importable Python package (cleaning, splitting, FE, tuning, BI, currency, app_data, app_validation)
├── tests/                        # Comprehensive Pytest suite (unit, contract, integrity, AppTest UI)
├── docs/                         # Plan, Status, Methodology, Decisions, Log, Data Dictionary & User Guide
├── pyproject.toml                # Package config, Ruff & Pytest settings
├── requirements.txt              # Pinned runtime dependencies (Python 3.10.17)
└── requirements-dev.txt          # Development & QA dependencies
```

---

## 4. Technology Stack

- **Python:** **3.10.17** (isolated in `.venv-cardekho/` via `uv`; pre-existing `.venv/` left untouched)
- **Data & Scientific Computing:** `pandas==2.2.3`, `numpy==2.0.2`, `scipy==1.14.1`, `statsmodels==0.14.6`
- **Machine Learning & Tuning:** `scikit-learn==1.6.1`, `xgboost==2.1.4`, `catboost==1.2.10`, `optuna==4.1.0`, `joblib==1.4.2`
- **Explainability & Visualization:** `shap==0.49.1`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `plotly==5.24.1`
- **Application & Configuration:** `streamlit==1.42.2`, `pyyaml==6.0.4`, `python-dotenv==1.2.4`
- **QA & Tooling:** `pytest==8.4.2`, `pytest-cov==6.3.0`, `ruff==0.9.10`, `pre-commit==4.6.2`

---

## 5. Local Environment & Installation

### Windows (PowerShell)

```powershell
uv venv .venv-cardekho --python 3.10.17
.\.venv-cardekho\Scripts\Activate.ps1
uv pip install --python .\.venv-cardekho\Scripts\python.exe -r requirements-dev.txt
uv pip install --python .\.venv-cardekho\Scripts\python.exe --no-deps -e .
```

### Linux / macOS

```bash
uv venv .venv-cardekho --python 3.10.17
source .venv-cardekho/bin/activate
uv pip install -r requirements-dev.txt
uv pip install --no-deps -e .
```

---

## 6. Running the Streamlit Presentation Application Locally

Launch the interactive 11-chapter storytelling application (`app/Home.py`) with:

```powershell
.\.venv-cardekho\Scripts\python.exe -m streamlit run app/Home.py
```

- **Landing Screen (`Overview`):** Project overview, key verified statistics, **Start Presentation →**, and **Explore Price Predictor**.
- **Modes:** Switch between **Presentation** (sequential `← Previous` / `Next →` + optional **Distraction-free view**) and **Explore** (direct chapter rail).
- **Currency Display & Exchange-Rate Governance (`src/cardekho/currency.py`):**
  - All user-facing prices, price distributions, brand/segment medians, monetary errors (`MAE`, `RMSE`), and live predictions are displayed in **EUR (`€`)** using the single centralized configuration (`eur_price = inr_price / 100.427`, **1 EUR = 100.427 INR**, European Central Bank (ECB) reference rate dated **4 December 2026**).
  - Underlying datasets, frozen model weights (`models/final_model.joblib`), internal `.predict()` calls, and deviation calculations remain strictly in native **INR**; conversion happens once at the presentation/reporting boundary, leaving `R²`, `MdAPE`, and `±15%` deviation percentages unchanged.
  - Displayed EUR values are converted estimates of historical Indian used-car listings (`selling_price` in INR) and do not represent native European used-car market prices.
- **Documentation:** See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for a complete walkthrough of prediction inputs, EUR conversion disclosures, validation messages, and market signal interpretation.

---

## 7. Deployment Readiness & Model Binary Strategy

Because `models/*` and `*.joblib` binaries are excluded in `.gitignore` (`models/final_model.joblib` is `4.99 MB`, while `models/model_selection_lock.json` and `models/final_model_metadata.json` are tracked in Git), deploying to **Streamlit Community Cloud** or another cloud host requires delivering the frozen model binary cleanly without retraining or committing credentials:

1. **Git-Tracked Static Assets Ready Out of the Box:**
   - `app/`, `.streamlit/config.toml`, `requirements.txt`, `configs/app_reference_schema.json`, `reports/*.csv`, `reports/figures/*.png`, `models/model_selection_lock.json`, and `models/final_model_metadata.json` are lightweight and repository-resident—meaning **Chapters 01–09 and 11 render immediately** with zero raw dataset dependency (`data/processed/*.csv` is not needed at runtime).
2. **Model Binary Delivery Options for Live Inference (Chapter 10):**
   - **Recommended (Release Artifact / External Storage + Startup Fetch or Mount):** Publish the exact Phase 07 `final_model.joblib` binary (`SHA-256: 9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39`) as a versioned GitHub Release asset or private object-storage blob downloaded during container startup/CI build to `models/final_model.joblib` (or pointed to via `CARDEKHO_MODEL_PATH`).
   - **Local Reproduction Option:** Re-run Phases 03–07 notebooks using the Kaggle dataset to regenerate `models/final_model.joblib` locally with the exact same locked specification (`P07-TUNED-XGB-T012`).
3. **Integrity Guard (`src/cardekho/app_data.py`):**
   - Every prediction verifies `final_model.joblib`, `final_model_metadata.json`, and `model_selection_lock.json` against their locked SHA-256 digests. If the `.joblib` binary is absent or fails hash verification, the UI degrades gracefully with clear diagnostics rather than crashing or falling back to an unverified model.
   - Note: Never commit `.env` secrets or credentials; configure Streamlit Cloud to use `app/Home.py` as the main file path and Python `3.10`.

---

## 8. Testing & Quality Verification

```powershell
.\.venv-cardekho\Scripts\python.exe -m pytest --cov=cardekho --cov-report=term-missing
.\.venv-cardekho\Scripts\python.exe -m ruff check src tests app
.\.venv-cardekho\Scripts\python.exe -m ruff format --check src tests app
uv pip check --python .\.venv-cardekho\Scripts\python.exe
.\.venv-cardekho\Scripts\python.exe -m pre_commit run --all-files
```

---

## 9. Dataset Provenance & Project Limitations

- **Source:** Kaggle `manishkr1754/cardekho-used-car-data` (Version 2, `15,411 × 14`, SHA-256 `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`).
- **Key Limitations:** The dataset omits city/state geography, physical inspection condition, accident/insurance history, service records, original purchase price, repeated VIN observations, and verified negotiated transaction prices; age and brand comparisons are strictly observational/associational, not causal.
