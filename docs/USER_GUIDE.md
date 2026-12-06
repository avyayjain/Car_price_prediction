# User Guide — CarDekho Used-Car Price Intelligence

**Application Entrypoint:** [`app/Home.py`](../app/Home.py)
**Locked Inference Model:** `P07-TUNED-XGB-T012` (`XGBRegressor` · `config_a_baseline` · `log1p` target transform)

---

## 1. Launching the Streamlit Web Application

From the repository root using the project's isolated **Python 3.10.17** environment (`.venv-cardekho`):

```powershell
.\.venv-cardekho\Scripts\python.exe -m streamlit run app/Home.py
```

By default, Streamlit opens at `http://localhost:8501`. You can also jump directly to any chapter with `?chapter=0` through `?chapter=11` (for example, `?chapter=10` opens **Live Price Prediction**).

---

## 2. Navigating the Presentation (Presentation vs. Explore Mode)

The application is designed as a guided 11-chapter storytelling walkthrough inspired by interactive ML project narratives:

- **Landing Screen (`Overview`):** Introduces the project, verified headline metrics, chapter map, and two direct actions: **Start Presentation →** (Chapter 01) and **Explore Price Predictor** (Chapter 10).
- **Presentation Mode (Linear Storytelling):** Use the bottom **← Previous** / **Next →** buttons and progress bar to step sequentially from **Chapter 01 (Business Problem)** through **Chapter 11 (Conclusions & Limitations)**.
- **Explore Mode:** Switch **Navigation Mode** to **Explore** in the sidebar to jump directly to any chapter.
- **Distraction-Free Presentation View:** Enable **Distraction-free view** in the sidebar to hide the sidebar during academic presentations or live demos; click **Exit Focus View** in the top bar to restore it.

---

## 3. Single-Vehicle Price Estimation (Chapter 10)

### Step-by-Step Workflow
1. **Select Brand & Model (Dependent Dropdown):** Pick a canonical manufacturer (`31` supported brands). Changing `Brand` automatically filters `Model` options (`120` dataset models) and resets incompatible combinations.
2. **Optional Quick Presets / Typical Specs:** Click one of the three preset profiles (`Maruti Swift`, `Hyundai Creta`, `BMW 3 Series`) or click **Fill Typical Specs** to load non-test median specifications for the selected model.
3. **Enter Vehicle Details (11 Approved Predictors):**
   - `vehicle_age` (whole years, `>= 0`)
   - `km_driven` (whole kilometres, `>= 0`)
   - `seller_type` (`Dealer`, `Individual`, `Trustmark Dealer`)
   - `fuel_type` (`Petrol`, `Diesel`, `CNG`, `LPG`, `Electric`)
   - `transmission_type` (`Manual`, `Automatic`)
   - `mileage` (`km/l` or `km/kg`, `> 0`)
   - `engine` (cc displacement, `> 0`)
   - `max_power` (BHP, `> 0`)
   - `seats` (`2, 4, 5, 6, 7, 8, 9`)
4. **Optional Seller Asking Price Check:** Tick **Compare with a seller's asking price** and enter an **EUR (`€`)** asking price (default `€5,000`) to compute the Phase 08 model-estimated deviation signal.
5. **Click `Estimate Selling Price (EUR)`** or **`Reset Inputs`** to return to defaults. Optionally download the valuation summary (`cardekho_valuation_eur.json`).

### How Prediction Works Under the Hood & Currency Conversion
All inputs are validated by [`src/cardekho/app_validation.py`](../src/cardekho/app_validation.py) and passed as an exact 11-column DataFrame to `models/final_model.joblib`'s `.predict()` method (`TransformedTargetRegressor` + `config_a_baseline` `ColumnTransformer` + tuned `XGBRegressor`). Internally, the frozen model outputs predictions in native **Indian Rupees (INR)** and optional user-entered EUR asking prices are converted to INR strictly for consistent comparison. At the presentation boundary, [`src/cardekho/currency.py`](../src/cardekho/currency.py) converts outputs once to **Euros (`EUR` / `€`)** via `eur_price = inr_price / 100.427` (**`1 EUR = 100.427 INR`**, European Central Bank (ECB) reference rate dated **4 December 2026**). Displayed EUR values represent converted estimates of historical Indian used-car listings, not native European used-car market prices.

---

## 4. Market Pricing Intelligence (`±15%` Reference Band)

In **Chapter 09** and optional **Chapter 10** comparisons, asking prices are evaluated with the documented currency-invariant Phase 08 formula:

$$\text{pct\_deviation} = \frac{\text{asking\_price} - \text{predicted\_price}}{\text{predicted\_price}} \times 100$$

- **`below_reference` (`< -15%`):** Asking price sits more than 15% below the model's point estimate. Treat as an **inspection lead**, not a guaranteed bargain—lower prices frequently reflect unobserved damage or high wear.
- **`near_reference` (`[-15%, +15%]`):** Aligned within the benchmark reference tolerance (`70.11%` of out-of-sample non-test listings fell here).
- **`above_reference` (`> +15%`):** Asking price exceeds the model point estimate by more than 15%.

---

## 5. Interpreting Explainability, Clustering & Resale Chapters

- **SHAP Attributions (Chapter 08):** Computed in **`log1p(selling_price)` log-space** (additive in log units, multiplicative $\exp(\text{SHAP})$ on underlying price scale). Because log-space differences are scale-invariant, feature importance rankings (`max_power`, `vehicle_age`, `engine`, `km_driven`, `transmission_type`) remain identical under uniform EUR conversion; local waterfall base/prediction annotations are displayed in EUR (`€`) using the central ECB rate.
- **Unsupervised Clustering (Chapter 09):** `MiniBatchKMeans` (`k=3`) grouped `12,957` non-test cars purely on technical specs (`selling_price` excluded), separating budget manuals (`€4.98k` converted post-hoc median), diesel utility vehicles (`€9.46k`), and luxury automatics (`€17.43k`).
- **Age & Brand Comparisons (Chapter 09):** Age curves reflect **cross-sectional** snapshot differences across listing cohorts (not longitudinal tracking of the same VIN). Brand comparisons separate `11` mainstream brands with valid `(brand, model)` spec overlap from `6` observational luxury brands and `14` low-support brands (`n < 30`). All tables, interactive charts, and downloadable EUR CSVs convert monetary columns once at display/export time.

---

## 6. Input Constraints, Artifact Verification & Limitations

- **Hard Validation Errors (Prediction Blocked):** Missing predictors, non-numeric or `NaN`/`Inf` inputs, negative `vehicle_age` or `km_driven`, non-positive `mileage`/`engine`/`max_power`, invalid seat counts, or mismatched `(brand, model)` selections.
- **Transparent Warnings (Allowed with Caution):** Values outside the `1st–99th` percentile or min–max training range, `vehicle_age == 0` with `> 10,000` km (`DQ-04`), and `fuel_type == 'Electric'` (dataset contains only 4 `Electric`-labeled `Toyota Camry` `2,494` cc hybrids, `DQ-06`).
- **Model Artifact Integrity:** On startup, [`src/cardekho/model_artifact_bootstrap.py`](../src/cardekho/model_artifact_bootstrap.py) and [`src/cardekho/app_data.py`](../src/cardekho/app_data.py) verify SHA-256 checksums across all four approved models (`models/final_model.joblib` and `models/comparison/{svr_rbf,random_forest,catboost}.joblib`) as well as `models/final_model_metadata.json`, `models/model_selection_lock.json`, and `models/comparison/*_metadata.json`. Locally, valid `models/` binaries load directly with zero network calls or Hugging Face secrets. If any binary is missing or fails SHA-256 verification, Chapters 01–09 and 11 remain browsable while Chapter 10 disables live inference and displays clear setup guidance.
- **Test Dataset Governance (Phase 09):** During Phase 09, the test dataset was not loaded into a DataFrame, analysed, used for inference, training, feature selection, or application decisions. The file was read only for a SHA-256 integrity verification to confirm that its contents remained unchanged.
- **Dataset Scope Limitations:** CarDekho listings omit city/state geography, physical inspection condition, accident/insurance history, service records, original ex-showroom prices, and verified negotiated transaction prices.

---

## 7. Streamlit Community Cloud Deployment & Private Hugging Face Hosting

For hosted deployments (where `.joblib` binaries and `data/` CSVs are gitignored), [`src/cardekho/model_artifact_bootstrap.py`](../src/cardekho/model_artifact_bootstrap.py) downloads the four frozen/comparison binaries once into a persistent cache (`~/.cache/cardekho/models/`, overrideable via `CARDEKHO_MODEL_CACHE_DIR`), verifies every file's SHA-256 digest before reuse or promotion, and never retrains models or accesses `test.csv`.

1. **Streamlit Cloud App Settings:**
   - **Repository:** `avyayjain/Car_price_prediction` (`master`)
   - **Main file path:** `app/Home.py`
   - **Python version:** `3.10` (`requirements.txt` pins `huggingface-hub==2.6.0` and all compatible runtime dependencies; no raw/processed datasets are required at runtime)
2. **Private Hugging Face Repository Files (`AvyayJain/cardekho-price-intelligence` root):**
   - `final_model.joblib` (`SHA-256: 9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39`)
   - `svr_rbf.joblib` (`SHA-256: 3d03315129d0db37e73c1b2c83033c81e47523b73073ebe1efe63e549c256df5`)
   - `random_forest.joblib` (`SHA-256: cca916621391c79f4b2f528ab0d6ccda46b6369300920ed22b25bff981bc3fc7`)
   - `catboost.joblib` (`SHA-256: bbc0c5839aa4a93dbe4641f3442d72ea70d83b2c187662e476a72cfbd27107b0`)
3. **Credential Configuration & Precedence (Cloud vs. Local Development):**
   - **Precedence Order:** `st.secrets` (Streamlit Community Cloud) -> process environment variables -> local project-root `.env` (loaded CWD-independently via `load_project_dotenv()` with `override=False`).
   - **Streamlit Community Cloud (`st.secrets` TOML):**
     ```toml
     HF_TOKEN = "hf_your_read_token_here"
     HF_REPO_ID = "AvyayJain/cardekho-price-intelligence"
     # Optional: defaults to "main"
     # HF_REVISION = "main"
     ```
   - **Local Development (`.env`):** Copy [`.env.example`](../.env.example) to `.env` in the repository root and set your read-only token when testing remote cache bootstrap (no `.env` or secrets are required when valid `models/` binaries exist locally):
     ```env
     HF_TOKEN=hf_your_actual_token
     HF_REPO_ID=AvyayJain/cardekho-price-intelligence
     ```
   - **Security Warning:** `.env` is excluded by `.gitignore`. **Never** commit real Hugging Face tokens, `.env`, or `.streamlit/secrets.toml` to Git, logs, or documentation.
