# Methodology — CarDekho Used-Car Price Intelligence

Authoritative reference: [`docs/MASTER_DEVELOPMENT_SPEC.md`](MASTER_DEVELOPMENT_SPEC.md)

---

## 1. Research Methodology & CRISP-DM Alignment

This project follows a rigorous, leakage-free **CRISP-DM** (Cross-Industry Standard Process for Data Mining) workflow adapted for reproducible machine learning engineering:

| CRISP-DM Stage | Project Phase(s) | Key Activities |
|---|---|---|
| Foundations & Tooling | Phase 00 | Reproducible Python 3.10.17 env, `src/cardekho` package, config, logging, QA gates |
| Business Understanding | Phase 01 | Define INR valuation target, depreciation/brand analytics, pricing intelligence goals |
| Data Understanding | Phase 01–02 | Dataset acquisition, schema documentation, EDA, anomaly/outlier profiling |
| Data Preparation | Phase 03–05 | Deterministic cleaning, 70/15/15 splitting, feature engineering, exploratory feature analysis |
| Modeling | Phase 06–07 | 7 regression baselines/models, raw vs. `log1p`, 5-fold CV, Optuna tuning, single test eval |
| Evaluation & Business Intelligence | Phase 07–08 | Original INR metrics (MAE, RMSE, R², MdAPE), SHAP, permutation importance, ablation, BI |
| Deployment | Phase 09 | Validated Streamlit application, persisted preprocessing+model artifact, user guide |

---

## 2. Data Splitting & Leakage Prevention

- **Partition Proportions:** **70%** Training / **15%** Validation / **15%** Test (`random_state=42`).
- **Stratification:** Price-quantile stratification (`n_price_quantiles=10`) may be applied to preserve target distribution across partitions after verifying adequate bin counts.
- **Cross-Validation:** **5-fold shuffled KFold** (`n_splits=5`, `shuffle=True`, `random_state=42`) executed strictly within the **70% training partition**.
- **Strict Test-Set Isolation:** The 15% test partition is held out and **never** used for feature selection, hyperparameter tuning, imputation fitting, scaling fitting, or model selection.
- **Final Refit Protocol:** Only after model selection is finalized on validation/CV results is the winning pipeline refitted on **Training + Validation (85%)** and evaluated **once** on the untouched **Test (15%)** set.

---

## 3. Preprocessing Strategy

- Implemented via `scikit-learn` `Pipeline` and `ColumnTransformer` so preprocessing and estimator steps are bound and persisted together.
- Model-specific preprocessing paths will be maintained where appropriate (e.g., scaling/encoding tailored to linear/SVR models vs. native or ordinal handling for tree/CatBoost/XGBoost models).
- All stateful transformers (imputers, scalers, encoders, target encoders if any) are fitted **exclusively** on training data or inside CV training folds.

---

## 4. Candidate Regression Models & Target Formulation

Because `selling_price` is a continuous numeric variable, **strictly regression methods** are used (no classification algorithms, confusion matrices, or class-balancing techniques such as SMOTE):

1. `DummyRegressor` (baseline)
2. `LinearRegression` (parametric linear baseline)
3. `DecisionTreeRegressor`
4. `RandomForestRegressor`
5. `SVR` (Support Vector Regression)
6. `XGBRegressor` (XGBoost)
7. `CatBoostRegressor` (CatBoost)

For each model family, we will systematically compare:
- **Raw target:** `selling_price`
- **Log-transformed target:** `log1p(selling_price)` with `expm1` inverse transformation back to INR prior to metric calculation.

---

## 5. Evaluation Metrics

All final evaluation metrics are computed on the **original INR scale**:

- **MAE** (Mean Absolute Error, INR) — interpretable average absolute pricing error.
- **RMSE** (Root Mean Squared Error, INR) — penalizes large valuation errors.
- **R²** (Coefficient of Determination) — variance explained relative to mean baseline.
- **MdAPE** (Median Absolute Percentage Error, %) — robust relative error metric resilient to extreme price outliers.

---

## 6. Feature Analysis & Explainability

- **Exploratory Feature Analysis (Training Split Only):** Correlation analysis, Mutual Information Regression (`mutual_info_regression`), `SelectKBest`, and exploratory PCA experiments (PCA is strictly experimental, not compulsory in the predictive pipeline).
- **Post-Training Explainability:** Permutation feature importance, SHAP (TreeSHAP/KernelSHAP as appropriate), and systematic feature ablation studies.

---

## 7. Business & Market Pricing Intelligence

- **Depreciation & Brand Resale Analysis:** Empirical and model-controlled analysis of resale value decay by vehicle age, mileage, and brand/segment.
- **Listing Intelligence:** Comparing listing asking price (`asking_price`) against model-estimated fair market value (`predicted_price`) to compute absolute/percentage spread and classify deal positioning (e.g., potential bargain / fair market / overpriced) with uncertainty/error context from validation residuals.
- **Exploratory Segmentation:** Unsupervised clustering explored in Phase 08 solely for market-segment insights, kept separate from supervised price prediction unless explicitly validated.
