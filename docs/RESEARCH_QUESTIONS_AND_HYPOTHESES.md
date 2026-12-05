# Research Questions and Hypotheses — CarDekho Used-Car Price Intelligence

Authoritative specification: [`docs/MASTER_DEVELOPMENT_SPEC.md`](MASTER_DEVELOPMENT_SPEC.md)

---

## 1. Research Questions (6 Core Questions)

- **RQ1 (Predictive Accuracy & Target Formulation):**
  How accurately can supervised regression models predict used-car `selling_price` (in INR) from vehicle specifications, age, usage, and seller attributes, and does modeling `log1p(selling_price)` improve generalization over raw `selling_price` when evaluated on the original INR scale?
- **RQ2 (Model Family Comparison):**
  Among linear (`LinearRegression`), margin-based (`SVR`), single-tree (`DecisionTreeRegressor`), bagging (`RandomForestRegressor`), and gradient-boosted (`XGBRegressor`, `CatBoostRegressor`) regressors—benchmarked against `DummyRegressor`—which model family achieves the best validation MAE, RMSE, R², and MdAPE?
- **RQ3 (Age-Related Depreciation Patterns):**
  How does `selling_price` depreciate as `vehicle_age` increases, and does the depreciation trajectory differ across fuel types (`Petrol`, `Diesel`, `CNG`, `LPG`, `Electric`) and transmission types (`Manual`, `Automatic`)?
- **RQ4 (Brand Resale Retention Differences):**
  To what extent do vehicle `brand` and segment account for resale price differences after controlling for `vehicle_age`, `km_driven`, `engine`, and `max_power`?
- **RQ5 (Key Price Drivers & Feature Selection Impact):**
  Which vehicle and listing attributes contribute most strongly to price predictions (assessed via permutation importance, SHAP, Mutual Information, and feature ablation), and do dimensionality reduction / feature selection experiments (`PCA`, `SelectKBest`) help or degrade predictive accuracy?
- **RQ6 (Market Pricing Intelligence):**
  How reliably can model-predicted fair market values and residual error bands identify listings that are underpriced, fairly priced, or overpriced relative to a seller's asking price?

---

## 2. Testable Research Hypotheses

- **H1 (`log1p` Target Transformation):**
  Because `selling_price` in INR is strongly right-skewed, training regression models on `log1p(selling_price)` and inverting predictions via `expm1` will reduce sensitivity to luxury-vehicle price outliers and yield lower validation **RMSE** and **MdAPE** on the original INR scale compared with training directly on raw `selling_price` (especially for linear and distance-based models).
- **H2 (Tree Ensembles & Gradient Boosting Dominance):**
  Non-linear gradient-boosted ensembles (`CatBoostRegressor` and `XGBRegressor`) will outperform `DummyRegressor`, `LinearRegression`, `DecisionTreeRegressor`, and `SVR` on validation RMSE, MAE, R², and MdAPE due to strong non-linear interactions between `vehicle_age`, `max_power`, `engine`, `brand`, and `transmission_type`.
- **H3 (Non-Linear Age Depreciation):**
  Resale value exhibits a steep, non-linear early-year depreciation curve (`vehicle_age` 0–5 years) followed by flatter absolute depreciation in older vehicles, with `Automatic` and premium brands showing different percentage retention curves than entry-level `Manual` vehicles.
- **H4 (Independent Brand Equity Effect):**
  `brand` retains statistically and practically meaningful predictive power (positive SHAP and permutation importance) even after controlling for mechanical specifications (`engine`, `max_power`, `mileage`, `seats`) and usage (`vehicle_age`, `km_driven`).
- **H5 (Technical Capacity vs. Usage Trade-off):**
  Powertrain capacity (`max_power`, `engine`) combined with `vehicle_age`, `brand`, and `transmission_type` will rank ahead of `seats` and `seller_type` in global feature importance and SHAP attribution.
- **H6 (Pricing Intelligence Utility):**
  Comparing a listing's asking price against the tuned model's point estimate and residual-based tolerance band provides actionable pricing spread diagnostics ($\Delta\text{INR}$ and $\Delta\%$), subject to wider absolute uncertainty in high-price luxury segments.

---

## 3. Mapping to Evaluation Objectives

| Research Question | Analytical Method | Primary Validation Criteria | Target Phase(s) |
|---|---|---|---|
| RQ1, RQ2 | 7 regression models (raw vs. `log1p`) | Validation MAE, RMSE, R², MdAPE (INR scale); single untouched test evaluation | Phase 06–07 |
| RQ3, RQ4 | Stratified EDA, partial dependence / SHAP, brand-age residual analysis | Empirical depreciation curves, brand-level controlled comparisons | Phase 02, 08 |
| RQ5 | MI, SelectKBest, PCA experiments, Permutation Importance, SHAP, Ablation | Feature rankings, ablation delta on validation metrics | Phase 05, 08 |
| RQ6 | Predicted fair value vs. input asking price spread + residual intervals | Calibration of deal bands, Streamlit interactive pricing diagnostics | Phase 08–09 |
