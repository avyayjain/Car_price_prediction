# Phase 08 Integrated Explainability, Clustering & Business Intelligence Report

## 1. Executive Summary
- Audited final model `P07-TUNED-XGB-T012` (`XGBRegressor` | `config_a_baseline` | `log1p`, `167` fitted features, SHA-256 `9fe7c8b07865...`) strictly on non-test data (`train.csv = 10,670`, `validation.csv = 2,287`, combined `12,957` observations; `test.csv` never accessed).
- **Key Takeaway:** Model predictions are anchored overwhelmingly by engine output (`max_power`), vehicle age (`vehicle_age`), vehicle identity (`model`/`brand`), and displacement (`engine`), while unsupervised spec clustering (`MiniBatchKMeans` `k=3`) reveals distinct segments spanning `5.0L`–`17.5L` INR without ever seeing target price.

## 2. Model Explanation Findings (SHAP)
- Evaluated `shap.TreeExplainer` (`feature_perturbation='interventional'`, `500` background, `1,000` stratified explanation observations, `random_state=42`) in `log1p(selling_price) [INR log-space]` (max additivity residual `3.43e-05`).
- Top additive raw predictor groups (mean |SHAP| log1p): `max_power` (`0.3043`), `vehicle_age` (`0.2442`), `engine` (`0.1158`), `km_driven` (`0.0465`), `transmission_type` (`0.0449`).

## 3. Most Influential Predictors (SHAP + Diagnostic Permutation)
- Top 5 validation permutation features (train-only clone, `n_repeats=10`, baseline val MAE `97,431.17 INR`):

| rank | feature | mae_increase_mean_inr | mae_increase_std_inr | mae_increase_pct |
| --- | --- | --- | --- | --- |
| 1 | max_power | 283792.18 | 5847.48 | 291.27 |
| 2 | vehicle_age | 168829.31 | 5341.11 | 173.28 |
| 3 | engine | 74707.01 | 2182.29 | 76.68 |
| 4 | transmission_type | 25295.61 | 1678.32 | 25.96 |
| 5 | km_driven | 24335.64 | 2815.87 | 24.98 |

## 4. Feature Ablation Findings
- Removing **`usage`** (`vehicle_age, km_driven, mileage`) caused the largest validation MAE increase (`+55,136.28 INR`, `+56.59%`), demonstrating non-redundant predictive signal despite cross-group collinearity (`brand`/`model` vs `engine`/`max_power`).

## 5. Market Cluster Profiles
- Selected `MiniBatchKMeans` on `numeric_plus_compact_cat_no_model` (`k = 3`, Silhouette `0.4703`, ARI stability `0.5824`, `selling_price` strictly excluded from inputs):

| cluster_id | descriptive_segment_label | n_vehicles | share_pct | median_vehicle_age | median_km_driven | median_max_power | post_hoc_median_selling_price_inr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Mid-Spec, Mid-Age (Petrol, Manual) | 10209 | 78.8 | 5.0 | 48000.0 | 82.0 | 500000.0 |
| 2 | Higher-Output / Larger-Engine, Older / Higher-Mileage (Diesel, Manual) | 1527 | 11.8 | 6.0 | 70765.0 | 140.0 | 950000.0 |
| 1 | Higher-Output / Larger-Engine, Mid-Age (Diesel, Automatic) | 1221 | 9.4 | 7.0 | 51000.0 | 184.0 | 1750000.0 |

## 6. Age-Related Price Patterns (Cross-Sectional)
- Non-test age-price association (`n = 12,957`): Spearman `rho = -0.4809`, Pearson `r = -0.2414` (`p < 1e-100`), with consistent monotonic decline across `0-2 yrs`, `3-5 yrs`, `6-10 yrs`, and `11+ yrs` cohorts as well as fixed-spec counterfactual predictions.
- Explicitly interpreted as cross-sectional age-price variation rather than causal longitudinal vehicle depreciation.

## 7. Adjusted Brand Comparisons
- Among `17` high-support brands (`n >= 30`), `11` qualified for valid within-brand `(brand, model)` matched-spec comparison (`±30%` engine / `±35%` power), while niche/luxury brands lacking common overlap and `< 30`-count brands were retained as strictly observational summaries.

## 8. Model-Estimated Pricing Signals
- Across `12,957` strictly out-of-sample listings (`10,670` train OOF + `2,287` validation diagnostic): `near_reference` = `9,084` (`70.1%`), `below_reference` = `1,682` (`13.0%`), `above_reference` = `2,191` (`16.9%`).

## 9. Business Implications
- **Deal Screening (Phase 09 Streamlit):** Surface model-estimated percentage deviation (`±15%` reference band) alongside listing age-band error uncertainty (median `|pct_deviation|` spans `7.2%`–`16.8%` across age bands) so buyers treat `below_reference` flags as inspection leads rather than guaranteed bargains.
- **Segment-Aware Inventory Pricing:** Unsupervised clusters separate budget compact manual hatchbacks, older mid-spec diesel/SUVs, and newer higher-output automatics cleanly using technical specs alone.

## 10. Limitations & Risks
- Unobserved confounders: physical condition, accident/insurance claims, service history, trim edition, and city/state geography are absent from the dataset.
- Log-space SHAP additivity (`log1p(selling_price)`) is exact in log units; converting individual feature attributions directly to INR is non-additive due to `expm1` curvature.
- `models/model_selection_lock.json` and `models/final_model_metadata.json` are explicitly tracked in Git via `.gitignore` negation exceptions while `.joblib`, `.pkl`, and other serialized model binaries remain ignored under `models/*`.

## 11. Recommendations (Grounded in Findings)
1. **Expose `vehicle_age`, `max_power`, `km_driven`, `engine`, `brand`, `model`, and `transmission_type` prominently in the Phase 09 buyer deal-assessment UI**, matching top SHAP, permutation, and ablation rankings.
2. **Display age-band and price-tier uncertainty margins around point predictions** because out-of-sample `pct_deviation` dispersion widens in older (`11+ yrs`) and extreme luxury tiers.
3. **Maintain explicit bootstrap 95% CI vs prediction-quartile distinctions** when communicating reference cohort age expectations in customer-facing reporting.

## 12. Further Research Opportunities
- Collect regional city, trim variant, and inspection/service-history attributes to narrow the `±15%` unobserved condition band.
- Track VIN-level longitudinal repeat listings before fitting any true depreciation curve.
- **Reproducibility Snapshot:** Seed=`42`, Final Model SHA-256=`9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39`, Lock SHA-256=`7f7c580801d1055d9b811c40f09115797e935b0df7295d5590cb7a7b82b40d61`, Metadata SHA-256=`4d10be0bda852967cc8398c31e55c7bc32fb6c30fb6af7eb8ec2a113bec98611`, Versions=`{'python': '3.10.17', 'pandas': '2.2.3', 'numpy': '2.0.2', 'scikit_learn': '1.6.1', 'xgboost': '2.1.4', 'catboost': '1.2.10', 'optuna': '4.1.0', 'joblib': '1.4.2'}`.
