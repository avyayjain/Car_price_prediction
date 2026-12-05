# Phase 08 SHAP & Permutation Explainability Report

## 1. Locked Artifact & Non-Test Data Governance
- **Model:** `P07-TUNED-XGB-T012` (`XGBRegressor` | `config_a_baseline` | `log1p`).
- **Artifact SHA-256 (`models/final_model.joblib`):** `9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39` (loaded read-only; unmodified).
- **SHAP Partition Scope:** Strictly non-test observations (`train.csv + validation.csv`, zero `test.csv` access).
- **Sample Sizes & Seed:** Background = `500` rows, Explanation = `1,000` rows (stratified across price quartiles and vehicle-age bands, `random_state=42`).
- **Explainer & Output Units:** `shap.TreeExplainer(feature_perturbation='interventional')` operating in **`log1p(selling_price) [INR log-space]`** (`base_value = 13.4081` log1p units, corresponding to `expm1(base_value) = 665,394.00 INR`).
- **Validation Checks:** Feature alignment (`167` transformed cols) = PASSED | Finiteness = PASSED | Max additivity residual `|base + sum(SHAP) - f(x)|` = `3.43e-05` log1p units (tolerance `1e-03`).
- **Interpretation Boundary:** Log-space SHAP values measure additive contributions to `log1p(selling_price)` (multiplicative factor `exp(SHAP)` on INR); they must **not** be read as additive INR amounts or causal effects.

## 2. Grouped Raw-Predictor SHAP Importance (Exact Additive Sum Across OHE Dummies)

| raw_predictor | n_transformed_columns | mean_abs_shap_log1p | mean_shap_log1p | std_shap_log1p | p95_abs_shap_log1p | median_exp_multiplier | output_scale | rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| max_power | 1 | 0.3043 | -0.0929 | 0.3759 | 0.8049 | 0.8272 | log1p(selling_price) [INR log-space] | 1 |
| vehicle_age | 1 | 0.2442 | 0.0150 | 0.3074 | 0.5879 | 1.1070 | log1p(selling_price) [INR log-space] | 2 |
| engine | 1 | 0.1158 | -0.0278 | 0.1428 | 0.2654 | 0.9768 | log1p(selling_price) [INR log-space] | 3 |
| km_driven | 1 | 0.0465 | 0.0012 | 0.0593 | 0.1250 | 0.9978 | log1p(selling_price) [INR log-space] | 4 |
| transmission_type | 2 | 0.0449 | -0.0117 | 0.0486 | 0.0923 | 0.9668 | log1p(selling_price) [INR log-space] | 5 |
| model | 120 | 0.0428 | -0.0086 | 0.0519 | 0.1058 | 0.9926 | log1p(selling_price) [INR log-space] | 6 |
| fuel_type | 5 | 0.0307 | -0.0025 | 0.0321 | 0.0465 | 0.9801 | log1p(selling_price) [INR log-space] | 7 |
| brand | 31 | 0.0231 | -0.0023 | 0.0423 | 0.0859 | 0.9914 | log1p(selling_price) [INR log-space] | 8 |
| seller_type | 3 | 0.0170 | 0.0013 | 0.0208 | 0.0403 | 1.0070 | log1p(selling_price) [INR log-space] | 9 |
| mileage | 1 | 0.0158 | 0.0013 | 0.0219 | 0.0383 | 1.0042 | log1p(selling_price) [INR log-space] | 10 |
| seats | 1 | 0.0094 | -0.0011 | 0.0148 | 0.0342 | 0.9953 | log1p(selling_price) [INR log-space] | 11 |

## 3. Top 15 Transformed Feature SHAP Importance

| feature | raw_predictor | mean_abs_shap_log1p | mean_shap_log1p | std_shap_log1p | median_exp_multiplier | output_scale | rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| max_power | max_power | 0.3043 | -0.0929 | 0.3759 | 0.8272 | log1p(selling_price) [INR log-space] | 1 |
| vehicle_age | vehicle_age | 0.2442 | 0.0150 | 0.3074 | 1.1070 | log1p(selling_price) [INR log-space] | 2 |
| engine | engine | 0.1158 | -0.0278 | 0.1428 | 0.9768 | log1p(selling_price) [INR log-space] | 3 |
| km_driven | km_driven | 0.0465 | 0.0012 | 0.0593 | 0.9978 | log1p(selling_price) [INR log-space] | 4 |
| transmission_type_Automatic | transmission_type | 0.0386 | -0.0101 | 0.0420 | 0.9713 | log1p(selling_price) [INR log-space] | 5 |
| fuel_type_Petrol | fuel_type | 0.0159 | -0.0008 | 0.0165 | 0.9901 | log1p(selling_price) [INR log-space] | 6 |
| mileage | mileage | 0.0158 | 0.0013 | 0.0219 | 1.0042 | log1p(selling_price) [INR log-space] | 7 |
| fuel_type_Diesel | fuel_type | 0.0155 | -0.0013 | 0.0168 | 0.9914 | log1p(selling_price) [INR log-space] | 8 |
| seller_type_Dealer | seller_type | 0.0115 | 0.0008 | 0.0144 | 1.0047 | log1p(selling_price) [INR log-space] | 9 |
| seats | seats | 0.0094 | -0.0011 | 0.0148 | 0.9953 | log1p(selling_price) [INR log-space] | 10 |
| brand_Toyota | brand | 0.0078 | -0.0018 | 0.0176 | 0.9955 | log1p(selling_price) [INR log-space] | 11 |
| transmission_type_Manual | transmission_type | 0.0062 | -0.0016 | 0.0068 | 0.9955 | log1p(selling_price) [INR log-space] | 12 |
| seller_type_Individual | seller_type | 0.0057 | 0.0005 | 0.0069 | 1.0023 | log1p(selling_price) [INR log-space] | 13 |
| model_Creta | model | 0.0048 | -0.0003 | 0.0165 | 0.9975 | log1p(selling_price) [INR log-space] | 14 |
| model_Alto | model | 0.0046 | -0.0028 | 0.0158 | 1.0009 | log1p(selling_price) [INR log-space] | 15 |

## 4. Interaction Exploration (Heuristic Conditional Dependence)
- Exact `shap_interaction_values` across `167 × 167` features and `1,461` depth-7 XGBoost trees scales quadratically and was computationally prohibitive on CPU; pairwise interactions were evaluated via SHAP `approximate_interactions` and conditional regime splits below.

| primary_feature | strongest_interacting_feature | primary_mean_abs_shap_log1p | spearman_corr_shap_vs_partner | mean_shap_partner_low | mean_shap_partner_high | abs_regime_shift_log1p | primary_median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| max_power | vehicle_age | 0.3043 | 0.0025 | -0.1014 | -0.0785 | 0.0229 | 87.4000 |
| vehicle_age | engine | 0.2442 | -0.0261 | 0.0233 | 0.0060 | 0.0174 | 6.0000 |
| engine | vehicle_age | 0.1158 | 0.0371 | -0.0348 | -0.0160 | 0.0189 | 1248.0000 |
| km_driven | engine | 0.0465 | -0.2708 | 0.0119 | -0.0104 | 0.0224 | 49877.0000 |

## 5. Representative Local Explanations Across Price Bands & Vehicle Ages

- **Budget Older Vehicle** (`Volkswagen Polo`, age `10`y, `64,845` km): Actual = `275,000.00 INR`, Predicted = `282,388.75 INR` | Top drivers: `vehicle_age` (-0.399 log1p), `max_power` (-0.254 log1p), `engine` (-0.100 log1p).
- **Mid-Market Balanced** (`Hyundai Grand`, age `5`y, `38,861` km): Actual = `583,000.00 INR`, Predicted = `483,389.53 INR` | Top drivers: `max_power` (-0.338 log1p), `engine` (-0.180 log1p), `vehicle_age` (+0.139 log1p).
- **Recent Low-Age Car** (`Honda Amaze`, age `2`y, `11,000` km): Actual = `835,000.00 INR`, Predicted = `784,242.94 INR` | Top drivers: `vehicle_age` (+0.344 log1p), `max_power` (-0.165 log1p), `engine` (-0.132 log1p).
- **Premium / Luxury Band** (`Hyundai Creta`, age `3`y, `50,000` km): Actual = `1,200,000.00 INR`, Predicted = `1,230,264.25 INR` | Top drivers: `vehicle_age` (+0.373 log1p), `model` (+0.120 log1p), `max_power` (+0.076 log1p).

## 6. Diagnostic Validation Permutation Importance (Train-Only Clone)
- **Method Note:** Evaluated a diagnostic clone with the locked `P07-TUNED-XGB-T012` configuration fitted **strictly on `train.csv` (`10,670` rows)** and permuted on **`validation.csv` (`2,287` rows)** using `neg_mean_absolute_error` (`n_repeats=10`, `random_state=42`). This diagnostic model is separate from `models/final_model.joblib`.
- **Original Validation MAE:** `97,431.17 INR`.

| rank | feature | original_val_mae_inr | permuted_val_mae_inr | mae_increase_mean_inr | mae_increase_std_inr | mae_increase_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | max_power | 97431.17 | 381223.35 | 283792.18 | 5847.48 | 291.27 |
| 2 | vehicle_age | 97431.17 | 266260.48 | 168829.31 | 5341.11 | 173.28 |
| 3 | engine | 97431.17 | 172138.18 | 74707.01 | 2182.29 | 76.68 |
| 4 | transmission_type | 97431.17 | 122726.78 | 25295.61 | 1678.32 | 25.96 |
| 5 | km_driven | 97431.17 | 121766.81 | 24335.64 | 2815.87 | 24.98 |
| 6 | model | 97431.17 | 117748.58 | 20317.41 | 1029.05 | 20.85 |
| 7 | brand | 97431.17 | 114220.28 | 16789.11 | 928.33 | 17.23 |
| 8 | fuel_type | 97431.17 | 104368.84 | 6937.67 | 526.73 | 7.12 |
| 9 | mileage | 97431.17 | 103389.54 | 5958.37 | 547.94 | 6.12 |
| 10 | seller_type | 97431.17 | 99596.27 | 2165.10 | 421.39 | 2.22 |
| 11 | seats | 97431.17 | 99579.19 | 2148.02 | 349.90 | 2.20 |

## 7. Generated Visualizations
- `reports/figures/shap_summary_beeswarm.png`
- `reports/figures/shap_summary_bar.png`
- `reports/figures/shap_dependence_top_features.png`
- `reports/figures/shap_local_waterfall_examples.png`
- `reports/figures/permutation_importance.png`
