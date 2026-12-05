# Phase 07 Final Test Evaluation Report

## 1. Single-Use Test Protocol & Integrity Audit
- **Locked Model:** `P07-TUNED-XGB-T012` (`XGBRegressor` | `config_a_baseline` | `log1p`).
- **Combined Refit Rows (`train + validation`):** `12,957` verified unique `record_id` observations (refit time: `4.17s`).
- **Test Dataset SHA-256:** `0768be6ed361309d9f421acc50b5d7dbd7802e39ade9e4dbf1a89d3dd8dd9b10` (verified against approved Phase 04 baseline prior to single-pass prediction).
- **Joblib Serialization Verification:** Reloaded `models/final_model.joblib` produces identical test predictions (max abs diff = `0.000e+00` INR).
- **Zero Post-Test Modification Guarantee:** No parameters, preprocessing rules, or thresholds were altered after inspecting test metrics.

## 2. Training Cross-Validation Metrics (`train.csv` Only)

| experiment_id | partition | cv_mae_mean_inr | cv_mae_std_inr | cv_rmse_mean_inr | cv_r2_mean | cv_mdape_mean_pct |
| --- | --- | --- | --- | --- | --- | --- |
| P07-TUNED-XGB-T012 | train_5fold_cv (10,670 rows) | 95,614.06 | 1,126.00 | 243,286.71 | 0.9186 | 9.5005 |

## 3. Validation Holdout Metrics (`validation.csv` Only)

| experiment_id | partition | val_mae_inr | val_rmse_inr | val_r2 | val_mdape_pct | negative_preds | min_pred_inr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P07-TUNED-XGB-T012 | validation_holdout (2,287 rows) | 97,431.17 | 638,098.87 | 0.6826 | 9.4559 | 0 | 59,812.36 |

## 4. Final Test Evaluation Metrics (`test.csv`, Single Evaluation)

| experiment_id | partition | test_mae_inr | test_rmse_inr | test_r2 | test_mdape_pct | negative_preds | min_pred_inr | max_pred_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P07-TUNED-XGB-T012 | test_holdout (2,287 rows, single-use) | 90,195.75 | 177,981.96 | 0.9493 | 9.5420 | 0 | 85,682.09 | 8,489,623.00 |

## 5. Test Set Observational Segment Error Diagnostics
_Descriptive error breakdown across market segments; no causal or longitudinal depreciation claims are implied._

### By Selling Price Quartile
| price_quartile | n_cars | median_actual_inr | mae_inr | mdape_pct |
| --- | --- | --- | --- | --- |
| Q1 Budget | 574 | 290,000.00 | 45,473.96 | 13.2964 |
| Q2 Lower-Mid | 570 | 475,000.00 | 56,413.72 | 9.6888 |
| Q3 Upper-Mid | 571 | 665,000.00 | 66,245.02 | 7.9992 |
| Q4 Premium | 572 | 1,200,000.00 | 192,646.69 | 8.9756 |

### By Vehicle Age Bucket
| age_bucket | n_cars | mae_inr | mdape_pct |
| --- | --- | --- | --- |
| 0-2 yrs | 215 | 92,666.00 | 6.9713 |
| 3-5 yrs | 928 | 81,669.34 | 7.5823 |
| 6-10 yrs | 948 | 101,215.65 | 12.1175 |
| 11+ yrs | 196 | 74,555.67 | 16.4699 |

### By Fuel Type
| fuel_type | n_cars | mae_inr | mdape_pct |
| --- | --- | --- | --- |
| Petrol | 1122 | 63,190.52 | 8.7027 |
| Diesel | 1121 | 119,587.58 | 10.3996 |
| CNG | 37 | 27,994.04 | 5.4622 |
| LPG | 7 | 40,639.03 | 16.2059 |

## 6. Transparency & Post-Processing Note
- Negative prediction count on `test.csv`: `0` (minimum predicted price: `85,682.09` INR; maximum: `8,489,623.00` INR).
- All predictions were audited raw after `expm1` inverse transformation with zero silent clamping.

## 7. Referenced Diagnostic Visualizations
- `reports/figures/phase07_test_actual_vs_predicted.png`
- `reports/figures/phase07_test_residual_analysis.png`
