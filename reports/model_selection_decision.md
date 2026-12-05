# Phase 06 Validation Model Comparison & Provisional Selection Decision

## 1. Validation Evaluation Protocol
- **Validation source:** `data/processed/validation.csv` (`2,287` rows × `18` columns; SHA-256 `38fd7262ef46d0e7bdf4100245cf41d71fc9b840aa1093986127b44649a189f3`).
- **Strict leakage discipline:** All shortlisted models were fitted exclusively on `data/processed/train.csv` (`10,670` rows) before single-pass evaluation on `validation.csv`.
- **Test set isolation:** `data/processed/test.csv` was **not read, loaded, or inspected**. This selection is **provisional** pending Phase 07 Optuna tuning and final single-use test verification.

## 2. Shortlisted Validation Comparison Table

| experiment_id | model_family | preprocessing_mode | target_transform | cv_mae_mean | val_mae | mae_gap_val_minus_cv | mae_rel_gap_pct | cv_rmse_mean | val_rmse | val_r2 | val_mdape | val_negative_pred_count | train_fit_time_sec | selection_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P06-25-XGB-BASE-LOG1P | XGBRegressor | config_a_baseline | log1p | 98,998.52 | 100,071.25 | 1,072.73 | 1.0836 | 265,426.10 | 643,997.26 | 0.6767 | 9.7688 | 0 | 0.7954 | provisional_champion |
| P06-26-XGB-RARE-LOG1P | XGBRegressor | config_f_rare_grouped_ohe | log1p | 98,888.54 | 100,699.80 | 1,811.26 | 1.8316 | 257,582.18 | 620,258.84 | 0.7001 | 9.7752 | 0 | 0.6395 | shortlisted_competitor |
| P06-14-SVR-ROBUST-LOG1P | SVR | config_c_robust | log1p | 99,009.78 | 102,138.92 | 3,129.14 | 3.1604 | 302,181.65 | 806,281.12 | 0.4932 | 9.5656 | 0 | 8.7799 | shortlisted_competitor |
| P06-20-RF-BASE-LOG1P | RandomForestRegressor | config_a_baseline | log1p | 103,377.16 | 105,352.97 | 1,975.82 | 1.9113 | 287,674.94 | 586,548.02 | 0.7318 | 9.5775 | 0 | 2.6083 | shortlisted_competitor |
| P06-31-CAT-NATIVE-LOG1P | CatBoostRegressor | native_catboost_base | log1p | 105,582.20 | 109,934.16 | 4,351.96 | 4.1219 | 275,533.25 | 612,736.55 | 0.7073 | 10.01 | 0 | 8.2319 | shortlisted_competitor |
| P06-07-LINEAR-CLIPSTD-LOG1P | LinearRegression | config_g_clipped_standard | log1p | 113,276.95 | 121,634.68 | 8,357.73 | 7.3781 | 319,704.97 | 794,406.55 | 0.5080 | 10.72 | 0 | 0.1390 | shortlisted_competitor |
| P06-16-DT-BASE-RAW | DecisionTreeRegressor | config_a_baseline | raw | 122,345.65 | 122,376.50 | 30.85 | 0.0252 | 337,187.56 | 616,401.98 | 0.7038 | 10.86 | 0 | 0.0989 | shortlisted_competitor |
| P06-01-DUMMY-MEDIAN-RAW | DummyRegressor | config_a_baseline | raw | 400,524.00 | 409,304.98 | 8,780.98 | 2.1924 | 882,400.24 | 1,154,276.26 | -0.0386 | 36.78 | 0 | 0.0325 | baseline_reference |

## 3. Provisional Champion Selection Decision
- **Selected Provisional Candidate:** `P06-25-XGB-BASE-LOG1P` (`XGBRegressor` | `config_a_baseline` | target `log1p`).
- **Validation MAE:** `100,071.25` INR (CV mean: `98,998.52` ± `1,956.42` INR; gap `+1,072.73` INR / `+1.08%`).
- **Validation RMSE:** `643,997.26` INR (CV mean: `265,426.10` INR).
- **Validation R²:** `0.6767` | **Validation MdAPE:** `9.77%`.
- **Negative Predictions:** `0` (minimum predicted price: `66,490.52` INR).
- **Provisional Artifact Saved:** `provisional_phase06_candidate.joblib` & `provisional_phase06_candidate_metadata.json` under `models/` (Phase 07 `final_model.joblib` intentionally untouched).

## 4. Provisional Champion Segment Error Analysis (`validation.csv`)

### By Selling Price Quartile
| price_quartile | n_cars | median_actual_inr | mae_inr | mdape_pct |
| --- | --- | --- | --- | --- |
| Q1 Budget | 572 | 291,000.00 | 41,657.54 | 12.94 |
| Q2 Lower-Mid | 572 | 470,000.00 | 53,108.72 | 9.4783 |
| Q3 Upper-Mid | 571 | 665,000.00 | 71,834.68 | 8.8744 |
| Q4 Premium | 572 | 1,187,500.00 | 233,634.69 | 8.7451 |

### By Vehicle Age Bucket
| age_bucket | n_cars | mae_inr | mdape_pct |
| --- | --- | --- | --- |
| 0-2 yrs | 218 | 251,258.72 | 7.5689 |
| 3-5 yrs | 938 | 89,824.62 | 8.2220 |
| 6-10 yrs | 927 | 83,308.78 | 11.34 |
| 11+ yrs | 204 | 61,793.20 | 15.38 |

### By Fuel Type
| fuel_type | n_cars | mae_inr | mdape_pct |
| --- | --- | --- | --- |
| Petrol | 1181 | 82,444.55 | 8.7285 |
| Diesel | 1048 | 122,906.30 | 10.87 |
| CNG | 51 | 48,191.93 | 9.8714 |
| LPG | 7 | 33,192.11 | 13.49 |

## 5. Limitations & Phase 07 Recommendations
- Default hyperparameters were intentionally retained across all 7 model families during Phase 06 so architectural and preprocessing differences remain comparable.
- High-price luxury vehicles (Q4 Premium) exhibit higher absolute INR residuals even when percentage error (`MdAPE`) stays bounded; Phase 07 Optuna search should tune depth, L2 regularization, learning rate, and loss calibration on the top boosting and forest families (`CatBoostRegressor` and `XGBRegressor`) strictly via 5-fold CV inside `train.csv`.
- All results remain observational cross-sectional price associations (`brand`, `model`, `vehicle_age`, `km_driven`, etc.) with zero causal or longitudinal depreciation claims.

## 6. Referenced Visualizations
- `reports/figures/phase06_actual_vs_predicted.png`
- `reports/figures/phase06_residual_analysis.png`
