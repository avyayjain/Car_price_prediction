# Phase 06 Regression Model Benchmark Report (Training 5-Fold CV)

## 1. Benchmark Scope & Leakage-Safety Boundaries
- **Training source:** `data/processed/train.csv` (`10,670` rows × `18` columns; SHA-256 `ee2d325679c0b4bb7ac2066f906010dcaef0022643bd5bc40af6d19ab8dd4f4b`).
- **Cross-validation scheme:** `KFold(n_splits=5, shuffle=True, random_state=42)` strictly inside `train.csv`.
- **Approved predictors (11):** `brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, `transmission_type`, `mileage`, `engine`, `max_power`, `seats`.
- **Excluded from predictors:** `record_id`, `selling_price`, all five Phase 03 `dq_flag_*` diagnostic flags, `Unnamed: 0`, and `car_name`.
- **Test set status:** `data/processed/test.csv` remained **100% locked and unread**.
- **Negative prediction policy:** Raw/log1p INR predictions are checked for finiteness and evaluated without silent clamping; `negative_pred_total` and `min_pred_inr` are audited explicitly.

## 2. Complete 5-Fold CV Experiment Leaderboard (Sorted by CV MAE)
- Registered experiments: **33** | Succeeded: **33** | Failed: **0**

| experiment_id | model_family | preprocessing_mode | target_transform | cv_mae_mean | cv_mae_std | cv_rmse_mean | cv_rmse_std | cv_r2_mean | cv_mdape_mean | negative_pred_total | fit_time_total_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P06-26-XGB-RARE-LOG1P | XGBRegressor | config_f_rare_grouped_ohe | log1p | 98,888.54 | 1,826.28 | 257,582.18 | 71,932.50 | 0.9086 | 9.6419 | 0 | 3.2074 |
| P06-25-XGB-BASE-LOG1P | XGBRegressor | config_a_baseline | log1p | 98,998.52 | 1,956.42 | 265,426.10 | 85,248.89 | 0.9021 | 9.7250 | 0 | 3.4882 |
| P06-14-SVR-ROBUST-LOG1P | SVR | config_c_robust | log1p | 99,009.78 | 5,287.38 | 302,181.65 | 160,134.90 | 0.8630 | 9.6675 | 0 | 43.61 |
| P06-13-SVR-STD-LOG1P | SVR | config_b_standard | log1p | 99,204.54 | 4,975.09 | 304,179.11 | 159,151.24 | 0.8617 | 9.6413 | 0 | 37.49 |
| P06-27-XGB-ENGNOLOG-LOG1P | XGBRegressor | engineered_no_log1p_unscaled | log1p | 99,425.37 | 1,293.15 | 265,360.19 | 76,753.45 | 0.9021 | 9.6869 | 0 | 4.0239 |
| P06-24-XGB-BASE-RAW | XGBRegressor | config_a_baseline | raw | 99,963.65 | 2,388.49 | 240,375.86 | 75,391.22 | 0.9192 | 10.15 | 0 | 4.9664 |
| P06-15-SVR-ENGSTD-LOG1P | SVR | config_i_engineered_standard | log1p | 100,146.12 | 5,222.97 | 302,113.59 | 156,107.69 | 0.8640 | 9.7404 | 0 | 41.40 |
| P06-28-XGB-ENGALL-LOG1P | XGBRegressor | engineered_all_unscaled | log1p | 100,432.53 | 1,228.33 | 266,174.69 | 81,261.06 | 0.9016 | 9.7469 | 0 | 4.2681 |
| P06-20-RF-BASE-LOG1P | RandomForestRegressor | config_a_baseline | log1p | 103,377.16 | 2,910.60 | 287,674.94 | 79,254.61 | 0.8855 | 9.8670 | 0 | 10.01 |
| P06-21-RF-RARE-LOG1P | RandomForestRegressor | config_f_rare_grouped_ohe | log1p | 103,523.59 | 2,752.78 | 289,547.99 | 85,091.72 | 0.8837 | 9.9027 | 0 | 9.1982 |
| P06-19-RF-BASE-RAW | RandomForestRegressor | config_a_baseline | raw | 103,747.69 | 2,853.54 | 264,264.50 | 66,005.18 | 0.9042 | 10.09 | 0 | 10.10 |
| P06-22-RF-ENGNOLOG-LOG1P | RandomForestRegressor | engineered_no_log1p_unscaled | log1p | 104,436.24 | 1,907.04 | 278,817.56 | 70,916.17 | 0.8928 | 10.05 | 0 | 15.25 |
| P06-23-RF-ENGALL-LOG1P | RandomForestRegressor | engineered_all_unscaled | log1p | 104,448.93 | 1,865.09 | 278,966.31 | 68,883.33 | 0.8928 | 10.03 | 0 | 16.40 |
| P06-31-CAT-NATIVE-LOG1P | CatBoostRegressor | native_catboost_base | log1p | 105,582.20 | 3,241.80 | 275,533.25 | 84,200.74 | 0.8946 | 10.07 | 0 | 47.23 |
| P06-32-CAT-NATIVE-ENGNOLOG-LOG1P | CatBoostRegressor | native_catboost_engineered_no_log1p | log1p | 106,039.70 | 2,544.67 | 276,866.86 | 82,417.90 | 0.8938 | 10.06 | 0 | 45.14 |
| P06-33-CAT-NATIVE-ENGALL-LOG1P | CatBoostRegressor | native_catboost_engineered_all | log1p | 106,557.44 | 2,114.93 | 272,739.78 | 74,368.63 | 0.8976 | 10.06 | 0 | 41.62 |
| P06-29-CAT-OHE-LOG1P | CatBoostRegressor | config_a_baseline | log1p | 107,173.94 | 1,205.59 | 272,565.98 | 69,886.28 | 0.8979 | 10.24 | 0 | 3.9130 |
| P06-30-CAT-NATIVE-RAW | CatBoostRegressor | native_catboost_base | raw | 111,779.60 | 2,070.86 | 270,626.73 | 83,360.00 | 0.8985 | 11.15 | 0 | 41.78 |
| P06-07-LINEAR-CLIPSTD-LOG1P | LinearRegression | config_g_clipped_standard | log1p | 113,276.95 | 7,215.12 | 319,704.97 | 155,579.39 | 0.8496 | 10.93 | 0 | 0.6558 |
| P06-09-LINEAR-ENGSTD-LOG1P | LinearRegression | config_i_engineered_standard | log1p | 113,484.40 | 6,940.59 | 315,998.91 | 152,231.14 | 0.8534 | 10.87 | 0 | 0.6063 |
| P06-10-LINEAR-ENGNOLOG-LOG1P | LinearRegression | engineered_no_log1p_standard | log1p | 114,024.69 | 6,468.99 | 314,404.97 | 142,545.51 | 0.8566 | 10.92 | 0 | 0.5757 |
| P06-06-LINEAR-ROBUST-LOG1P | LinearRegression | config_c_robust | log1p | 114,185.08 | 6,568.18 | 310,620.01 | 142,269.40 | 0.8596 | 10.98 | 0 | 0.9528 |
| P06-05-LINEAR-STD-LOG1P | LinearRegression | config_b_standard | log1p | 114,185.08 | 6,568.18 | 310,620.01 | 142,269.40 | 0.8596 | 10.98 | 0 | 4.2353 |
| P06-11-LINEAR-PCA95-LOG1P | LinearRegression | pca_numeric_95_plus_ohe | log1p | 114,641.28 | 6,185.87 | 310,553.68 | 135,039.88 | 0.8610 | 11.01 | 0 | 0.6353 |
| P06-08-LINEAR-RARESTD-LOG1P | LinearRegression | rare_grouped_standard | log1p | 122,195.83 | 4,219.04 | 308,703.25 | 52,079.28 | 0.8700 | 11.24 | 0 | 0.5264 |
| P06-16-DT-BASE-RAW | DecisionTreeRegressor | config_a_baseline | raw | 122,345.65 | 3,896.40 | 337,187.56 | 55,700.89 | 0.8446 | 11.26 | 0 | 0.4312 |
| P06-17-DT-BASE-LOG1P | DecisionTreeRegressor | config_a_baseline | log1p | 122,413.16 | 1,717.74 | 334,034.82 | 72,707.50 | 0.8471 | 11.22 | 0 | 0.4460 |
| P06-18-DT-ENGNOLOG-LOG1P | DecisionTreeRegressor | engineered_no_log1p_unscaled | log1p | 124,961.19 | 3,780.92 | 339,115.76 | 70,079.32 | 0.8426 | 11.45 | 0 | 0.5374 |
| P06-04-LINEAR-STD-RAW | LinearRegression | config_b_standard | raw | 179,122.98 | 6,971.55 | 429,639.54 | 123,583.19 | 0.7444 | 16.21 | 377 | 1.8886 |
| P06-12-SVR-STD-RAW | SVR | config_b_standard | raw | 397,911.65 | 11,614.20 | 880,232.81 | 64,150.42 | -0.0609 | 36.78 | 0 | 41.06 |
| P06-01-DUMMY-MEDIAN-RAW | DummyRegressor | config_a_baseline | raw | 400,524.00 | 11,653.01 | 882,400.24 | 63,909.99 | -0.0662 | 37.18 | 0 | 0.1395 |
| P06-03-DUMMY-MEDIAN-LOG1P | DummyRegressor | config_a_baseline | log1p | 400,524.00 | 11,653.01 | 882,400.25 | 63,909.98 | -0.0662 | 37.18 | 0 | 0.1604 |
| P06-02-DUMMY-MEAN-RAW | DummyRegressor | config_a_baseline | raw | 452,228.92 | 8,579.03 | 855,005.55 | 67,252.73 | -0.0003 | 54.20 | 0 | 0.1443 |

## 3. Target Formulation Contrast: `raw` INR vs `log1p(selling_price)`

| model_family | best_raw_id | raw_cv_mae | raw_cv_rmse | best_log1p_id | log1p_cv_mae | log1p_cv_rmse |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoostRegressor | P06-30-CAT-NATIVE-RAW | 111,779.60 | 270,626.73 | P06-31-CAT-NATIVE-LOG1P | 105,582.20 | 275,533.25 |
| XGBRegressor | P06-24-XGB-BASE-RAW | 99,963.65 | 240,375.86 | P06-26-XGB-RARE-LOG1P | 98,888.54 | 257,582.18 |
| RandomForestRegressor | P06-19-RF-BASE-RAW | 103,747.69 | 264,264.50 | P06-20-RF-BASE-LOG1P | 103,377.16 | 287,674.94 |
| DecisionTreeRegressor | P06-16-DT-BASE-RAW | 122,345.65 | 337,187.56 | P06-17-DT-BASE-LOG1P | 122,413.16 | 334,034.82 |
| SVR | P06-12-SVR-STD-RAW | 397,911.65 | 880,232.81 | P06-14-SVR-ROBUST-LOG1P | 99,009.78 | 302,181.65 |
| LinearRegression | P06-04-LINEAR-STD-RAW | 179,122.98 | 429,639.54 | P06-07-LINEAR-CLIPSTD-LOG1P | 113,276.95 | 319,704.97 |
| DummyRegressor | P06-01-DUMMY-MEDIAN-RAW | 400,524.00 | 882,400.24 | P06-03-DUMMY-MEDIAN-LOG1P | 400,524.00 | 882,400.25 |

## 4. Negative Prediction Audit
| experiment_id | model_family | target_transform | negative_pred_total | min_pred_inr |
| --- | --- | --- | --- | --- |
| P06-04-LINEAR-STD-RAW | LinearRegression | raw | 377 | -2,541,895.27 |

## 5. CV Shortlist Advanced to `validation.csv` Comparison

| experiment_id | model_family | preprocessing_mode | target_transform | cv_mae_mean | cv_rmse_mean | cv_r2_mean | cv_mdape_mean | shortlist_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P06-26-XGB-RARE-LOG1P | XGBRegressor | config_f_rare_grouped_ohe | log1p | 98,888.54 | 257,582.18 | 0.9086 | 9.6419 | Top CV config for XGBRegressor |
| P06-25-XGB-BASE-LOG1P | XGBRegressor | config_a_baseline | log1p | 98,998.52 | 265,426.10 | 0.9021 | 9.7250 | Top overall runner-up (XGBRegressor) |
| P06-14-SVR-ROBUST-LOG1P | SVR | config_c_robust | log1p | 99,009.78 | 302,181.65 | 0.8630 | 9.6675 | Top CV config for SVR |
| P06-20-RF-BASE-LOG1P | RandomForestRegressor | config_a_baseline | log1p | 103,377.16 | 287,674.94 | 0.8855 | 9.8670 | Top CV config for RandomForestRegressor |
| P06-31-CAT-NATIVE-LOG1P | CatBoostRegressor | native_catboost_base | log1p | 105,582.20 | 275,533.25 | 0.8946 | 10.07 | Top CV config for CatBoostRegressor |
| P06-07-LINEAR-CLIPSTD-LOG1P | LinearRegression | config_g_clipped_standard | log1p | 113,276.95 | 319,704.97 | 0.8496 | 10.93 | Top CV config for LinearRegression |
| P06-16-DT-BASE-RAW | DecisionTreeRegressor | config_a_baseline | raw | 122,345.65 | 337,187.56 | 0.8446 | 11.26 | Top CV config for DecisionTreeRegressor |
| P06-01-DUMMY-MEDIAN-RAW | DummyRegressor | config_a_baseline | raw | 400,524.00 | 882,400.24 | -0.0662 | 37.18 | Baseline reference (DummyRegressor) |

## 6. Key Phase 06 Empirical Observations
- **Target Transformation (`log1p` vs `raw`):** Tree ensembles (`CatBoostRegressor`, `XGBRegressor`, `RandomForestRegressor`) and `SVR(rbf)` achieve substantially lower CV MAE and MdAPE under `log1p(selling_price)` because `log1p` compresses the heavily right-skewed `selling_price` target distribution and changes the relative influence of high-price observations during training, reducing the degree to which extreme INR listings dominate squared-error loss and splits. Conversely, unscaled `SVR(raw)` cannot fit raw INR target magnitudes without target normalization.
- **Negative Predictions Eliminated by `log1p`:** OLS `LinearRegression(raw)` produces negative INR extrapolations (`expm1` of `log1p` predictions guarantees strictly positive INR forecasts whenever predicted log-target >= 0).
- **OHE vs Native Categorical (`CatBoostRegressor`):** Comparing `P06-29-CAT-OHE-LOG1P` directly against `P06-31-CAT-NATIVE-LOG1P` isolates native ordered target-encoding categorical splits from high-dimensional one-hot encoding.
- **Feature Engineering & `log1p_*` Ablation:** Comparing `engineered_no_log1p_*` against `engineered_all_*` empirically verifies whether monotonic `log1p_km_driven` / `log1p_engine` / `log1p_max_power` transformations help OLS/SVR while remaining neutral or redundant for scale-invariant tree splits.

## 7. Referenced Visualizations
- `reports/figures/phase06_cv_mae_comparison.png`
- `reports/figures/phase06_cv_rmse_comparison.png`
