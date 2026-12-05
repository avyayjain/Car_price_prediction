# Phase 07 Optuna Hyperparameter Optimization Report (Training 5-Fold CV Only)

## 1. Optimization Protocol & Leakage Boundaries
- **Training source:** `data/processed/train.csv` (`10,670` rows x `18` columns; SHA-256 `ee2d325679c0b4bb7ac2066f906010dcaef0022643bd5bc40af6d19ab8dd4f4b`).
- **Holdout isolation:** `data/processed/validation.csv` and `data/processed/test.csv` were **never passed** into any Optuna objective or preprocessing fit.
- **Sampler & Seed:** `optuna.samplers.TPESampler(seed=42)`, direction `minimize` (5-fold CV mean MAE in INR).
- **CV Splitter:** Deterministic `KFold(n_splits=5, shuffle=True, random_state=42)` inside `train.csv` with fold-isolated preprocessing (`Pipeline` + `TransformedTargetRegressor(log1p/expm1)`).
- **Pruning & CPU-Safe Execution:** `MedianPruner(n_startup_trials=10, n_warmup_steps=2)` prunes unpromising trials only after fold 2 using cumulative fold mean MAE, keeping completed trials 100% 5-fold comparable. Studies execute sequentially (`n_jobs=1`) with estimator parallelism capped at `4` threads.

## 2. Optuna Trial & Status Summary (Training CV)

| model_family | preprocessing_mode | target_transform | budget_max | total_trials | completed | pruned | failed | running | best_trial | best_cv_mae_inr | best_cv_mae_std | best_cv_rmse_inr | best_cv_r2 | best_cv_mdape_pct | runtime_sec | stop_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBRegressor | config_a_baseline | log1p | 60 | 60 | 43 | 17 | 0 | 0 | 12 | 95,614.06 | 1,126.00 | 243,286.71 | 0.9186 | 9.5005 | 141.48 | budget_exhausted |
| CatBoostRegressor | native_catboost_base | log1p | 30 | 30 | 25 | 5 | 0 | 0 | 22 | 97,359.06 | 1,401.42 | 235,608.49 | 0.9241 | 9.5514 | 2,907.71 | budget_exhausted |
| RandomForestRegressor | config_a_baseline | log1p | 40 | 40 | 23 | 17 | 0 | 0 | 23 | 100,135.76 | 1,872.66 | 273,984.71 | 0.8952 | 9.9028 | 1,332.39 | budget_exhausted |

## 3. Bounded Search Spaces & Documented Adjustments

| model_family | parameter | type | search_space | notes |
| --- | --- | --- | --- | --- |
| XGBRegressor | n_estimators | int | [300, 1500] (linear) | As specified in Phase 07 design |
| XGBRegressor | max_depth | int | [3, 10] (linear) | As specified in Phase 07 design |
| XGBRegressor | learning_rate | float | [0.01, 0.2] (log) | As specified in Phase 07 design |
| XGBRegressor | min_child_weight | int | [1, 15] (linear) | As specified in Phase 07 design |
| XGBRegressor | subsample | float | [0.65, 1.0] (linear) | As specified in Phase 07 design |
| XGBRegressor | colsample_bytree | float | [0.6, 1.0] (linear) | As specified in Phase 07 design |
| XGBRegressor | reg_alpha | float | [1e-05, 10.0] (log) | As specified in Phase 07 design |
| XGBRegressor | reg_lambda | float | [0.1, 20.0] (log) | As specified in Phase 07 design |
| XGBRegressor | gamma | float | [0.0, 5.0] (linear) | As specified in Phase 07 design |
| CatBoostRegressor | iterations | int | [300, 700] (linear) | Upper bound tightened from 1500 -> 900 -> 700 based on measured 5-fold CPU trial runtimes (iterations=887, depth=6 required 290.4s for a single trial; budget adjusted to 30 trials). Higher learning_rate compensates within 300-700 trees. |
| CatBoostRegressor | depth | int | [4, 7] (linear) | Upper bound tightened from 10 -> 8 -> 7 based on empirical CPU benchmark (depth=8 required 177.5s at 525 trees and depth=7 required 205.9s at 574 trees; depth=6 outperformed depth=8 in initial trials while avoiding exponential leaves). |
| CatBoostRegressor | learning_rate | float | [0.01, 0.2] (log) | As specified in Phase 07 design |
| CatBoostRegressor | l2_leaf_reg | float | [1.0, 20.0] (log) | As specified in Phase 07 design |
| CatBoostRegressor | random_strength | float | [0.0, 3.0] (linear) | As specified in Phase 07 design |
| CatBoostRegressor | bagging_temperature | float | [0.0, 5.0] (linear) | Supported via default Bayesian bootstrap under RMSE regression loss. |
| CatBoostRegressor | loss_function | categorical | ['RMSE'] | Fixed to RMSE in log1p target space for stability and Bayesian bootstrap. |
| RandomForestRegressor | n_estimators | int | [300, 800] (linear) | Upper bound tightened from 1200 -> 800 based on measured 5-fold CPU runtime (1046-1173 trees took 80.6s-97.4s/trial over dense OHE features); 300-800 retains full bagging stability within CPU budget. |
| RandomForestRegressor | max_depth_choice | categorical | ['none', 'bounded'] | Selects between unpruned None or bounded depth [5, 40]. |
| RandomForestRegressor | max_depth_value | int | [5, 40] (linear) | Sampled when max_depth_choice == 'bounded'. |
| RandomForestRegressor | min_samples_split | int | [2, 20] (linear) | As specified in Phase 07 design |
| RandomForestRegressor | min_samples_leaf | int | [1, 10] (linear) | As specified in Phase 07 design |
| RandomForestRegressor | max_features | float | [0.5, 1.0] (linear) | Continuous fraction [0.5, 1.0] compatible with fANOVA importance. |
| RandomForestRegressor | bootstrap | categorical | [True, False] | As specified in Phase 07 design |

## 4. Best-Trial Hyperparameters

### XGBRegressor (Best Trial #12)
| parameter | best_value |
| --- | --- |
| n_estimators | 1,461.00 |
| max_depth | 7.0000 |
| learning_rate | 0.0237 |
| min_child_weight | 1.0000 |
| subsample | 0.8578 |
| colsample_bytree | 0.8611 |
| reg_alpha | 0.0583 |
| reg_lambda | 1.7895 |
| gamma | 0.0155 |

### CatBoostRegressor (Best Trial #22)
| parameter | best_value |
| --- | --- |
| iterations | 611 |
| depth | 6 |
| learning_rate | 0.1419 |
| l2_leaf_reg | 3.7564 |
| random_strength | 2.2756 |
| bagging_temperature | 3.1496 |
| loss_function | RMSE |

### RandomForestRegressor (Best Trial #23)
| parameter | best_value |
| --- | --- |
| n_estimators | 665 |
| max_depth | 30 |
| min_samples_split | 4 |
| min_samples_leaf | 1 |
| max_features | 0.5028 |
| bootstrap | True |

## 5. Convergence & Hyperparameter Sensitivity Analysis
- **XGBRegressor:** `3` completed trials within `+0.5%` of best MAE and `3` within `+1.0%` (**Stable optimal region**). Top hyperparameter sensitivities (fANOVA over CV MAE, **not causal feature importance**): `gamma` (0.915), `n_estimators` (0.022), `colsample_bytree` (0.018), `reg_lambda` (0.016).
- **CatBoostRegressor:** `5` completed trials within `+0.5%` of best MAE and `10` within `+1.0%` (**Stable optimal region**). Top hyperparameter sensitivities (fANOVA over CV MAE, **not causal feature importance**): `learning_rate` (0.853), `depth` (0.086), `iterations` (0.033), `bagging_temperature` (0.010).
- **RandomForestRegressor:** `8` completed trials within `+0.5%` of best MAE and `9` within `+1.0%` (**Stable optimal region**). Top hyperparameter sensitivities (fANOVA over CV MAE, **not causal feature importance**): `min_samples_leaf` (0.606), `max_features` (0.155), `min_samples_split` (0.072), `n_estimators` (0.070).
- **Important Interpretation Boundary:** Optuna fANOVA parameter importance measures how strongly tuning choices affected the 5-fold CV MAE objective; it does **not** represent domain or causal feature importance.

## 6. Controlled Preprocessing & Target Configuration Comparison (Training CV)

| experiment_id | model_family | preprocessing_mode | target_transform | cv_mae_mean | cv_mae_std | cv_rmse_mean | cv_r2_mean | cv_mdape_mean | negative_pred_total | fit_time_total_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P07-CFG-CAT-OHE-LOG1P | CatBoostRegressor | config_a_baseline | log1p | 93,988.02 | 1,190.65 | 231,376.65 | 0.9257 | 9.4648 | 0 | 8.8741 |
| P07-CFG-XGB-BASE-RAW | XGBRegressor | config_a_baseline | raw | 94,653.84 | 2,771.45 | 234,462.50 | 0.9229 | 9.4757 | 0 | 14.6505 |
| P07-CFG-XGB-BASE-LOG1P | XGBRegressor | config_a_baseline | log1p | 95,614.06 | 1,126.00 | 243,286.71 | 0.9186 | 9.5005 | 0 | 17.0546 |
| P07-CFG-XGB-RARE-LOG1P | XGBRegressor | config_f_rare_grouped_ohe | log1p | 96,560.42 | 1,389.78 | 248,279.59 | 0.9149 | 9.5117 | 0 | 11.5916 |
| P07-CFG-XGB-ENG-LOG1P | XGBRegressor | engineered_no_log1p_unscaled | log1p | 97,083.97 | 1,475.38 | 252,054.30 | 0.9119 | 9.5945 | 0 | 17.1864 |
| P07-CFG-CAT-NATIVE-LOG1P | CatBoostRegressor | native_catboost_base | log1p | 97,359.06 | 1,401.42 | 235,608.49 | 0.9241 | 9.5514 | 0 | 109.98 |
| P07-CFG-CAT-NATIVE-ENG-LOG1P | CatBoostRegressor | native_catboost_engineered_no_log1p | log1p | 98,644.99 | 1,205.58 | 242,140.89 | 0.9197 | 9.7339 | 0 | 117.19 |
| P07-CFG-CAT-NATIVE-RAW | CatBoostRegressor | native_catboost_base | raw | 98,778.07 | 1,307.68 | 239,639.03 | 0.9206 | 9.7772 | 0 | 115.30 |
| P07-CFG-SVR-ROBUST-LOG1P | SVR | config_c_robust | log1p | 99,009.78 | 5,287.38 | 302,181.65 | 0.8630 | 9.6675 | 0 | 28.8210 |
| P07-CFG-SVR-STD-LOG1P | SVR | config_b_standard | log1p | 99,204.54 | 4,975.09 | 304,179.11 | 0.8617 | 9.6413 | 0 | 29.2873 |
| P07-CFG-RF-BASE-LOG1P | RandomForestRegressor | config_a_baseline | log1p | 100,135.76 | 1,872.66 | 273,984.71 | 0.8952 | 9.9028 | 0 | 33.7407 |
| P07-CFG-RF-RARE-LOG1P | RandomForestRegressor | config_f_rare_grouped_ohe | log1p | 100,638.48 | 2,351.90 | 272,715.99 | 0.8960 | 9.8801 | 0 | 31.4286 |
| P07-CFG-RF-BASE-RAW | RandomForestRegressor | config_a_baseline | raw | 100,686.83 | 2,303.61 | 257,504.32 | 0.9079 | 9.9466 | 0 | 35.2696 |
| P07-CFG-RF-ENG-LOG1P | RandomForestRegressor | engineered_no_log1p_unscaled | log1p | 102,132.59 | 1,542.46 | 278,003.10 | 0.8920 | 9.9364 | 0 | 45.5977 |

## 7. Referenced Diagnostic Plots
- `reports/figures/phase07_xgb_optimization_history.png`
- `reports/figures/phase07_catboost_optimization_history.png`
- `reports/figures/phase07_random_forest_optimization_history.png`
- `reports/figures/phase07_parameter_importance.png`
- `reports/figures/phase07_parallel_coordinates.png`
