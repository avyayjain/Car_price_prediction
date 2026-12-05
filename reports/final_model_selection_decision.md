# Phase 07 Final Model Selection Decision (Pre-Test Lock)

## 1. Boundary & Selection Governance
- **Training partition:** `data/processed/train.csv` (`10,670` rows × `18` cols; SHA-256 `ee2d325679c0b4bb7ac2066f906010dcaef0022643bd5bc40af6d19ab8dd4f4b`).
- **Validation partition:** `data/processed/validation.csv` (`2,287` rows × `18` cols; SHA-256 `38fd7262ef46d0e7bdf4100245cf41d71fc9b840aa1093986127b44649a189f3`).
- **Test set status at decision time:** `data/processed/test.csv` remained **unread and untouched** (`test_set_accessed = false` in `models/model_selection_lock.json`).
- **Preserved Phase 06 Baseline:** `P06-25-XGB-BASE-LOG1P` (`100,071.25 INR` validation MAE; `models/provisional_phase06_candidate.joblib` untouched).

## 2. Candidate Training 5-Fold CV Performance (`train.csv` Only)

| experiment_id | model_family | preprocessing_mode | target_transform | cv_mae_mean | cv_mae_std | cv_rmse_mean | cv_r2_mean | cv_mdape_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P07-TUNED-XGB-T012 | XGBRegressor | config_a_baseline | log1p | 95,614.06 | 1,126.00 | 243,286.71 | 0.9186 | 9.5005 |
| P07-CFG-XGB-BASE-RAW | XGBRegressor | config_a_baseline | raw | 94,653.84 | 2,771.45 | 234,462.50 | 0.9229 | 9.4757 |
| P07-CFG-CAT-OHE-LOG1P | CatBoostRegressor | config_a_baseline | log1p | 93,988.02 | 1,190.65 | 231,376.65 | 0.9257 | 9.4648 |
| P07-TUNED-CAT-T022 | CatBoostRegressor | native_catboost_base | log1p | 97,359.06 | 1,401.42 | 235,608.49 | 0.9241 | 9.5514 |
| P06-25-XGB-BASE-LOG1P | XGBRegressor | config_a_baseline | log1p | 98,998.52 | 1,956.42 | 265,426.10 | 0.9021 | 9.7250 |
| P07-TUNED-RF-T023 | RandomForestRegressor | config_a_baseline | log1p | 100,135.76 | 1,872.66 | 273,984.71 | 0.8952 | 9.9028 |

## 3. Candidate Validation Holdout Performance (`validation.csv` Only)

| experiment_id | model_family | val_mae | val_rmse | val_r2 | val_mdape | mae_gap_val_minus_cv | mae_rel_gap_pct | val_negative_pred_count | val_min_pred_inr | train_fit_time_sec | val_predict_time_sec | selection_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P07-TUNED-XGB-T012 | XGBRegressor | 97,431.17 | 638,098.87 | 0.6826 | 9.4559 | 1,817.11 | 1.9005 | 0 | 59,812.36 | 6.1341 | 0.0527 | selected_final_model |
| P07-CFG-XGB-BASE-RAW | XGBRegressor | 97,669.54 | 617,516.60 | 0.7027 | 9.3039 | 3,015.70 | 3.1860 | 0 | 70,371.73 | 3.4831 | 0.0548 | candidate_runner_up |
| P07-CFG-CAT-OHE-LOG1P | CatBoostRegressor | 98,596.59 | 619,421.54 | 0.7009 | 9.2978 | 4,608.58 | 4.9034 | 0 | 61,405.38 | 2.2115 | 0.0205 | candidate_runner_up |
| P07-TUNED-CAT-T022 | CatBoostRegressor | 99,823.30 | 574,511.85 | 0.7427 | 9.5184 | 2,464.24 | 2.5311 | 0 | 64,030.05 | 23.8737 | 0.0175 | candidate_runner_up |
| P06-25-XGB-BASE-LOG1P | XGBRegressor | 100,071.25 | 643,997.26 | 0.6767 | 9.7688 | 1,072.73 | 1.0836 | 0 | 66,490.52 | 0.7924 | 0.0295 | phase06_benchmark |
| P07-TUNED-RF-T023 | RandomForestRegressor | 101,490.92 | 608,574.57 | 0.7113 | 9.6660 | 1,355.15 | 1.3533 | 0 | 64,567.08 | 9.5676 | 0.2212 | candidate_runner_up |

## 4. Final Candidate Lock Decision
- **Selected Experiment ID:** `P07-TUNED-XGB-T012` (`XGBRegressor` | `config_a_baseline` | `log1p`).
- **Decision Rationale:** Replaced Phase 06 benchmark `P06-25-XGB-BASE-LOG1P` (`val_mae=100,071.25` INR) with Optuna-tuned `P07-TUNED-XGB-T012` (`val_mae=97,431.17` INR, gain=+2,640.08 INR; RMSE=638,098.87 vs 643,997.26 INR; R²=0.6826 vs 0.6767; MdAPE=9.46% vs 9.77%; secondary wins=3/4; zero negative predictions).
- **Lock Timestamp (UTC):** `2026-12-05T07:52:27.529199+00:00` (`lock_immutable = True`).
- **Next Step Authorized by Lock:** Refit the exact locked pipeline on concatenated `train + validation` (`12,957` rows) before performing single-pass evaluation on `test.csv`.
