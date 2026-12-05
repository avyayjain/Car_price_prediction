# Phase 05 Preprocessing & Outlier Experiments — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing
- **Source Partition:** `data/processed/train.csv` ONLY (`10,670` rows)
- **CV Strategy:** `KFold(n_splits=5, shuffle=True, random_state=42)` strictly on `train`.
- **Holdout Policy:** `validation.csv` and `test.csv` were never touched; no fitted transformer was persisted on the full dataset, and no final model was trained.

---

## 1. Experiment Register (Preprocessing & Outlier Configurations)

| experiment_id | config_name | hypothesis | fitting_boundary | output_dim_min | output_dim_max | limitation | decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-PRE-A | config_a_baseline | Establishes reference unscaled dimensionality and imputation behavior suitable for tree-based pipelines. | 5-fold CV training slices of train.csv only | 158 | 161 | Unscaled numeric ranges and high-cardinality model OHE unsuitable for SVR/Linear. | Retain (baseline for tree ensembles) |
| EXP-PRE-B | config_b_standard | Zero-mean unit-variance scaling stabilizes distance/gradient-based learners (Linear Regression, SVR, PCA). | 5-fold CV training slices of train.csv only | 158 | 161 | Mean/std in StandardScaler are sensitive to extreme odometer outliers. | Retain (baseline for Linear/SVR/PCA) |
| EXP-PRE-C | config_c_robust | Median/IQR scaling reduces distortion from extreme right-skewed km_driven and engine values without deleting records. | 5-fold CV training slices of train.csv only | 158 | 161 | Does not bound extreme values strictly without clipping or log transform. | Retain (evaluate vs StandardScaler in Phase 06) |
| EXP-PRE-D | config_d_missing_indicator | Appending missingness indicators flags imputed seats (or future km_per_year NaNs) explicitly for downstream estimators. | 5-fold CV training slices of train.csv only | 159 | 162 | Only 2 seats NaNs exist in train.csv (~0.02%), yielding very sparse indicator. | Investigate further |
| EXP-PRE-E | config_e_constant_unknown | Imputing unseen/missing categoricals as explicit 'Unknown' avoids distorting most-frequent brand/model modes if production inputs omit fields. | 5-fold CV training slices of train.csv only | 158 | 161 | Training data has zero categorical nulls, so 'Unknown' column appears only on nulls. | Retain (robust inference fallback) |
| EXP-PRE-F | config_f_rare_grouped_ohe | Grouping rare brands/models (<20 fold observations) reduces sparse OHE columns and maps unseen holdout categories into an infrequent bucket. | 5-fold CV training slices of train.csv only | 93 | 95 | May merge distinct rare luxury brands (e.g. Ferrari/Rolls-Royce) into one bin. | Investigate further |
| EXP-PRE-G | config_g_clipped_standard | Fold-fitted 1%-99% quantile clipping dampens extreme km_driven/power spikes before StandardScaler while preserving all records. | 5-fold CV training slices of train.csv only | 158 | 161 | Capping upper-tail displacement/power may underpredict luxury exotic cars. | Investigate further |
| EXP-PRE-H | config_h_clipped_robust | Combines fold-fitted 1%-99% winsorization with RobustScaler for heavy-tail resistance. | 5-fold CV training slices of train.csv only | 158 | 161 | Dual dampening (clipping + IQR scaling) requires Phase 06 validation comparison. | Investigate further |
| EXP-PRE-I | config_i_engineered_standard | Adds km_per_year, log1p_* transforms, age_x_km, and power_to_engine_ratio inside fold-safe Pipeline with StandardScaler. | 5-fold CV training slices of train.csv only | 164 | 167 | Retains both raw and log1p numeric variants (collinear for unregularized OLS). | Retain (primary engineered candidate for Phase 06) |
| EXP-PRE-J | config_j_engineered_rare_unknown | Combines engineered features, RobustScaler, constant 'Unknown' fallback, and rare-category grouping for compact high-cardinality representation. | 5-fold CV training slices of train.csv only | 101 | 103 | Combines multiple mechanisms; evaluate individually vs simpler configs in Phase 06. | Investigate further |

---

## 2. Categorical High-Cardinality Analysis (`train.csv` Only)

| column | unique_count | top_category | top_count | top_share_pct | levels_lt_5 | levels_lt_20 | singleton_levels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brand | 29 | Maruti | 3,463 | 32.46 | 4 | 11 | 2 |
| model | 117 | Swift Dzire | 628 | 5.89 | 28 | 52 | 7 |
| seller_type | 3 | Dealer | 6,608 | 61.93 | 0 | 0 | 0 |
| fuel_type | 5 | Petrol | 5,252 | 49.22 | 1 | 1 | 0 |
| transmission_type | 2 | Manual | 8,441 | 79.11 | 0 | 0 | 0 |

- **Observation:** `model` has `117` unique levels in `train.csv` (`52` with `<20` occurrences) and `brand` has `29` levels (`11` with `<20` occurrences). Rare-category grouping (`min_frequency=20`) reduces output dimensionality from `159.4` to `94.4` features across training folds, while `handle_unknown='ignore'` prevents unseen categories from failing.
- **Target Encoding:** Intentionally postponed (not applied in Phase 05).

---

## 3. Fold-Isolated Imputer & Scaler Verification

| config_name | fold | n_train_rows | n_val_rows | n_features_out | seats_median_imputed | km_driven_median | km_center | km_scale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| config_a_baseline | 1 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | NaN | NaN |
| config_a_baseline | 2 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | NaN | NaN |
| config_a_baseline | 3 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | NaN | NaN |
| config_a_baseline | 4 | 8,536 | 2,134 | 161 | 5.00 | 50,000.00 | NaN | NaN |
| config_a_baseline | 5 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | NaN | NaN |
| config_b_standard | 1 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | 55,985.15 | 42,705.97 |
| config_b_standard | 2 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | 55,955.11 | 58,048.20 |
| config_b_standard | 3 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | 56,032.88 | 57,324.85 |
| config_b_standard | 4 | 8,536 | 2,134 | 161 | 5.00 | 50,000.00 | 56,330.95 | 58,388.26 |
| config_b_standard | 5 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | 56,358.10 | 58,320.60 |
| config_c_robust | 1 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | 50,000.00 | 41,000.00 |
| config_c_robust | 2 | 8,536 | 2,134 | 158 | 5.00 | 50,000.00 | 50,000.00 | 40,000.00 |
| config_c_robust | 3 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | 50,000.00 | 40,000.00 |
| config_c_robust | 4 | 8,536 | 2,134 | 161 | 5.00 | 50,000.00 | 50,000.00 | 40,010.25 |
| config_c_robust | 5 | 8,536 | 2,134 | 160 | 5.00 | 50,000.00 | 50,000.00 | 40,105.75 |

- **Scaler Suitability Summary (No Universal Winner Declared):** Unscaled median imputation (`config_a`) fits tree-based estimators cleanly; `StandardScaler` (`config_b`) normalizes mean/variance for Linear/SVR/PCA pipelines but has higher variance sensitivity on `km_driven` than `RobustScaler` (`config_c`). Downstream validation performance in Phase 06 will determine the optimal pairing per algorithm family.

---

## 4. Outlier Clipping Experiment (1%–99% Quantiles, No Row Deletion)

| feature | mean_lower_bound | mean_upper_bound | mean_clipped_pct |
| --- | --- | --- | --- |
| vehicle_age | 1.00 | 14.60 | 0.70 |
| km_driven | 4,117.80 | 185,460.00 | 1.94 |
| mileage | 11.05 | 28.40 | 1.53 |
| engine | 796.00 | 2,993.00 | 0.60 |
| max_power | 46.30 | 258.00 | 0.99 |

- **Result:** All clipping thresholds are learned strictly from training-fold predictor distributions (zero use of `selling_price`, zero rows dropped). Observed fold-mean clipped percentages are tabulated above, with the unclipped baseline preserved.
