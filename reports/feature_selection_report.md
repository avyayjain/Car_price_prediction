# Phase 05 Feature Selection & Stability Report — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing
- **Training Source:** `data/processed/train.csv` ONLY (`10,670` rows)
- **Preprocessing Pipeline Used:** `config_i_engineered_standard` (fitted strictly inside each training fold)
- **CV Strategy:** `KFold(n_splits=5, shuffle=True, random_state=42)` (no global pre-CV ranking; `validation.csv` and `test.csv` untouched).
- **Scope Boundaries:** Regression-only selectors (`VarianceThreshold`, `f_regression`, `mutual_info_regression` with `random_state=42`). No causal claims; permutation importance is deferred to Phase 06–08 model development/explainability.

---

## 1. Experiment Register

| experiment_id | hypothesis | fitting_boundary | output_dim | stability_jaccard | decision |
| --- | --- | --- | --- | --- | --- |
| EXP-FS-VT-0.0 | Remove constant/near-constant OHE features via fold variance. | 5-fold CV training slices of train.csv | 165.4 / 165.4 | 0.9690 | Investigate further (low OHE variance != low predictive value) |
| EXP-FS-VT-0.001 | Remove constant/near-constant OHE features via fold variance. | 5-fold CV training slices of train.csv | 119.2 / 165.4 | 0.9446 | Investigate further (low OHE variance != low predictive value) |
| EXP-FS-VT-0.01 | Remove constant/near-constant OHE features via fold variance. | 5-fold CV training slices of train.csv | 63.0 / 165.4 | 0.9812 | Investigate further (low OHE variance != low predictive value) |
| EXP-FS-F_REGRESSION-K10 | Top-10 univariate f_regression selection. | 5-fold CV training slices of train.csv | 10 / 165.4 | 1.0000 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-F_REGRESSION-K25 | Top-25 univariate f_regression selection. | 5-fold CV training slices of train.csv | 25 / 165.4 | 0.8259 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-F_REGRESSION-K50 | Top-50 univariate f_regression selection. | 5-fold CV training slices of train.csv | 50 / 165.4 | 0.9162 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-F_REGRESSION-K100 | Top-100 univariate f_regression selection. | 5-fold CV training slices of train.csv | 100 / 165.4 | 0.9177 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-MUTUAL_INFO_REGRESSION-K10 | Top-10 univariate mutual_info_regression selection. | 5-fold CV training slices of train.csv | 10 / 165.4 | 1.0000 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-MUTUAL_INFO_REGRESSION-K25 | Top-25 univariate mutual_info_regression selection. | 5-fold CV training slices of train.csv | 25 / 165.4 | 0.8946 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-MUTUAL_INFO_REGRESSION-K50 | Top-50 univariate mutual_info_regression selection. | 5-fold CV training slices of train.csv | 50 / 165.4 | 0.6242 | Retain as Phase 06 selection candidate (never pre-filter test/val) |
| EXP-FS-MUTUAL_INFO_REGRESSION-K100 | Top-100 univariate mutual_info_regression selection. | 5-fold CV training slices of train.csv | 100 / 165.4 | 0.5713 | Retain as Phase 06 selection candidate (never pre-filter test/val) |

---

## 2. VarianceThreshold Results

| experiment_id | method | parameter | mean_input_dim | mean_selected_dim | mean_dropped_dim | mean_jaccard_stability | core_5of5_features |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-FS-VT-0.0 | VarianceThreshold | threshold=0.0 | 165.4000 | 165.4000 | 0.0000 | 0.9690 | 155 |
| EXP-FS-VT-0.001 | VarianceThreshold | threshold=0.001 | 165.4000 | 119.2000 | 46.2000 | 0.9446 | 111 |
| EXP-FS-VT-0.01 | VarianceThreshold | threshold=0.01 | 165.4000 | 63.0000 | 102.4000 | 0.9812 | 62 |

> **Important Methodological Caution:** In sparse one-hot encoded matrices, rare vehicle brands/models (such as Ferrari, Rolls-Royce, Porsche, or rare luxury trims) naturally exhibit tiny Bernoulli variance $p(1-p)$ even though they strongly impact `selling_price`. Low variance does **not** imply low predictive value; aggressive variance thresholding (`>= 0.01`) drops informative luxury indicators and must only be applied if validated.

---

## 3. SelectKBest Stability Across 5 Folds (`f_regression` & `mutual_info_regression`)

| experiment_id | method | requested_k | effective_k_min | effective_k_max | mean_input_dim | mean_jaccard_stability | core_5of5_features | ever_selected_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-FS-F_REGRESSION-K10 | f_regression | 10 | 10 | 10 | 165.4000 | 1.0000 | 10 | 10 |
| EXP-FS-F_REGRESSION-K25 | f_regression | 25 | 25 | 25 | 165.4000 | 0.8259 | 18 | 28 |
| EXP-FS-F_REGRESSION-K50 | f_regression | 50 | 50 | 50 | 165.4000 | 0.9162 | 44 | 54 |
| EXP-FS-F_REGRESSION-K100 | f_regression | 100 | 100 | 100 | 165.4000 | 0.9177 | 88 | 107 |
| EXP-FS-MUTUAL_INFO_REGRESSION-K10 | mutual_info_regression | 10 | 10 | 10 | 165.4000 | 1.0000 | 10 | 10 |
| EXP-FS-MUTUAL_INFO_REGRESSION-K25 | mutual_info_regression | 25 | 25 | 25 | 165.4000 | 0.8946 | 23 | 29 |
| EXP-FS-MUTUAL_INFO_REGRESSION-K50 | mutual_info_regression | 50 | 50 | 50 | 165.4000 | 0.6242 | 32 | 81 |
| EXP-FS-MUTUAL_INFO_REGRESSION-K100 | mutual_info_regression | 100 | 100 | 100 | 165.4000 | 0.5713 | 50 | 157 |

### Top Stable Features — `f_regression` (k=25 or max available)

| method | requested_k | feature | selected_folds | n_folds | selection_frequency | mean_fold_score |
| --- | --- | --- | --- | --- | --- | --- |
| f_regression | 25 | max_power | 5 | 5 | 1.0000 | 12,368.5064 |
| f_regression | 25 | log1p_max_power | 5 | 5 | 1.0000 | 7,483.2331 |
| f_regression | 25 | engine | 5 | 5 | 1.0000 | 5,160.1049 |
| f_regression | 25 | log1p_engine | 5 | 5 | 1.0000 | 4,111.8669 |
| f_regression | 25 | transmission_type_Automatic | 5 | 5 | 1.0000 | 2,543.2574 |
| f_regression | 25 | transmission_type_Manual | 5 | 5 | 1.0000 | 2,543.2574 |
| f_regression | 25 | power_to_engine_ratio | 5 | 5 | 1.0000 | 1,698.6533 |
| f_regression | 25 | brand_BMW | 5 | 5 | 1.0000 | 1,369.0700 |
| f_regression | 25 | mileage | 5 | 5 | 1.0000 | 936.1694 |
| f_regression | 25 | brand_Mercedes-Benz | 5 | 5 | 1.0000 | 919.2959 |
| f_regression | 25 | fuel_type_Diesel | 5 | 5 | 1.0000 | 591.0325 |
| f_regression | 25 | vehicle_age | 5 | 5 | 1.0000 | 570.0378 |
| f_regression | 25 | fuel_type_Petrol | 5 | 5 | 1.0000 | 499.5769 |
| f_regression | 25 | brand_Maruti | 5 | 5 | 1.0000 | 494.0561 |
| f_regression | 25 | model_5 | 5 | 5 | 1.0000 | 419.8525 |

### Top Stable Features — `mutual_info_regression` (k=25 or max, random_state=42)

| method | requested_k | feature | selected_folds | n_folds | selection_frequency | mean_fold_score |
| --- | --- | --- | --- | --- | --- | --- |
| mutual_info_regression | 25 | log1p_max_power | 5 | 5 | 1.0000 | 0.8376 |
| mutual_info_regression | 25 | max_power | 5 | 5 | 1.0000 | 0.8332 |
| mutual_info_regression | 25 | power_to_engine_ratio | 5 | 5 | 1.0000 | 0.7764 |
| mutual_info_regression | 25 | mileage | 5 | 5 | 1.0000 | 0.6372 |
| mutual_info_regression | 25 | log1p_engine | 5 | 5 | 1.0000 | 0.6183 |
| mutual_info_regression | 25 | engine | 5 | 5 | 1.0000 | 0.6138 |
| mutual_info_regression | 25 | vehicle_age | 5 | 5 | 1.0000 | 0.2664 |
| mutual_info_regression | 25 | transmission_type_Manual | 5 | 5 | 1.0000 | 0.1428 |
| mutual_info_regression | 25 | transmission_type_Automatic | 5 | 5 | 1.0000 | 0.1405 |
| mutual_info_regression | 25 | age_x_km | 5 | 5 | 1.0000 | 0.1254 |
| mutual_info_regression | 25 | seller_type_Individual | 5 | 5 | 1.0000 | 0.1010 |
| mutual_info_regression | 25 | seller_type_Dealer | 5 | 5 | 1.0000 | 0.1001 |
| mutual_info_regression | 25 | fuel_type_Diesel | 5 | 5 | 1.0000 | 0.0938 |
| mutual_info_regression | 25 | brand_Maruti | 5 | 5 | 1.0000 | 0.0831 |
| mutual_info_regression | 25 | model_Alto | 5 | 5 | 1.0000 | 0.0787 |

- **Caveat:** Univariate `f_regression` and `mutual_info_regression` reflect statistical association on training folds, **not** causal effects, and do not capture multi-feature interactions evaluated later by tree ensembles and SHAP/permutation importance.
