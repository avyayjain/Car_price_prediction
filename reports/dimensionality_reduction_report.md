# Phase 05 Dimensionality Reduction (PCA) Report — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing
- **Training Source:** `data/processed/train.csv` ONLY (`10,670` rows)
- **Scope Rules Enforced:**
  - Numerical features ONLY (all categorical OHE features excluded from initial PCA).
  - Target `selling_price`, IDs, and all `dq_flag_*` columns strictly excluded.
  - `SimpleImputer(median)` + `StandardScaler` + `PCA` fitted inside each 5-fold CV training split (`KFold(n_splits=5, shuffle=True, random_state=42)`).
  - `validation.csv` and `test.csv` never touched.

---

## 1. Experiment Register (`no_pca` Baseline vs Variance Thresholds)

| experiment_id | feature_space | config | input_numeric_dim | components_min | components_max | components_mean | dim_reduction_pct | mean_cum_variance | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-PCA-BASE_6_NUMERIC-NONE | base_6_numeric | no_pca | 6 | 6 | 6 | 6.000 | 0.000 | 1.000 | Retain as primary interpretable baseline |
| EXP-PCA-BASE_6_NUMERIC-90 | base_6_numeric | pca_var_0.90 | 6 | 4 | 4 | 4.000 | 33.333 | 0.924 | Experimental only; do not mandate globally (preserve raw features) |
| EXP-PCA-BASE_6_NUMERIC-95 | base_6_numeric | pca_var_0.95 | 6 | 5 | 5 | 5.000 | 16.667 | 0.985 | Experimental only; do not mandate globally (preserve raw features) |
| EXP-PCA-BASE_6_NUMERIC-99 | base_6_numeric | pca_var_0.99 | 6 | 6 | 6 | 6.000 | 0.000 | 1.000 | Experimental only; do not mandate globally (preserve raw features) |
| EXP-PCA-ENGINEERED_12_NUMERIC-NONE | engineered_12_numeric | no_pca | 12 | 12 | 12 | 12.000 | 0.000 | 1.000 | Retain as primary interpretable baseline |
| EXP-PCA-ENGINEERED_12_NUMERIC-90 | engineered_12_numeric | pca_var_0.90 | 12 | 5 | 5 | 5.000 | 58.333 | 0.931 | Experimental only; do not mandate globally (preserve raw features) |
| EXP-PCA-ENGINEERED_12_NUMERIC-95 | engineered_12_numeric | pca_var_0.95 | 12 | 6 | 6 | 6.000 | 50.000 | 0.960 | Experimental only; do not mandate globally (preserve raw features) |
| EXP-PCA-ENGINEERED_12_NUMERIC-99 | engineered_12_numeric | pca_var_0.99 | 12 | 8 | 8 | 8.000 | 33.333 | 0.993 | Experimental only; do not mandate globally (preserve raw features) |

---

## 2. Explained Variance Profile Across 5 Training Folds

### Base Numerical Features (6 columns)

| feature_space | component_index | component | mean_explained_variance_ratio | std_explained_variance_ratio | mean_cumulative_variance |
| --- | --- | --- | --- | --- | --- |
| base_6_numeric | 1 | PC1 | 0.4480 | 0.0033 | 0.4480 |
| base_6_numeric | 2 | PC2 | 0.2132 | 0.0064 | 0.6611 |
| base_6_numeric | 3 | PC3 | 0.1444 | 0.0011 | 0.8056 |
| base_6_numeric | 4 | PC4 | 0.1185 | 0.0060 | 0.9240 |
| base_6_numeric | 5 | PC5 | 0.0609 | 0.0024 | 0.9849 |
| base_6_numeric | 6 | PC6 | 0.0151 | 0.0003 | 1.0000 |

### Engineered Numerical Features (12 columns)

| feature_space | component_index | component | mean_explained_variance_ratio | std_explained_variance_ratio | mean_cumulative_variance |
| --- | --- | --- | --- | --- | --- |
| engineered_12_numeric | 1 | PC1 | 0.3805 | 0.0031 | 0.3805 |
| engineered_12_numeric | 2 | PC2 | 0.2673 | 0.0025 | 0.6477 |
| engineered_12_numeric | 3 | PC3 | 0.1275 | 0.0031 | 0.7753 |
| engineered_12_numeric | 4 | PC4 | 0.1091 | 0.0020 | 0.8843 |
| engineered_12_numeric | 5 | PC5 | 0.0463 | 0.0031 | 0.9306 |
| engineered_12_numeric | 6 | PC6 | 0.0290 | 0.0017 | 0.9596 |
| engineered_12_numeric | 7 | PC7 | 0.0235 | 0.0003 | 0.9831 |
| engineered_12_numeric | 8 | PC8 | 0.0094 | 0.0010 | 0.9925 |
| engineered_12_numeric | 9 | PC9 | 0.0047 | 0.0001 | 0.9972 |
| engineered_12_numeric | 10 | PC10 | 0.0014 | 0.0002 | 0.9987 |
| engineered_12_numeric | 11 | PC11 | 0.0010 | 0.0000 | 0.9997 |
| engineered_12_numeric | 12 | PC12 | 0.0003 | 0.0000 | 1.0000 |

---

## 3. Principal Component Loadings (Fold 1 Signed & 5-Fold Mean |Loading|)

### Base 6 Numerical Features (PC1–PC3)

| feature_space | component | feature | fold1_loading | mean_abs_loading_5fold |
| --- | --- | --- | --- | --- |
| base_6_numeric | PC1 | engine | 0.5627 | 0.5682 |
| base_6_numeric | PC1 | mileage | -0.4923 | 0.4971 |
| base_6_numeric | PC1 | max_power | 0.4598 | 0.4717 |
| base_6_numeric | PC1 | seats | 0.3911 | 0.3897 |
| base_6_numeric | PC1 | km_driven | 0.2225 | 0.1821 |
| base_6_numeric | PC1 | vehicle_age | 0.1651 | 0.1482 |
| base_6_numeric | PC2 | vehicle_age | 0.6736 | 0.6802 |
| base_6_numeric | PC2 | km_driven | 0.6347 | 0.6429 |
| base_6_numeric | PC2 | max_power | -0.3360 | 0.3136 |
| base_6_numeric | PC2 | engine | -0.1697 | 0.1528 |
| base_6_numeric | PC2 | seats | 0.0301 | 0.0402 |
| base_6_numeric | PC2 | mileage | 0.0289 | 0.0140 |

### Engineered 12 Numerical Features (PC1–PC2 Top Weights)

| feature_space | component | feature | fold1_loading | mean_abs_loading_5fold |
| --- | --- | --- | --- | --- |
| engineered_12_numeric | PC1 | log1p_engine | 0.4242 | 0.4305 |
| engineered_12_numeric | PC1 | engine | 0.4227 | 0.4291 |
| engineered_12_numeric | PC1 | log1p_max_power | 0.3643 | 0.3802 |
| engineered_12_numeric | PC1 | max_power | 0.3563 | 0.3727 |
| engineered_12_numeric | PC1 | mileage | -0.3252 | 0.3301 |
| engineered_12_numeric | PC1 | seats | 0.2561 | 0.2511 |
| engineered_12_numeric | PC1 | age_x_km | 0.2338 | 0.2184 |
| engineered_12_numeric | PC1 | km_driven | 0.2456 | 0.2143 |
| engineered_12_numeric | PC1 | log1p_km_driven | 0.2279 | 0.2034 |
| engineered_12_numeric | PC1 | km_per_year | 0.1517 | 0.1469 |
| engineered_12_numeric | PC1 | vehicle_age | 0.1400 | 0.1230 |
| engineered_12_numeric | PC1 | power_to_engine_ratio | 0.0293 | 0.0508 |

---

## 4. Assessment: Does PCA Meaningfully Reduce the Numerical Space?

- On the 6 base numerical features, retaining 95% variance keeps `5.0` of `6` components (16.7% reduction).
- On the 12 engineered numerical features, retaining 95% variance keeps `6.0` of `12` components (50.0% reduction).
- **Critical Evaluation:** The base numerical space already has only **6** domain features (`vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`). At 95% variance on base features (`5.0/6` components retained), PCA provides limited compression while obscuring direct unit interpretability (years, km, cc, BHP) needed for explainability and pricing intelligence. On the 12-feature engineered space (where `log1p_*` and raw features share linear variance), PCA yields stronger relative reduction, but remains strictly **experimental** (optionally tested for linear/SVR collinearity in Phase 06) and is **not** mandated globally.
