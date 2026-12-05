# Phase 05 Feature Engineering Report — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing
- **Fitting & Inspection Scope:** `data/processed/train.csv` ONLY (`10,670` rows)
- **Holdout Isolation:** `validation.csv` and `test.csv` were never touched or inspected.
- **Target Leakage Guard:** `selling_price`, `record_id`, `Unnamed: 0`, `car_name`, and all five `dq_flag_*` columns are strictly barred from entering feature engineering.

---

## 1. Engineered Feature Catalog & Domain Rationale

| feature | formula | rationale | limitation |
| --- | --- | --- | --- |
| km_per_year | km_driven / vehicle_age (NaN when vehicle_age == 0) | Normalizes cumulative odometer usage by vehicle age. | Cross-sectional listing snapshot: exact registration month/year is unavailable, and vehicle_age == 0 listings yield NaN to avoid division-by-zero or invented values. |
| log1p_km_driven | np.log1p(km_driven) | Compresses extreme right-skew in odometer readings while preserving raw feature. | Requires non-negative km_driven; interpreted on log scale. |
| log1p_engine | np.log1p(engine) | Compresses right-skew in engine displacement (cc) while preserving raw feature. | Requires non-negative engine displacement. |
| log1p_max_power | np.log1p(max_power) | Compresses right-skew in engine power (BHP) while preserving raw feature. | Requires non-negative max_power. |
| age_x_km | vehicle_age * km_driven | Captures joint wear from both age and cumulative odometer mileage. | Sensitive to extreme odometer outliers unless paired with robust/clipped scaling. |
| power_to_engine_ratio | max_power / engine (NaN when engine <= 0) | Measures specific engine output (BHP per cc), distinguishing turbocharged/performance powertrains from naturally aspirated engines. | Yields NaN if engine <= 0 or either input is missing. |

---

## 2. Training-Partition Distribution & Skewness Comparison

| feature | is_engineered | non_null_count | missing_count | min | median | mean | max | std | skewness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vehicle_age | False | 10,670 | 0 | 0.0000 | 6.0000 | 6.0563 | 25.0000 | 3.0118 | 0.8245 |
| km_driven | False | 10,670 | 0 | 581.0000 | 50,000.0000 | 56,132.4385 | 3,800,000.0000 | 55,302.0794 | 31.3027 |
| mileage | False | 10,670 | 0 | 7.5000 | 19.6700 | 19.7226 | 33.5400 | 4.1584 | 0.1069 |
| engine | False | 10,670 | 0 | 793.0000 | 1,248.0000 | 1,486.4648 | 6,592.0000 | 521.7314 | 1.6813 |
| max_power | False | 10,670 | 0 | 38.4000 | 88.5000 | 100.4799 | 626.0000 | 42.6921 | 2.4291 |
| seats | False | 10,668 | 2 | 2.0000 | 5.0000 | 5.3279 | 9.0000 | 0.8090 | 2.1112 |
| km_per_year | True | 10,668 | 2 | 250.0000 | 8,428.5714 | 9,937.3515 | 760,000.0000 | 10,581.6266 | 37.5076 |
| log1p_km_driven | True | 10,670 | 0 | 6.3665 | 10.8198 | 10.6823 | 15.1505 | 0.7765 | -0.9990 |
| log1p_engine | True | 10,670 | 0 | 6.6771 | 7.1301 | 7.2537 | 8.7938 | 0.3089 | 0.6879 |
| log1p_max_power | True | 10,670 | 0 | 3.6738 | 4.4942 | 4.5523 | 6.4409 | 0.3509 | 0.7479 |
| age_x_km | True | 10,670 | 0 | 0.0000 | 281,435.0000 | 391,198.7699 | 19,000,000.0000 | 440,492.4342 | 9.7074 |
| power_to_engine_ratio | True | 10,670 | 0 | 0.0246 | 0.0672 | 0.0676 | 0.1275 | 0.0122 | 0.2825 |

### Observed Skewness & Missingness Impacts (`train.csv` Only)

- **`km_per_year` & zero-age handling:** `2` training rows have `vehicle_age == 0` and produce `NaN` in `km_per_year` (`2` missing total) without zero-division or invented `vehicle_age` values. Missing values are deferred cleanly to fold-level numeric median imputation.
- **Log transformations (`log1p`):** `km_driven` skewness drops from `31.3027` to `-0.9990`; `engine` drops from `1.6813` to `0.6879`; `max_power` drops from `2.4291` to `0.7479`. Original unlogged columns are retained alongside `log1p_*` columns for controlled Phase 06 model comparisons.
- **Pre-existing missingness preserved:** `seats` retains `2` `NaN` values (`0` global imputation performed).

---

## 3. Cross-Sectional & Methodological Limitations

- **Cross-sectional snapshot bias (`km_per_year`):** Listings record vehicle age in integer years rather than exact registration month; `km_driven / vehicle_age` overstates annualized usage for cars nearing their next integer age anniversary and returns `NaN` when `vehicle_age == 0`.
- **No indiscriminate polynomial expansion:** Interactions are limited to `age_x_km` (`vehicle_age * km_driven`) and `power_to_engine_ratio` (`max_power / engine`).
- **Model-family suitability:** `log1p_*` and interaction features are retained as experimental candidates in `DomainFeatureEngineer` so Phase 06 can evaluate linear/SVR vs. tree-based pipelines empirically on `validation.csv` rather than assuming superiority from `train.csv` distributions alone.
