# Phase 03 Data Cleaning Report — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 03 — Data Cleaning and Preparation
- **Raw Input Dataset:** `data/raw/cardekho_dataset.csv` (Immutable; unmodified)
- **Raw SHA-256 Checksum (Verified Before & After):** `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
- **Cleaned Interim Output:** `data/interim/cardekho_cleaned.csv`
- **Interim SHA-256 Checksum:** `7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57`
- **Idempotence Verified (`f(f(x)) == f(x)`):** `True`
- **Post-Cleaning Validation:** `True`

---

## 1. Row & Column Reconciliation

| Metric | Raw Dataset | Cleaned Interim Dataset | Delta / Notes |
|---|---:|---:|---|
| Row count | 15,411 | 15,244 | `-167` exact domain duplicates removed (`keep='first'`) |
| Column count | 14 | 17 | Dropped `2` (`Unnamed: 0`, `car_name`); added `5` boolean `dq_flag_*` audit indicators |
| Domain columns | 12 | 12 | All 11 domain predictors + `selling_price` preserved |
| Unique brands | 32 | 31 | `ISUZU` -> `Isuzu` canonicalization (`2` rows updated) |
| Unique models | 120 | 120 | Preserved without string distortion |
| Missing values (`seats`) | 0 | 2 | `seats == 0` converted to `NaN` without global imputation |
| Missing values (all other columns) | 0 | 0 | Verified zero unexpected nulls |

---

## 2. Issue-by-Issue Cleaning Actions (`DQ-01` – `DQ-07`)

| Issue ID | Action Taken in Phase 03 | Exact Observed Counts | Phase 04–06 Handoff Policy |
|---|---|---:|---|
| `DQ-01` | Audited and dropped exported CSV index `Unnamed: 0` | `15,411` rows (`min=0`, `max=19543`, `4,133` skipped IDs) | Never re-introduce as a feature |
| `DQ-02` | Deterministic `keep='first'` deduplication across 12 domain columns | `167` dropped from `329` rows in `162` groups | Prevents cross-split leakage (`reports/duplicate_audit.csv`) |
| `DQ-03` | Replaced impossible `seats == 0` with `np.nan` | `2` rows (`Honda City`, `Nissan Kicks`) | Impute strictly inside training-only Phase 04/06 pipelines (zero leakage) |
| `DQ-04` | Retained `vehicle_age == 0`; added `dq_flag_age_zero_high_km` | `4` zero-age rows retained; `1` flagged (`km > 10,000`) | Guard `km_per_year` with `max(vehicle_age, 1)` in Phase 04 |
| `DQ-05` | Preserved raw `km_driven`; added `dq_flag_km_gt_500k`, `dq_flag_km_eq_selling_price`, `dq_flag_km_extreme_1m` | `12` >500k, `22` km==price, `2` >=1M (`30` audit rows) | Use flags for Phase 06 sensitivity tests (`reports/odometer_anomaly_audit.csv`) |
| `DQ-06` | Preserved raw `fuel_type == 'Electric'`; added `dq_flag_electric_review` | `4` `Toyota Camry` rows (`2,494` cc) | Avoid silent relabeling; document caveat and test sensitivity if needed |
| `DQ-07` | Verified `car_name == brand + ' ' + model`, dropped `car_name`, canonicalized `ISUZU` -> `Isuzu` | `15,411`/`15,411` exact matches; `32 -> 31` brands | Acronyms (`BMW`, `MG`, `Mercedes-AMG`) preserved (`reports/category_normalisation_mapping.csv`) |

---

## 3. Target (`selling_price` INR) & `km_driven` Preservation Check

| Variable & Stage | Count | Min | Q25 | Median | Mean | Q75 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `selling_price` (Raw) | 15,411 | 40,000 | 385,000 | 556,000 | 774,971.12 | 825,000 | 39,500,000 | 10.0470 |
| `selling_price` (Cleaned) | 15,244 | 40,000 | 385,000 | 559,000 | 774,701.45 | 825,000 | 39,500,000 | 10.1089 |
| `km_driven` (Raw) | 15,411 | 100 | 30,000 | 50,000 | 55,616.48 | 70,000 | 3,800,000 | 28.1727 |
| `km_driven` (Cleaned) | 15,244 | 100 | 30,000 | 50,000 | 55,639.58 | 70,000 | 3,800,000 | 28.2290 |

> **Diagnostic-Only Feature Leakage Policy (`dq_flag_*`):** All five boolean columns (`dq_flag_age_zero_high_km, dq_flag_km_gt_500k, dq_flag_km_eq_selling_price, dq_flag_km_extreme_1m, dq_flag_electric_review`) are strictly diagnostic-only and are programmatically excluded from predictor matrices and feature selection via `get_model_predictor_columns()` / `extract_model_predictors()`. In particular, `dq_flag_km_eq_selling_price` is **target-derived** (`km_driven == selling_price`) and must never enter model predictors. Sensitivity checks in Phase 06 may use diagnostic flags only for row-filtering or error-slicing evaluation.

> **Deduplication Sensitivity (`DQ-02`):** Candidate duplicates share identical values across all 12 domain columns (`brand` through `selling_price`, excluding `Unnamed: 0` and `car_name`). Because candidate duplicates may represent either repeated listings or distinct identically configured vehicles at the same price, `clean_cardekho_dataframe(..., deduplicate=False)` or `python -m cardekho.cleaning --retain-duplicates` generates a sensitivity dataset retaining duplicate candidates (`data/interim/cardekho_cleaned_with_duplicates.csv`) without overwriting `data/interim/cardekho_cleaned.csv`.

---

## 4. Companion Artifacts

- [`reports/duplicate_audit.csv`](duplicate_audit.csv) — All `329` rows across `162` duplicate groups (`retained_first` vs. `dropped_duplicate`).
- [`reports/odometer_anomaly_audit.csv`](odometer_anomaly_audit.csv) — All `30` post-dedup flagged odometer or `vehicle_age == 0 & km > 10k` records with `implied_km_per_year` and reason codes.
- [`reports/category_normalisation_mapping.csv`](category_normalisation_mapping.csv) — Explicit raw-to-canonical mapping audit across `brand`, `seller_type`, `fuel_type`, `transmission_type`, and `model`.
- [`reports/figures/cleaning_before_after_summary.png`](figures/cleaning_before_after_summary.png) — 4-panel visual reconciliation of Phase 03 cleaning impacts.
