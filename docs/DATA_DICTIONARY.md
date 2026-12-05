# Data Dictionary — CarDekho Used-Car Price Intelligence

> **Verified Against:** `data/raw/cardekho_dataset.csv` (inspected unmodified on `2026-12-05`; Phase 02 EDA verification added).
> **Note:** All values below reflect direct inspection of the raw CSV prior to any cleaning, imputation, deduplication, or splitting.

---

## 1. Dataset Provenance & Integrity

- **Source URL:** https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data (Dataset Version 2)
- **Original Filename:** `cardekho_dataset.csv`
- **Repository Path:** `data/raw/cardekho_dataset.csv`
- **Download Date:** `2026-12-05`
- **File Size:** `1,359,890` bytes
- **SHA-256 Checksum:** `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
- **Dimensions:** `15,411` rows × `14` columns
- **Target Variable:** `selling_price` (continuous, INR)

---

## 2. Verified Column Schema

| # | Column Name | Raw Pandas Dtype | Non-Null Count | Missing Count (%) | Unique Values | Observed Range / Top Categories | Unit / Semantics | Initial Validation & Quality Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `Unnamed: 0` | `int64` | 15,411 | 0 (0.0%) | 15,411 | Min `0`, Max `19,543` (`4,133` IDs skipped) | Exported row index from upstream CSV creation | **Confirmed non-feature index artifact** (`DQ-01`); drop before deduplication & modeling in Phase 03. |
| 2 | `car_name` | `object` | 15,411 | 0 (0.0%) | 121 | Top: `Hyundai i20` (906), `Maruti Swift Dzire` (890), `Maruti Swift` (781) | Full vehicle name (`brand` + `model`) | `100%` identical to `brand + " " + model` (`15,411/15,411` rows); split by `'ISUZU'` vs. `'Isuzu'` (`DQ-07`). |
| 3 | `brand` | `object` | 15,411 | 0 (0.0%) | 32 | Top: `Maruti` (4,992), `Hyundai` (2,982), `Honda` (1,485) | Vehicle manufacturer / make | `32` raw strings correspond to `31` true brands due to `'ISUZU'` (`2` rows) vs. `'Isuzu'` (`8` rows); `14` brands have `<30` rows. |
| 4 | `model` | `object` | 15,411 | 0 (0.0%) | 120 | Top: `i20` (906), `Swift Dzire` (890), `Swift` (781) | Vehicle model name | `MUX` appears under both `'ISUZU'` and `'Isuzu'`; `56` models have `<30` rows. |
| 5 | `vehicle_age` | `int64` | 15,411 | 0 (0.0%) | 24 | Min `0`, Median `6`, Max `29` | Vehicle age in years | `5` records at `vehicle_age == 0` (`DQ-04`, including `1` suspicious `Mahindra KUV` at `30,000` km). |
| 6 | `km_driven` | `int64` | 15,411 | 0 (0.0%) | 3,688 | Min `100`, Median `50,000`, Max `3,800,000` | Cumulative odometer reading (km) | Extreme skewness (`28.17`); `12` rows `> 500,000` km and `22` rows across dataset have `km_driven == selling_price` (`DQ-05`). |
| 7 | `seller_type` | `object` | 15,411 | 0 (0.0%) | 3 | `Dealer` (9,539), `Individual` (5,699), `Trustmark Dealer` (173) | Seller channel category | Categorical with 3 valid levels. |
| 8 | `fuel_type` | `object` | 15,411 | 0 (0.0%) | 5 | `Petrol` (7,643), `Diesel` (7,419), `CNG` (301), `LPG` (44), `Electric` (4) | Powertrain fuel category | All `4` `Electric` rows are `Toyota Camry` (`2,494` cc ICE, `19.16` mileage) — confirmed mislabeled hybrids (`DQ-06`). |
| 9 | `transmission_type` | `object` | 15,411 | 0 (0.0%) | 2 | `Manual` (12,225), `Automatic` (3,186) | Gearbox type | Binary categorical (`Manual` / `Automatic`). |
| 10 | `mileage` | `float64` | 15,411 | 0 (0.0%) | 411 | Min `4.0`, Median `19.67`, Max `33.54` | Fuel efficiency (`km/l` for Petrol/Diesel, `km/kg` for CNG/LPG) | Nearly symmetric (`skewness = 0.105`); negatively correlated with `engine` (`r = -0.633`). |
| 11 | `engine` | `int64` | 15,411 | 0 (0.0%) | 110 | Min `793`, Median `1,248`, Max `6,592` | Engine displacement (cc) | Strongly correlated with `max_power` (`r = 0.807`, `rho = 0.828`); `Electric`-labeled Camrys carry `2,494` cc. |
| 12 | `max_power` | `float64` | 15,411 | 0 (0.0%) | 342 | Min `38.4`, Median `88.5`, Max `626.0` | Maximum engine power (BHP) | Strongest bivariate predictor of `selling_price` (`r = 0.750`, `rho = 0.722`). |
| 13 | `seats` | `int64` | 15,411 | 0 (0.0%) | 8 | Min `0`, Median `5`, Max `9` | Seating capacity (count) | **Confirmed error:** `2` rows have `seats == 0` (`Honda City` & `Nissan Kicks`, `DQ-03`). |
| 14 | `selling_price` | `int64` | 15,411 | 0 (0.0%) | 1,086 | Min `40,000`, Q1 `385,000`, Median `556,000`, Q3 `825,000`, Max `39,500,000` | Target variable: listed selling price (INR) | Continuous numeric target (`> 0`); strongly right-skewed (`mean = 774,971.12`, `std = 894,128.36`, `skewness = 10.0470`; `log1p` skewness `0.5684`). |

---

## 3. Verified Data-Quality Observations (No Cleaning Applied Through Phase 02)

1. **Zero Missing Values:** All 14 columns contain `15,411` non-null entries (`0` missing).
2. **Exported Index Column (`Unnamed: 0`, `DQ-01`):** Strictly increasing integer IDs from `0` to `19,543`, skipping `4,133` upstream indices.
3. **Feature-Level Duplicates (`DQ-02`):** `0` exact row duplicates across all 14 columns, but `167` excess duplicate rows (`329` rows across `162` identical groups) when `Unnamed: 0` is excluded.
4. **Data-Entry Errors & Outliers (`DQ-03`–`DQ-07`):** `seats == 0` (`2` rows), `km_driven > 500,000` (`12` rows, `max = 3,800,000`) including `5` where `km_driven == selling_price` (`22` rows dataset-wide), `4` `Electric`-labeled `Toyota Camry` `2,494` cc hybrids, `vehicle_age == 0` (`5` rows, `1` at `30,000` km), and `'ISUZU'` vs. `'Isuzu'` brand case mismatch (`10` rows total).
5. **No Modifications Performed:** Raw file remains byte-for-byte identical to the acquired Kaggle source (`SHA-256` verified).

---

## 4. Cleaned Interim Dataset (`data/interim/cardekho_cleaned.csv`) — Phase 03 Output

- **Generated By:** [`src/cardekho/cleaning.py`](../src/cardekho/cleaning.py) (`run_cleaning_pipeline`)
- **Repository Path:** `data/interim/cardekho_cleaned.csv` (gitignored interim artifact)
- **Interim SHA-256 Checksum:** `7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57`
- **Dimensions:** `15,244` rows × `17` columns (`-167` exact domain duplicates across `162` groups dropped via deterministic `keep="first"`)
- **Dropped Columns (`2`):** `Unnamed: 0` (`DQ-01` non-feature index), `car_name` (`DQ-07` 100% redundant with `brand + " " + model`)
- **Updated Domain Columns:**
  - `brand` (`object`, `31` unique): Canonicalized `'ISUZU'` -> `'Isuzu'` (`2` rows updated; `BMW`, `MG`, `Mercedes-AMG`, `Rolls-Royce`, etc. preserved).
  - `seats` (`float64`, `2` NaN / `0.013%`): Converted `2` physically impossible `seats == 0` entries (`Honda City`, `Nissan Kicks`) to `NaN`; global imputation deferred strictly to Phase 04/06 training-only pipelines.
  - `selling_price` (`int64`, INR): Unaltered on original INR scale (`min = 40,000`, `median = 559,000`, `mean = 774,701.45`, `max = 39,500,000`, `skewness = 10.1089`).
  - `km_driven` (`int64`, km): Original values preserved (`min = 100`, `median = 50,000`, `mean = 55,639.58`, `max = 3,800,000`).
- **Added Audit Flag Columns (`5` boolean columns — strictly diagnostic-only, banned from model predictors & feature selection via [`get_model_predictor_columns`](../src/cardekho/cleaning_rules.py) / [`extract_model_predictors`](../src/cardekho/cleaning_rules.py)):**

| # | Column Name | Pandas Dtype | Column Role (`CLEANED_COLUMN_ROLES`) | `True` Count | Purpose / Rule (`DQ-04`–`DQ-06`) |
|---|---|---|---|---:|---|
| 13 | `dq_flag_age_zero_high_km` | `bool` | `diagnostic_only` | 1 | `True` when `vehicle_age == 0` and `km_driven > 10,000` (`Mahindra KUV` `30,000` km). |
| 14 | `dq_flag_km_gt_500k` | `bool` | `diagnostic_only` | 12 | `True` when `km_driven > 500,000` km (odometer outlier review). |
| 15 | `dq_flag_km_eq_selling_price` | `bool` | `diagnostic_only_target_derived` | 22 | **Target-derived** (`km_driven == selling_price`); strictly barred from predictors/selection (`5` overlap with `>500k`). |
| 16 | `dq_flag_km_extreme_1m` | `bool` | `diagnostic_only` | 2 | `True` when `km_driven >= 1,000,000` km (`3,800,000` km `XUV500`; `1,325,000` km `E-Class`). |
| 17 | `dq_flag_electric_review` | `bool` | `diagnostic_only` | 4 | `True` when `fuel_type == 'Electric'` (`2,494` cc `Toyota Camry` hybrids preserved un-relabeled). |

- **Deduplication Sensitivity Variant (`deduplicate=False`):** Calling `clean_cardekho_dataframe(..., deduplicate=False)` or `python -m cardekho.cleaning --retain-duplicates` retains all `15,411` rows (preserving the `167` duplicate candidate listings in `data/interim/cardekho_cleaned_with_duplicates.csv` without modifying `cardekho_cleaned.csv`).

---

## 5. Processed Split Partitions & Manifest (`data/processed/`) — Phase 04 Output

- **Generated By:** [`src/cardekho/splitting.py`](../src/cardekho/splitting.py) (`run_splitting_pipeline`)
- **Partition Files (`data/processed/train.csv`, `validation.csv`, `test.csv`):**
  - `train.csv`: `10,670` rows × `18` columns (`69.9948%`)
  - `validation.csv`: `2,287` rows × `18` columns (`15.0026%`)
  - `test.csv`: `2,287` rows × `18` columns (`15.0026%`, strictly locked untouched holdout)
  - Columns: `record_id` (position `0`, identifier — excluded from predictors) + all `17` Phase 03 cleaned columns in original order (`selling_price` preserved as `int64` INR; `seats` `NaN` count `2` preserved un-imputed inside `train.csv`).
- **Traceability Manifest (`data/processed/split_manifest.csv`, `15,244` rows × `6` columns):**
  - `record_id` (`object`, 20-char `cdk_<16hex>`): Deterministic SHA-256 content hash of canonical 12-domain-column payload + occurrence counter (`occ`), strictly excluded from model predictors via [`cleaning_rules.py`](../src/cardekho/cleaning_rules.py).
  - `source_row_index` (`int64`): `0..15,243` positional row index in `data/interim/cardekho_cleaned.csv`.
  - `partition` (`object`): Assigned subset (`train`, `validation`, or `test`).
  - `price_bin` (`int64`): `0..9` price-quantile bin index (`pd.qcut(selling_price, q=10, duplicates='drop')`).
  - `price_bin_label` (`object`): Exact INR bin interval string.
  - `selling_price` (`int64`): Untransformed original INR target value for audit verification.

---

## 6. Candidate Engineered Features & Preprocessing Conventions — Phase 05 Output

> **Note:** Phase 05 features are generated dynamically inside cloneable sklearn [`DomainFeatureEngineer`](../src/cardekho/feature_engineering.py) and preprocessing pipelines (`src/cardekho/preprocessing.py`) fitted strictly inside training CV folds (`data/processed/train.csv`). No full-dataset transformed CSV or persisted Phase 05 pipeline was written, and `validation.csv`/`test.csv` remain untouched.

| # | Engineered Column | Formula | Train Non-Null / Missing (`10,670` rows) | Train Skewness | Domain Rationale & Caveats |
|---|---|---|---|---:|---|
| 1 | `km_per_year` | `km_driven / vehicle_age` (`NaN` if `vehicle_age == 0`) | 10,668 / 2 (`NaN`) | 37.5076 | Annualized odometer usage; cross-sectional snapshot reports integer `vehicle_age` only, so `vehicle_age == 0` stays `NaN` for fold-level median imputation. |
| 2 | `log1p_km_driven` | `np.log1p(km_driven)` | 10,670 / 0 | -0.9990 | Compresses `km_driven` right-skew (`31.3027 -> -0.9990`) while preserving raw `km_driven`. |
| 3 | `log1p_engine` | `np.log1p(engine)` | 10,670 / 0 | 0.6879 | Compresses `engine` displacement right-skew (`1.6813 -> 0.6879`) while preserving raw `engine`. |
| 4 | `log1p_max_power` | `np.log1p(max_power)` | 10,670 / 0 | 0.7479 | Compresses `max_power` right-skew (`2.4291 -> 0.7479`) while preserving raw `max_power`. |
| 5 | `age_x_km` | `vehicle_age * km_driven` | 10,670 / 0 | 9.7074 | Joint age × cumulative mileage wear interaction term. |
| 6 | `power_to_engine_ratio` | `max_power / engine` (`NaN` if `engine <= 0`) | 10,670 / 0 | 0.2825 | Specific engine power output (BHP/cc), differentiating high-output/turbocharged powertrains. |

- **Strict Schema & Leakage Rules:** [`StrictColumnValidator`](../src/cardekho/preprocessing.py) enforces the 11 approved base predictors (`DOMAIN_FEATURE_COLUMNS`), refuses extra unexpected columns instead of silently dropping them, and blocks `selling_price`, `record_id`, `Unnamed: 0`, `car_name`, and all five `dq_flag_*` columns.
- **Imputation, Scaling, Rare Categories & Clipping:** Evaluated strictly inside 5-fold CV training folds (`PREPROCESSING_CONFIG_SPECS`, configs A–J) covering median numeric imputation (`keep_empty_features=True`), missingness indicators, `StandardScaler` vs `RobustScaler`, `most_frequent` vs `constant` (`"Unknown"`), rare-category OHE grouping (`min_frequency=20`, `handle_unknown="infrequent_if_exist"`), and `1%–99%` [`QuantileOutlierClipper`](../src/cardekho/preprocessing.py) without deleting rows.
