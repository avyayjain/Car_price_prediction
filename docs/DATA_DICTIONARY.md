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
