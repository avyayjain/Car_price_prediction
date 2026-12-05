# Data Dictionary — CarDekho Used-Car Price Intelligence

> **Verified Against:** `data/raw/cardekho_dataset.csv` (inspected unmodified on `2026-12-05`).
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
| 1 | `Unnamed: 0` | `int64` | 15,411 | 0 (0.0%) | 15,411 | Min `0`, Max `19,543` | Exported row index from upstream CSV creation | **Potential index column** (non-contiguous IDs up to 19,543); candidate for exclusion as a predictive feature in Phase 03. |
| 2 | `car_name` | `object` | 15,411 | 0 (0.0%) | 121 | Top: `Hyundai i20` (906), `Maruti Swift Dzire` (890), `Maruti Swift` (781) | Full vehicle name (`brand` + `model`) | High cardinality relative to `model` (121 vs. 120); inspect relationship with `brand` + `model` in Phase 02–03. |
| 3 | `brand` | `object` | 15,411 | 0 (0.0%) | 32 | Top: `Maruti` (4,992), `Hyundai` (2,982), `Honda` (1,485) | Vehicle manufacturer / make | Non-empty string; verify rare-brand counts in Phase 02. |
| 4 | `model` | `object` | 15,411 | 0 (0.0%) | 120 | Top: `i20` (906), `Swift Dzire` (890), `Swift` (781) | Vehicle model name | Non-empty string; check 121 `car_name` vs. 120 `model` discrepancy in Phase 02. |
| 5 | `vehicle_age` | `int64` | 15,411 | 0 (0.0%) | 24 | Min `0`, Median `6`, Max `29` | Vehicle age in years | Integer `>= 0`; inspect `vehicle_age == 0` and upper tail in Phase 02. |
| 6 | `km_driven` | `int64` | 15,411 | 0 (0.0%) | 3,688 | Min `100`, Median `50,000`, Max `3,800,000` | Cumulative odometer reading (km) | Positive integer; extreme upper outlier (`3,800,000` km) flagged for Phase 02 inspection. |
| 7 | `seller_type` | `object` | 15,411 | 0 (0.0%) | 3 | `Dealer` (9,539), `Individual` (5,699), `Trustmark Dealer` (173) | Seller channel category | Categorical with 3 valid levels. |
| 8 | `fuel_type` | `object` | 15,411 | 0 (0.0%) | 5 | `Petrol` (7,643), `Diesel` (7,419), `CNG` (301), `LPG` (44), `Electric` (4) | Powertrain fuel category | Categorical with 5 levels; `Electric` has only 4 records. |
| 9 | `transmission_type` | `object` | 15,411 | 0 (0.0%) | 2 | `Manual` (12,225), `Automatic` (3,186) | Gearbox type | Binary categorical (`Manual` / `Automatic`). |
| 10 | `mileage` | `float64` | 15,411 | 0 (0.0%) | 411 | Min `4.0`, Median `19.67`, Max `33.54` | Fuel efficiency (`km/l` or `km/kg` for CNG/LPG) | Positive float; check unit consistency across `fuel_type` (`Electric`, `CNG`, `LPG`) in Phase 02. |
| 11 | `engine` | `int64` | 15,411 | 0 (0.0%) | 110 | Min `793`, Median `1,248`, Max `6,592` | Engine displacement (cc) | Positive integer; verify values for `Electric` records in Phase 02. |
| 12 | `max_power` | `float64` | 15,411 | 0 (0.0%) | 342 | Min `38.4`, Median `88.5`, Max `626.0` | Maximum engine power (BHP) | Positive float; inspect high-performance tail (`max = 626.0` BHP) in Phase 02. |
| 13 | `seats` | `int64` | 15,411 | 0 (0.0%) | 8 | Min `0`, Median `5`, Max `9` | Seating capacity (count) | **Quality concern:** `2` records have `seats == 0`; flag for Phase 02/03 review. |
| 14 | `selling_price` | `int64` | 15,411 | 0 (0.0%) | 1,086 | Min `40,000`, Q1 `385,000`, Median `556,000`, Q3 `825,000`, Max `39,500,000` | Target variable: listed selling price (INR) | Continuous numeric target (`> 0`); strongly right-skewed (`mean = 774,971.12`, `std = 894,128.36`, `skewness = 10.0470`). |

---

## 3. Initial Data-Quality Observations (No Cleaning Applied in Phase 01)

1. **Zero Missing Values:** All 14 columns contain `15,411` non-null entries (`0` missing).
2. **Exported Index Column (`Unnamed: 0`):** Every row has a unique monotonically increasing integer ID from `0` to `19,543`, indicating upstream subsetting before CSV export.
3. **Feature-Level Duplicates:** `0` exact row duplicates across all 14 columns, but `167` duplicate rows when `Unnamed: 0` is excluded.
4. **Invalid / Extreme Numeric Values Flagged:** `seats == 0` (`2` rows), `km_driven > 500,000` (`12` rows, `max = 3,800,000`), `vehicle_age == 0` (`5` rows) / `max = 29`, and extreme luxury `selling_price` (`max = 39,500,000` INR).
5. **No Modifications Performed:** Raw file remains byte-for-byte identical to the acquired Kaggle source.
