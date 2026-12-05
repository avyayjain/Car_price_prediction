# Data Quality Issue Register — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 02 — Data Understanding and Exploratory Data Analysis (Read-Only Investigation)
- **Source File:** `data/raw/cardekho_dataset.csv` (`15,411` rows × `14` columns)
- **SHA-256 Checksum:** `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
- **Summary CSV:** [`reports/tables/eda_data_quality_summary.csv`](tables/eda_data_quality_summary.csv)
- **Raw Dataset Status:** **Unmodified.** No rows were dropped, imputed, capped, or relabeled in Phase 02.

---

## Summary Register

| Issue ID | Feature(s) | Affected Rows | Classification | Severity | Recommended Phase 03 Action |
|---|---|---:|---|---|---|
| `DQ-01` | `Unnamed: 0` | `15,411` | Confirmed non-feature artifact | High (leakage/spurious ID risk) | Drop column before deduplication & modeling |
| `DQ-02` | All 13 non-ID columns | `167` excess (`329` rows in `162` groups) | Confirmed duplicate listings | High (split-leakage risk) | Deduplicate deterministically prior to 70/15/15 split |
| `DQ-03` | `seats` | `2` (`seats == 0`) | Confirmed data-entry error | Medium | Replace `0` with `NaN` and impute/map cleanly (`5` seats) |
| `DQ-04` | `vehicle_age`, `km_driven` | `5` (`vehicle_age == 0`) | Unusual (`4` valid `<1yr` cars; `1` suspicious) | Low–Medium | Retain valid `0`-yr cars; assess `km_driven` / age consistency flag |
| `DQ-05` | `km_driven`, `selling_price` | `12` (`km > 500k`); `22` (`km == price`) | Confirmed/suspicious data-entry errors | High (distortion/outlier risk) | Explicit anomaly flag / treatment with ablation test |
| `DQ-06` | `fuel_type`, `engine`, `mileage` | `4` (`fuel_type == 'Electric'`) | Confirmed category mislabeling | Low–Medium | Relabel Camry Hybrids or document rare-class caveat |
| `DQ-07` | `brand`, `car_name`, `model` | `10` (`Isuzu` vs. `ISUZU`; `2` uppercase) | Confirmed case inconsistency + 100% column redundancy | Medium | Canonicalize `ISUZU` -> `Isuzu`; drop redundant `car_name` |

---

## Detailed Issue Records

### `DQ-01`: Exported Non-Contiguous Row Index (`Unnamed: 0`)
- **Observed Evidence:** `Unnamed: 0` contains `15,411` strictly increasing unique integers from `0` to `19,543`, leaving `4,133` skipped integer IDs (e.g., steps of `1`, `2`, `3`, `4`, `5+`).
- **Classification:** Confirmed upstream CSV export index artifact from dataset filtering prior to Kaggle publication.
- **Risk if Unresolved:** False signal / target-ordering leakage if fed as a numeric feature; masks `167` exact duplicate feature+target records.
- **Recommended Phase 03 Treatment:** Drop `Unnamed: 0` in the deterministic cleaning step (`src/cardekho/cleaning.py`) before duplicate checks.

### `DQ-02`: Exact Feature-and-Target Duplicate Rows (`167` Excess Rows)
- **Observed Evidence:** Excluding `Unnamed: 0`, `df.duplicated(keep="first")` identifies `167` excess duplicate rows (`329` total rows distributed across `162` distinct duplicate groups — e.g., repeated identical listings for `Audi A4`, `BMW 5`, `BMW 6`, and mass-market models).
- **Classification:** Confirmed duplicate listings (identical across all 12 predictor columns and `selling_price`).
- **Risk if Unresolved:** Severe train/validation/test data leakage if one copy lands in training and another in validation/test, inflating evaluation metrics and distorting brand/model weights.
- **Recommended Phase 03 Treatment:** Deduplicate (`keep="first"`) prior to Phase 04 splitting (`15,411 -> 15,244` rows), logging the exact dropped count.

### `DQ-03`: Physically Impossible Zero Seating Capacity (`seats == 0`)
- **Observed Evidence:** Exactly `2` records report `seats == 0`:
  - Row index `3217` (`Unnamed: 0 = 4098`): `Honda City`, `vehicle_age = 18`, `km_driven = 40,000`, `selling_price = 115,000`.
  - Row index `12619` (`Unnamed: 0 = 15992`): `Nissan Kicks`, `vehicle_age = 2`, `km_driven = 10,000`, `selling_price = 1,154,000`.
- **Classification:** Confirmed data-entry error (`0` seats is impossible for passenger cars).
- **Recommended Phase 03 Treatment:** Convert `seats == 0` to `NaN` deterministically during cleaning, then impute via model-level mode inside the training-only preprocessing/imputation step (all other `Honda City` and `Nissan Kicks` listings are 5-seaters).

### `DQ-04`: Zero-Year Vehicle Age (`vehicle_age == 0`)
- **Observed Evidence:** `5` rows have `vehicle_age == 0`:
  - Row `5078` (`Unnamed: 0 = 6451`): `Maruti Ignis`, `5,000` km, `Petrol`, `550,000` INR (plausible `<1`-year car).
  - Row `7789` (`Unnamed: 0 = 9985`): `Mahindra KUV`, `30,000` km, `Petrol`, `400,000` INR (**suspicious** — `30,000` km within `<1` year on a micro-SUV).
  - Rows `10315` & `11486` (`Unnamed: 0 = 13164, 14576`): `BMW 5`, `2,000` km, `Diesel`, `4,850,000` INR (duplicate pair per `DQ-02`, plausible demo/nearly-new mileage).
  - Row `12157` (`Unnamed: 0 = 15420`): `Maruti S-Presso`, `5,000` km, `Petrol`, `500,000` INR (plausible `<1`-year car).
- **Classification:** Unusual (`4` plausible sub-1-year vehicles; `1` suspicious high-km entry).
- **Recommended Phase 03 Treatment:** Keep `vehicle_age == 0` rows as valid integer ages (using `max(vehicle_age, 1)` when computing `km_per_year` ratios in Phase 04 to avoid division by zero); evaluate `Mahindra KUV` (`30,000` km) under odometer consistency checks.

### `DQ-05`: Extreme Odometer Outliers (`km_driven > 500,000`) & `km_driven == selling_price`
- **Observed Evidence:**
  - `12` listings report `km_driven > 500,000` km (all `seller_type == 'Dealer'`), reaching `3,800,000` km (`Mahindra XUV500`, age `5`) and `1,325,000` km (`Mercedes-Benz E-Class`, age `9`).
  - Within those `12` rows, **`5` have `km_driven == selling_price` rupee-for-rupee**: `Toyota Innova` (`950,000`), `Renault Duster` (`850,000`), `Hyundai Creta` (`825,000`), `Skoda Rapid` (`675,000`), `Honda Jazz` (`525,000`).
  - Expanding the check across the entire dataset (`15,411` rows) reveals **`22` rows where `km_driven == selling_price`**, including unmistakably non-rounded price values copied into `km_driven`: `Maruti Baleno` (`479,000`), `Skoda Rapid` (`349,000`), `Volkswagen Polo` (`199,000`), `Maruti Wagon R` (`74,000`), alongside `Maruti Alto` (`70k–180k`), `Hyundai Verna` (`120k`), `Hyundai i10` (`130k`), and `Honda City` (`70k`).
  - Another high-km outlier (`Toyota Fortuner`, age `2`, `km_driven = 590,000`, `selling_price = 2,850,000`) implies nearly `300,000` km/year.
- **Classification:** Confirmed data-entry errors (where `selling_price` was pasted into `km_driven`, or an extra zero entered such as `3,800,000` vs `38,000`/`380,000`) plus suspicious extreme commercial-mileage tails.
- **Risk if Unresolved:** Linear models and SVR suffer severe leverage from `3,800,000` km (`skewness = 28.17`); odometer-derived features (`km_per_year`) break cleanly unless guarded.
- **Recommended Phase 03 Treatment:** Formulate and document an explicit deterministic policy in Phase 03 (e.g., treating `km_driven == selling_price` and implausible values like `3,800,000` km via training-only capping/imputation or exclusion, and running an explicit sensitivity comparison in Phase 06).

### `DQ-06`: Mislabeled `Electric` Vehicles (`Toyota Camry` Hybrids)
- **Observed Evidence:** All `4` rows with `fuel_type == 'Electric'` (`Unnamed: 0` = `2568`, `14765`, `18164`, `18508`) are `Toyota Camry` (`Automatic`, `seats = 5`) with `engine = 2,494` cc, `mileage = 19.16`, and `max_power = 157.7` BHP — matching the petrol-electric Toyota Camry Hybrid specification rather than a pure battery-electric vehicle (BEV).
- **Classification:** Confirmed upstream powertrain mislabeling (`Hybrid` recorded as `Electric`).
- **Risk if Unresolved:** Creates a deceptive 4-row `Electric` category (`0.026%`) that cannot represent genuine EV pricing dynamics and may produce unstable OHE/target-encoded estimates across splits.
- **Recommended Phase 03 Treatment:** Either relabel consistently as `Hybrid` / `Petrol` (noting `engine=2494` cc) or fold into a documented rare-fuel strategy tested in Phase 04–06, while preserving explicit caveat in model cards.

### `DQ-07`: Brand Case Mismatch (`ISUZU` vs. `Isuzu`) & Redundant `car_name` (`121` vs. `120`)
- **Observed Evidence:**
  - `car_name` equals `brand + " " + model` on `15,411 / 15,411` rows (`100%`).
  - `car_name` has `121` unique values while `model` has `120` because `MUX` is paired with two differently cased `brand` strings: `'ISUZU'` (`ISUZU MUX`, `2` rows: `Unnamed: 0 = 4533, 18739`) and `'Isuzu'` (`Isuzu MUX`, `1` row: `Unnamed: 0 = 15920`). All `7` `Isuzu D-Max` rows use `'Isuzu'`.
- **Classification:** Confirmed case inconsistency (`32` raw `brand` strings represent `31` true manufacturers) and `100%` column redundancy (`car_name`).
- **Recommended Phase 03 Treatment:** Canonicalize `brand` casing (`ISUZU` -> `Isuzu`, reducing `brand` cardinality from `32` to `31`) and drop `car_name` so `brand` + `model` encode manufacturer and model without duplication or string fragmentation.
