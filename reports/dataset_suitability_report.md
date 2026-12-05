# Dataset Suitability Report — CarDekho Used-Car Price Intelligence

**Assessed File:** `data/raw/cardekho_dataset.csv`
**Assessment Date:** `2026-12-05`
**Phase:** Phase 01 (Business Understanding and Dataset Acquisition)

---

## 1. Executive Suitability Verdict

**SUITABLE (with documented caveats and Phase 02–03 checks).**
The acquired CarDekho dataset (`15,411` rows × `14` columns) directly supports the primary regression objective (`selling_price` prediction in INR) and both secondary analytics objectives (age depreciation, brand resale comparisons, and model-based listing price intelligence).

---

## 2. Alignment with Project Objectives

| Project Objective | Dataset Support | Observations & Caveats |
|---|---|---|
| **Primary:** Predict used-car `selling_price` (INR) | **Strong** | Continuous integer target (`selling_price`), zero missing values, `15,411` listings spanning `32` brands, `120` models, `0–29` years of age, mechanical specs (`engine`, `max_power`, `mileage`, `seats`), usage (`km_driven`), and listing channel (`seller_type`). |
| **Secondary 1:** Age-related resale & brand differences | **Strong** | `vehicle_age` (`0–29` years) and `brand` (`32` brands) are fully populated; enables cross-sectional age depreciation and brand-controlled resale comparisons (note: cross-sectional snapshot rather than longitudinal tracking of the same VIN). |
| **Secondary 2:** Market pricing intelligence (asking vs. estimated price) | **Supported via Model Reference** | The dataset provides `selling_price` (listed price) and does **not** contain a separate negotiated `final_transaction_price` vs. `asking_price` column pair. In the intelligence workflow and Streamlit app, a user-supplied or observed listing asking price will be compared against the model's predicted fair market value (`selling_price` estimate) and residual error bands. |

---

## 3. Sample Size & Modeling Readiness Assessment

- **Row Count (`15,411`):** Sufficient for 70% / 15% / 15% splitting (`~10,787` train / `~2,312` validation / `~2,312` test) and 5-fold CV (`~8,630` train rows per fold), even after potential deduplication (`167` feature-duplicate rows) in Phase 03.
- **Zero Missingness:** No null entries across any of the 14 columns in raw CSV form.
- **Pre-parsed Numeric Specs:** `mileage` (`float64`), `engine` (`int64`), and `max_power` (`float64`) are already numeric in this version of the dataset, eliminating brittle string-unit extraction errors while still requiring unit/range verification across fuel types.

---

## 4. Identified Data-Quality Risks & Constraints (To Address in Phases 02–04)

1. **Potential Index Column (`Unnamed: 0`):** Non-contiguous exported index (`0` to `19,543`). Must be dropped from model features to prevent spurious leakage.
2. **Duplicate Rows (`167` excluding `Unnamed: 0`):** Must be investigated in Phase 02 and handled deterministically prior to train/val/test splitting so identical listings do not leak across splits.
3. **Invalid `seats == 0` Records:** Zero seats is physically invalid for passenger cars and must be inspected and handled in Phase 02–03.
4. **Right-Skewed Target (`selling_price`):** Range from `40,000` INR to `39,500,000` INR (`mean = 774,971` vs. `median = 556,000`) strongly motivates comparing raw vs. `log1p(selling_price)` models.
5. **Outliers & Sparse Segments:** `km_driven` reaches `3,800,000` km; `Electric` has only `4` rows and `LPG` has `44` rows; `CNG`/`LPG`/`Electric` mileage semantics differ from `Petrol`/`Diesel` `km/l`.
6. **Temporal & Geographic Context:** No explicit listing date, city/state, or original ex-showroom new price is included, limiting inflation adjustment and regional price differentiation.
