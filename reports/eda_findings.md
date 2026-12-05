# Exploratory Data Analysis Findings — CarDekho Used-Car Price Intelligence

- **Phase:** Phase 02 — Data Understanding and Exploratory Data Analysis
- **Primary Notebook:** [`notebooks/03_Exploratory_Data_Analysis.ipynb`](../notebooks/03_Exploratory_Data_Analysis.ipynb)
- **Supporting Module:** [`src/cardekho/eda.py`](../src/cardekho/eda.py)
- **Inspected Raw Dataset:** `data/raw/cardekho_dataset.csv` (`15,411` rows × `14` columns, `1,359,890` bytes)
- **Verified SHA-256:** `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0` (verified identical before and after notebook execution; zero modifications applied)

---

## 1. Executive Summary

Exploratory analysis of all `15,411` listings in `data/raw/cardekho_dataset.csv` confirms a rich, zero-missing-value tabular dataset well suited for used-car selling price prediction (`selling_price` in INR), while uncovering strong right-skewness in the target and odometer distributions, substantial multicollinearity among engine power and displacement, high brand/model cardinality with a long tail of rare luxury marques, and seven concrete data-quality issues requiring deterministic handling in Phase 03 prior to train/validation/test splitting.

> **Epistemic Discipline:** Throughout this report, **Observed Facts** (directly computed from the immutable CSV) are separated from **Hypotheses / Interpretations** to be tested empirically during Phases 03–08.

---

## 2. Dataset Structure & Schema Validation (Sections A–B)

### Observed Facts
- **Dimensions & Completeness:** `15,411` rows × `14` columns; `0` missing values across all columns; exact-row duplicate count (all 14 columns) = `0` (`eda_schema_validation.csv`).
- **Variable Roles (`eda_structure_cardinality.csv`):**
  - **Target (1):** `selling_price` (`int64`, `1,086` unique values).
  - **Identifier Candidate (1):** `Unnamed: 0` (`int64`, `15,411` unique values, `0` to `19,543`).
  - **Numerical Predictors (6):** `vehicle_age` (`int64`, `24` unique), `km_driven` (`int64`, `3,688` unique), `mileage` (`float64`, `411` unique), `engine` (`int64`, `110` unique), `max_power` (`float64`, `342` unique), `seats` (`int64`, `8` unique).
  - **Categorical Predictors (6):** `car_name` (`121` unique), `brand` (`32` unique), `model` (`120` unique), `seller_type` (`3` unique), `fuel_type` (`5` unique), `transmission_type` (`2` unique).
- **Structural Redundancy:** `car_name == brand + " " + model` holds on `15,411 / 15,411` (`100.0%`) rows.

---

## 3. Univariate Analysis (Sections C–D)

### 3.1 Target Variable & Numerical Predictors (`eda_univariate_numerical_summary.csv`)

| Feature | Min | p01 | Q25 | Median | Mean | Std | Q75 | p95 | p99 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `selling_price` (INR) | 40,000 | 120,100 | 385,000 | 556,000 | 774,971.12 | 894,128.36 | 825,000 | 2,050,000 | 4,545,000 | 39,500,000 | +10.0470 |
| `vehicle_age` (yrs) | 0 | 1 | 4 | 6 | 6.04 | 3.01 | 8 | 12 | 14 | 29 | +0.8337 |
| `km_driven` (km) | 100 | 4,000 | 30,000 | 50,000 | 55,616.48 | 51,618.55 | 70,000 | 120,000 | 180,000 | 3,800,000 | +28.1727 |
| `mileage` (km/l or km/kg) | 4.00 | 11.00 | 17.00 | 19.67 | 19.70 | 4.17 | 22.70 | 26.59 | 28.40 | 33.54 | +0.1050 |
| `engine` (cc) | 793 | 796 | 1,197 | 1,248 | 1,486.06 | 521.11 | 1,582 | 2,523 | 2,993 | 6,592 | +1.6665 |
| `max_power` (BHP) | 38.40 | 46.30 | 74.00 | 88.50 | 100.59 | 42.97 | 117.30 | 184.00 | 258.00 | 626.00 | +2.4851 |
| `seats` | 0 | 5 | 5 | 5 | 5.33 | 0.81 | 5 | 7 | 8 | 9 | +2.0400 |

- **Observed Facts:**
  - `selling_price` has a long right tail: `p99 = 4,545,000` INR vs. `max = 39,500,000` INR (`Ferrari GTC4Lusso`), producing skewness `+10.0470` (`IQR = 440,000`). Temporary exploratory `log1p(selling_price)` reduces skewness from `10.0470` to `0.5684` (`eda_selling_price_distribution.png`).
  - `km_driven` exhibits extreme skewness (`+28.1727`) driven by a tiny upper tail above `500,000` km (up to `3,800,000` km), whereas `95%` of listings lie at or below `120,000` km.
  - `seats` is heavily concentrated at `5` (`12,910` rows, `83.771%`) and `7` (`1,922` rows, `12.472%`), with `2` invalid rows at `seats == 0`.
  - Supporting figures: `reports/figures/eda_selling_price_distribution.png`, `reports/figures/eda_univariate_numerical_predictors.png`.

### 3.2 Categorical Predictors (`eda_categorical_overview.csv`)

- **Observed Facts:**
  - **High-Cardinality Concentration & Long Tail:** `brand` has `32` unique values, led by `Maruti` (`4,992`, `32.392%`) and `Hyundai` (`2,982`, `19.350%`), which together account for `51.74%` of all rows. `18` brands each represent `<1%` of the dataset and `14` brands have `<30` observations (`Ferrari=1`, `Rolls-Royce=1`, `Mercedes-AMG=1`, `Force=1`, `Maserati=2`, `ISUZU=2`, `Bentley=3`, `Isuzu=8`, `Lexus=10`, `Nissan=11`, `Mini=17`, `MG=19`, `Volvo=20`, `Porsche=21`). Similarly, `model` has `120` categories (`91` `<1%`, `56` `<30` rows) and `car_name` has `121` (`92` `<1%`, `57` `<30` rows).
  - **Low-Cardinality Channels & Powertrain Mix:**
    - `seller_type`: `Dealer` (`9,539`, `61.897%`), `Individual` (`5,699`, `36.980%`), `Trustmark Dealer` (`173`, `1.123%`).
    - `fuel_type`: `Petrol` (`7,643`, `49.594%`), `Diesel` (`7,419`, `48.141%`), `CNG` (`301`, `1.953%`), `LPG` (`44`, `0.286%`), `Electric` (`4`, `0.026%`).
    - `transmission_type`: `Manual` (`12,225`, `79.326%`), `Automatic` (`3,186`, `20.674%`).
  - Supporting figures: `reports/figures/eda_univariate_categorical_low_card.png`, `reports/figures/eda_univariate_categorical_high_card.png`.

---

## 4. Bivariate Analysis vs. `selling_price` (Section E)

### 4.1 Numerical Relationships (`eda_bivariate_numerical_correlations.csv`)

| Predictor | Pearson `r` | Spearman `rho` | Key Observed Pattern |
|---|---:|---:|---|
| `max_power` | +0.7502 | +0.7217 | Strongest linear and monotonic predictor of `selling_price`. |
| `engine` | +0.5858 | +0.6432 | Strong positive monotonic association; step/tier clustering around common displacements. |
| `vehicle_age` | -0.2419 | -0.4773 | Much stronger monotonic (`-0.4773`) than linear (`-0.2419`) association, matching non-linear exponential depreciation curves. |
| `mileage` | -0.3055 | -0.2794 | Negative correlation — higher fuel economy occurs primarily in smaller, lower-priced economy engines. |
| `seats` | +0.1150 | +0.2658 | Non-monotonic across categories: `2`-seat (`median = 3,425,000`, `n=7`) and `4`-seat (`median = 3,200,000`, `n=77`) include luxury/sports cars, while `5`-seat (`525,000`) and `7`-seat (`875,000`) reflect mass-market hatchbacks/sedans vs. SUVs/MPVs. |
| `km_driven` | -0.0800 | -0.1655 | Weak global Pearson `r` compressed by extreme odometer outliers; Spearman rank correlation (`-0.1655`) captures a clearer negative trend. |

### 4.2 Categorical Relationships (`eda_bivariate_grouped_*.csv`)
- **Transmission:** `Automatic` (`n=3,186`, median `1,057,000`, mean `1,579,557`) prices more than double `Manual` (`n=12,225`, median `500,000`, mean `565,285`).
- **Fuel Type:** `Electric` (`n=4`, median `1,857,500`, small-group warning — actually mislabeled Camry Hybrids) > `Diesel` (`n=7,419`, median `700,000`) > `Petrol` (`n=7,643`, median `460,000`) > `CNG` (`n=301`, median `370,000`) > `LPG` (`n=44`, median `182,500`).
- **Seller Type:** `Dealer` (`median = 591,000`, `IQR = 475,500`) > `Trustmark Dealer` (`median = 540,000`, `IQR = 265,000`) > `Individual` (`median = 507,000`, `IQR = 375,000`).
- **Brand Tiers:** Ultra-luxury/luxury (`Ferrari`, `Rolls-Royce`, `Bentley`, `Maserati`, `Porsche`, `Lexus`, `Volvo`, `Land Rover`, `Jaguar`, `BMW`, `Mercedes-Benz`, `Audi`) exhibit multi-million INR medians versus mass-market brands (`Datsun` `300,000`, `Renault` `395,000`, `Maruti` `465,000`, `Hyundai` `525,000`). Small-group warnings (`n < 30`) apply to `14` brands and `56` models.
- Supporting figures: `reports/figures/eda_bivariate_numerical_vs_price.png`, `reports/figures/eda_bivariate_categorical_vs_price.png`, `reports/figures/eda_bivariate_top_brands_models_vs_price.png`.

---

## 5. Multivariate Analysis (Section F)

- **Predictor Multicollinearity (`eda_correlation_matrix_pearson.csv`, `eda_correlation_matrix_spearman.csv`):**
  - `engine` vs. `max_power`: `Pearson r = +0.8074`, `Spearman rho = +0.8277` (strong collinearity).
  - `engine` vs. `mileage`: `r = -0.6330`, `rho = -0.4983`.
  - `engine` vs. `seats`: `r = +0.5512`, `rho = +0.4549`.
  - `vehicle_age` vs. `km_driven`: `r = +0.3339`, `rho = +0.5760` (monotonically strong, linearly damped by odometer anomalies).
- **Joint Age × Usage Depreciation (`eda_multivariate_age_mileage_price.png`):** Median price decreases consistently with `vehicle_age` inside every `km_driven` bin; within identical age cohorts, higher `km_driven` does not decrease price uniformly because larger diesel SUVs/MPVs accumulate higher mileage while holding higher resale prices than small petrol hatchbacks.
- **Brand Confounding (`eda_multivariate_brand_specs_summary.csv`, `eda_multivariate_brand_specs_price.png`):** High-median brands (`BMW` `median max_power = 188.0`, `100%` automatic; `Mercedes-Benz` `201.1` BHP, `95.8%` automatic; `Audi` `174.3` BHP, `100%` automatic) pair brand prestige with systematically higher engine power and automatic transmission shares (`Maruti` `74.0` BHP, `10.5%` automatic).
- **Joint Seller × Fuel × Transmission (`eda_multivariate_seller_fuel_transmission.csv`, `eda_multivariate_seller_fuel_transmission.png`):** `Automatic` retains a strong price premium over `Manual` across both `Petrol` and `Diesel` and across all seller types; `Dealer + Diesel + Automatic` (`n=1,394`, median `1,687,500`) commands the highest major-segment median.
- Interactive exploratory plot saved to `reports/figures/eda_interactive_price_power_age.html`.

---

## 6. Key Data-Quality Findings Summary (Section G)

All seven targeted checks were verified directly on the raw CSV (full breakdown in [`reports/data_quality_issue_register.md`](data_quality_issue_register.md)):
1. **`DQ-01` (`Unnamed: 0`):** Strictly increasing index `0..19,543` skipping `4,133` IDs; non-feature upstream export artifact.
2. **`DQ-02` (Feature Duplicates):** `167` excess duplicate rows (`329` rows across `162` identical feature+target groups) when excluding `Unnamed: 0`.
3. **`DQ-03` (`seats == 0`):** `2` confirmed data-entry errors (`Honda City`, `Nissan Kicks`).
4. **`DQ-04` (`vehicle_age == 0`):** `5` rows (`<1` year old); `4` have plausible `2,000–5,000` km, while `1` (`Mahindra KUV`, `30,000` km) is suspicious.
5. **`DQ-05` (`km_driven > 500,000` & `km_driven == selling_price`):** `12` rows exceed `500,000` km (all `Dealer`, max `3,800,000` km); **`5` of those `12`** and **`22` rows across the entire dataset** have `km_driven == selling_price` rupee-for-rupee (`Maruti Baleno` `479,000`, `Skoda Rapid` `349,000` & `675,000`, `VW Polo` `199,000`, `Toyota Innova` `950,000`, `Renault Duster` `850,000`, `Hyundai Creta` `825,000`, `Honda Jazz` `525,000`), providing strong evidence of column-entry confusion.
6. **`DQ-06` (`fuel_type == 'Electric'`):** All `4` records are `Toyota Camry` with `engine = 2,494` cc, `mileage = 19.16`, `max_power = 157.7` BHP — confirmed mislabeled Camry Hybrids rather than battery-electric vehicles.
7. **`DQ-07` (`121 car_name` vs. `120 model`):** `ISUZU MUX` (`2` rows) vs. `Isuzu MUX` (`1` row) splits `Isuzu` (`8` rows) and `ISUZU` (`2` rows), creating `32` raw brand labels vs. `31` case-normalized brands.

---

## 7. Recommendations for Phase 03 (Cleaning) & Phase 04–06 (Modeling)

1. **Deterministic Phase 03 Cleaning Rules (No Leakage):**
   - Drop `Unnamed: 0` immediately and remove redundant `car_name` after verifying `brand`/`model` canonicalization.
   - Canonicalize `brand` casing (`ISUZU` -> `Isuzu`) so `brand` reflects `31` true makes and `MUX` is unified.
   - Deduplicate the `167` exact feature+target duplicate rows **before** the 70/15/15 split so identical records cannot cross into validation or test folds.
   - Convert `seats == 0` (`2` rows) to `NaN` and handle deterministically (`5` seats for `Honda City` and `Nissan Kicks` or within-fold group-mode imputation).
   - Establish an explicit, logged policy for `km_driven` anomalies (`km_driven == selling_price`, extreme `km_driven > 500,000`, and `vehicle_age == 0` with `30,000` km) and test model sensitivity in `reports/experiment_log.csv`.
   - Document handling of the `4` `Electric`-labeled `Toyota Camry` hybrids (either retain with caveat or map consistently alongside rare `LPG`).
2. **Splitting & Modeling Hypotheses for Phases 04–06:**
   - Check price-quantile stratification feasibility once rare brands (`n < 30`) and deduplication (`15,244` candidate rows) are finalized.
   - Compare raw `selling_price` vs. `log1p(selling_price)` targets across all 7 candidate models (Phase 06), using original-INR MAE, RMSE, R², and MdAPE so extreme luxury residuals do not dominate model selection unchecked.
   - Use scaling + collinearity awareness (`engine` vs. `max_power`) inside `ColumnTransformer` pipelines for Linear Regression and SVR, and target-agnostic/OHE/native categorical handling for tree ensembles (`RandomForest`, `XGBoost`, `CatBoost`).
   - Engineer domain ratios in Phase 04 inside leakage-free pipelines (e.g., `km_per_year = km_driven / max(vehicle_age, 1)`, `power_to_engine = max_power / engine`).

---

## 8. Generated Artifacts Inventory

- **Tables (`22` CSV files in `reports/tables/`):** `eda_schema_validation.csv`, `eda_structure_cardinality.csv`, `eda_univariate_numerical_summary.csv`, `eda_categorical_overview.csv`, `eda_categorical_summary_{brand,model,car_name,seller_type,fuel_type,transmission_type}.csv`, `eda_bivariate_numerical_correlations.csv`, `eda_bivariate_grouped_{brand,model,seller_type,fuel_type,transmission_type,seats}.csv`, `eda_correlation_matrix_pearson.csv`, `eda_correlation_matrix_spearman.csv`, `eda_multivariate_brand_specs_summary.csv`, `eda_multivariate_seller_fuel_transmission.csv`, `eda_data_quality_summary.csv`.
- **Figures (`12` PNG + `1` HTML in `reports/figures/`):** `eda_selling_price_distribution.png`, `eda_univariate_numerical_predictors.png`, `eda_univariate_categorical_low_card.png`, `eda_univariate_categorical_high_card.png`, `eda_bivariate_numerical_vs_price.png`, `eda_bivariate_categorical_vs_price.png`, `eda_bivariate_top_brands_models_vs_price.png`, `eda_correlation_matrix` (`eda_multivariate_correlation_heatmaps.png`), `eda_multivariate_age_mileage_price.png`, `eda_multivariate_brand_specs_price.png`, `eda_multivariate_seller_fuel_transmission.png`, `eda_data_quality_highlights.png`, `eda_interactive_price_power_age.html`.
