# Phase 08 Out-of-Sample Market Pricing Signals Report

## 1. Out-of-Sample Generation & Threshold Governance
- **Out-of-Sample Population (`12,957` unique `record_id`s):** `10,670` 5-fold CV OOF predictions on `train.csv` (CV MAE = `95,614.06 INR`) + `2,287` train-only diagnostic predictions on `validation.csv` (Val MAE = `97,431.17 INR`). Zero in-sample predictions from `final_model.joblib`; `data/processed/test.csv` never accessed.
- **Deviation Formula:** `(actual_price - predicted_price) / predicted_price * 100` (with explicit non-positive denominator guard; `0` invalid predictions).
- **Documented Signal Thresholds (anchored to ~`9.5%` baseline MdAPE):** `below_reference` (`< -15.0%`), `near_reference` (`[-15.0%, +15.0%]`), `above_reference` (`> +15.0%`), plus extreme tail flag `is_large_deviation` (`|pct_deviation| >= 30.0%`).

## 2. Signal Distribution & Quantile Summary
- **`near_reference`:** `9,084` listings (`70.11%`).
- **`below_reference`:** `1,682` listings (`12.98%`).
- **`above_reference`:** `2,191` listings (`16.91%`).
- **Large Deviations (`|dev| >= 30%`):** `886` listings (`6.84%`).

| quantile | pct_deviation |
| --- | --- |
| P05 | -22.62 |
| P10 | -17.19 |
| P25 | -8.93 |
| P50 | 0.23 |
| P75 | 10.17 |
| P90 | 21.34 |
| P95 | 29.57 |

## 3. Critical Limitations — Signal vs Fair Market Value
- **Model-Estimated Signal Only:** Deviations represent listing price minus a specification-based regression estimate, **not** verified fair market value or arbitrage profit.
- **Unobserved Confounders:** CarDekho listings omit physical body/interior condition, accident/insurance claim history, service records, ownership count verification, trim-level safety/infotainment packages, and city/state regional demand.
- **Dataset & Prediction Uncertainty:** Older low-price cars exhibit wider relative error percentages (`MdAPE` increases in older age bands), and CarDekho portal listings reflect online seller asking prices rather than completed offline transaction prices.

## 4. Visualizations
- `reports/figures/price_deviation_distribution.png`
- `reports/figures/price_deviation_by_brand.png`
- `reports/figures/price_deviation_by_vehicle_age.png`
