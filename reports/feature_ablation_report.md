# Phase 08 Controlled Feature-Group Ablation Report

## 1. Experimental Protocol & Safeguards
- **Model Configuration:** Locked Phase 07 architecture (`P07-TUNED-XGB-T012` | `XGBRegressor` | `log1p` target) fitted cleanly from scratch per experiment without touching `models/final_model.joblib` or `data/processed/test.csv`.
- **Cross-Validation:** Identical `KFold(n_splits=5, shuffle=True, random_state=42)` on `train.csv` (`10,670` rows) with fold-isolated preprocessing.
- **Holdout Check:** Fitted once on full `train.csv` and scored on `validation.csv` (`2,287` rows) after CV.

## 2. Quantitative Ablation Comparison

| experiment_id | removed_group | removed_features | n_included_features | cv_mae_mean | cv_mae_std | val_mae | delta_val_mae_inr | delta_val_mae_pct | val_rmse | val_r2 | val_mdape |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P08-ABL-ALL11 | none | none | 11 | 95614.06 | 1126.00 | 97431.17 | 0.00 | 0.00 | 638098.87 | 0.68 | 9.46 |
| P08-ABL-NO-IDENTITY | vehicle_identity | brand, model | 9 | 101921.50 | 1489.52 | 102405.18 | 4974.01 | 5.11 | 614802.58 | 0.71 | 9.64 |
| P08-ABL-NO-USAGE | usage | vehicle_age, km_driven, mileage | 8 | 159055.06 | 4910.20 | 152567.44 | 55136.28 | 56.59 | 786696.39 | 0.52 | 13.61 |
| P08-ABL-NO-MECH | mechanical_specs | engine, max_power, seats | 8 | 107387.56 | 3203.98 | 108914.50 | 11483.33 | 11.79 | 703884.82 | 0.61 | 9.68 |
| P08-ABL-NO-TRANS | transaction | seller_type, fuel_type, transmission_type | 8 | 98768.57 | 1317.36 | 100125.45 | 2694.28 | 2.77 | 631866.58 | 0.69 | 9.65 |

## 3. Exact Feature Membership Log

- **`P08-ABL-ALL11`** (`n=11`): Removed=`none` | Included=`brand, model, vehicle_age, km_driven, seller_type, fuel_type, transmission_type, mileage, engine, max_power, seats`.
- **`P08-ABL-NO-IDENTITY`** (`n=9`): Removed=`brand, model` | Included=`vehicle_age, km_driven, seller_type, fuel_type, transmission_type, mileage, engine, max_power, seats`.
- **`P08-ABL-NO-USAGE`** (`n=8`): Removed=`vehicle_age, km_driven, mileage` | Included=`brand, model, seller_type, fuel_type, transmission_type, engine, max_power, seats`.
- **`P08-ABL-NO-MECH`** (`n=8`): Removed=`engine, max_power, seats` | Included=`brand, model, vehicle_age, km_driven, seller_type, fuel_type, transmission_type, mileage`.
- **`P08-ABL-NO-TRANS`** (`n=8`): Removed=`seller_type, fuel_type, transmission_type` | Included=`brand, model, vehicle_age, km_driven, mileage, engine, max_power, seats`.

## 4. Key Analytical Findings
- **Full 11-Predictor Reference (`P08-ABL-ALL11`):** CV MAE = `95,614.06` ± `1,126.00 INR`; Validation MAE = `97,431.17 INR`, RMSE = `638,098.87 INR`, R² = `0.6826`, MdAPE = `9.46%`.
- **Largest Validation Degradation:** Removing **`usage`** (`vehicle_age, km_driven, mileage`) degrades validation MAE by **`+55,136.28 INR` (`+56.59%`)**, confirming non-redundant predictive signal.
- **Smallest Validation Degradation:** Removing **`transaction`** (`seller_type, fuel_type, transmission_type`) changes validation MAE by **`+2,694.28 INR` (`+2.77%`)**.

## 5. Collinearity & Methodological Limitations
- **Cross-group redundancy:** `brand` and `model` correlate strongly with `engine`, `max_power`, and `seats` (a specific model name largely encodes its typical displacement, body class, and powertrain), so removing *only* `vehicle_identity` or *only* `mechanical_specs` understates the joint importance of vehicle tier because the remaining group acts as a proxy.
- **Unequal group cardinality:** Groups contain either 2 features (`vehicle_identity`) or 3 features (`usage`, `mechanical_specs`, `transaction`), meaning error shifts reflect group-level removal rather than equal per-feature marginal effects.
- **Fixed Phase 07 hyperparameters:** Hyperparameters tuned for all 11 predictors were held constant so differences reflect information loss cleanly without re-tuning noise.

## 6. Visualization
- `reports/figures/feature_ablation_comparison.png`
