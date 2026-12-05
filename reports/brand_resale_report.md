# Phase 08 Adjusted Brand Resale Intelligence Report

## 1. Methodological Protocol & Counterfactual Validity Guard
- **Minimum Ranking Support Threshold:** `30` non-test listings required before ranking brands (`17` eligible brands, `14` low-support brands `< 30` quarantined below).
- **Implausible `(brand, model)` Prevention:** Directly swapping `brand` while holding another brand's `model` fixed produces invalid pairs (e.g., `Hyundai Swift`). Every counterfactual candidate is validated against observed `(brand, model)` support via `validate_brand_model_combinations()`.
- **Matched-Specification Protocol:** Against a common `350`-car mainstream reference pool, each brand was paired only with its valid observed `(brand, model)` closest within `±30%` engine displacement and `±35%` max power, requiring `>= 40%` reference overlap (`11` brands qualified).
- **Causal Disclaimer:** Adjusted differences reflect conditional model associations across comparable observed specs and must **not** be interpreted as causal brand value premiums.

## 2. Matched-Specification vs Observed Comparison (`n >= 30` & Valid Spec Overlap)

| brand | n_cars | matched_reference_coverage_pct | observed_median_price_inr | adjusted_counterfactual_median_inr | adjusted_cf_ci95_low_inr | adjusted_cf_ci95_high_inr | median_vehicle_age | median_max_power |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Skoda | 277 | 43.4 | 625,000.0 | 581,160.5 | 538,802.4 | 675,548.3 | 7.0 | 105.0 |
| Renault | 449 | 99.7 | 395,000.0 | 544,662.8 | 511,747.4 | 562,811.4 | 5.0 | 67.0 |
| Honda | 1253 | 98.0 | 585,000.0 | 535,733.9 | 505,390.8 | 579,109.2 | 6.0 | 98.6 |
| Maruti | 4217 | 99.1 | 462,000.0 | 528,791.0 | 486,413.9 | 560,212.4 | 5.0 | 74.0 |
| Hyundai | 2506 | 100.0 | 525,000.0 | 523,039.7 | 492,043.6 | 540,269.3 | 6.0 | 82.0 |
| Toyota | 680 | 60.9 | 1,270,000.0 | 520,695.1 | 501,724.6 | 560,737.4 | 6.0 | 147.5 |
| Volkswagen | 520 | 99.7 | 495,000.0 | 513,515.9 | 489,285.8 | 540,517.9 | 7.0 | 103.2 |
| Ford | 671 | 100.0 | 570,000.0 | 492,769.5 | 467,371.5 | 526,499.9 | 6.0 | 98.6 |
| Mahindra | 852 | 99.1 | 745,000.0 | 480,691.9 | 455,023.1 | 509,853.4 | 6.0 | 120.0 |
| Tata | 343 | 99.7 | 550,000.0 | 477,901.8 | 448,750.6 | 510,419.0 | 3.0 | 108.5 |
| Datsun | 137 | 77.7 | 300,000.0 | 456,059.8 | 414,613.6 | 485,126.0 | 4.0 | 67.0 |

## 3. High-Support Brands With Insufficient Common-Spec Overlap (Observational Only)
- Luxury/niche brands lacking mainstream compact/midsize overlap (`< 40%` reference coverage) are kept **observational only** rather than forcing implausible counterfactuals:

| brand | n_cars | matched_reference_coverage_pct | observed_median_price_inr | observed_median_ci95_low_inr | observed_median_ci95_high_inr | median_vehicle_age | median_max_power |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Land Rover | 40 | 0.0 | 3,290,000.0 | 2,890,000.0 | 3,987,625.0 | 5.5 | 187.7 |
| Jaguar | 52 | 0.0 | 2,500,000.0 | 2,200,000.0 | 2,768,625.0 | 6.0 | 187.7 |
| BMW | 367 | 2.6 | 2,275,000.0 | 2,086,875.0 | 2,500,000.0 | 6.0 | 188.0 |
| Mercedes-Benz | 275 | 0.0 | 1,800,000.0 | 1,565,000.0 | 2,100,000.0 | 8.0 | 201.1 |
| Audi | 160 | 14.6 | 1,750,500.0 | 1,650,000.0 | 1,850,000.0 | 8.0 | 174.3 |
| Jeep | 33 | 8.6 | 1,645,000.0 | 1,512,000.0 | 1,740,000.0 | 3.0 | 170.0 |

## 4. Low-Support Brands (`n < 30`, Unranked Observational Summary)

| brand | n_cars | observed_median_price_inr | median_vehicle_age | median_max_power |
| --- | --- | --- | --- | --- |
| Ferrari | 1 | 39,500,000.0 | 2.0 | 601.0 |
| Rolls-Royce | 1 | 24,200,000.0 | 4.0 | 563.0 |
| Bentley | 2 | 11,300,000.0 | 9.5 | 589.0 |
| Maserati | 2 | 6,100,000.0 | 5.0 | 270.9 |
| Porsche | 17 | 5,975,000.0 | 6.0 | 249.0 |
| Mercedes-AMG | 1 | 5,100,000.0 | 4.0 | 362.1 |
| Lexus | 8 | 4,937,500.0 | 3.5 | 214.6 |
| Volvo | 14 | 3,050,000.0 | 5.5 | 200.0 |
| Mini | 16 | 1,800,000.0 | 7.0 | 181.0 |
| MG | 17 | 1,749,000.0 | 2.0 | 141.0 |
| Kia | 26 | 1,597,500.0 | 2.0 | 113.4 |
| Isuzu | 8 | 1,270,000.0 | 4.0 | 134.0 |
| Nissan | 11 | 950,000.0 | 2.0 | 108.5 |
| Force | 1 | 700,000.0 | 5.0 | 80.8 |

## 5. Visualizations
- `reports/figures/brand_price_comparison.png`
- `reports/figures/brand_adjusted_price_comparison.png`
