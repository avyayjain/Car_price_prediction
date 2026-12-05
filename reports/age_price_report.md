# Phase 08 Cross-Sectional Age-Price Intelligence Report

## 1. Methodological Framing & Longitudinal Caveat
- **Population:** `12,957` non-test listings (`train.csv + validation.csv`; `test.csv` never loaded).
- **Important Interpretation Boundary:** Because CarDekho contains cross-sectional used-car snapshots without repeated VIN observations, original MSRP purchase prices, or listing dates, all patterns below reflect **cross-sectional age-price associations** and **model-estimated price variation by vehicle age** — **not** true longitudinal depreciation or annual percentage loss rates.
- **Correlations (`vehicle_age` vs `selling_price`):** Pearson `r = -0.2414` (`p = 3.16e-171`), Spearman `rho = -0.4809` (`p = 0.00e+00`). Rank correlation is stronger because extreme luxury outliers heavily skew linear Pearson covariance.

## 2. Observed Price Distributions by Age Group (with Bootstrap 95% CIs)

| age_or_group | n_cars | median_price_inr | median_ci95_low_inr | median_ci95_high_inr | mean_price_inr | q25_price_inr | q75_price_inr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0-2 yrs | 1145 | 800,000.00 | 784,900.00 | 850,000.00 | 1,143,602.62 | 575,000.00 | 1,099,000.00 |
| 3-5 yrs | 5282 | 675,000.00 | 665,000.00 | 680,012.50 | 923,710.72 | 500,000.00 | 899,000.00 |
| 6-10 yrs | 5375 | 480,000.00 | 475,000.00 | 490,000.00 | 648,550.33 | 351,000.00 | 650,000.00 |
| 11+ yrs | 1155 | 249,000.00 | 235,000.00 | 250,000.00 | 328,287.34 | 161,500.00 | 350,000.00 |

## 3. Observed Cross-Sectional Profile by Exact Vehicle Age (`n >= 15`)

| vehicle_age_numeric | n_cars | median_price_inr | median_ci95_low_inr | median_ci95_high_inr | mean_price_inr |
| --- | --- | --- | --- | --- | --- |
| 1.00 | 180.00 | 770,000.00 | 700,000.00 | 805,000.00 | 1,089,583.33 |
| 2.00 | 963.00 | 822,000.00 | 790,000.00 | 850,000.00 | 1,150,467.29 |
| 3.00 | 1,613.00 | 745,000.00 | 727,925.00 | 750,000.00 | 983,693.74 |
| 4.00 | 1,893.00 | 700,000.00 | 680,000.00 | 713,050.00 | 964,385.63 |
| 5.00 | 1,776.00 | 600,000.00 | 595,000.00 | 625,000.00 | 825,878.38 |
| 6.00 | 1,627.00 | 551,000.00 | 550,000.00 | 570,000.00 | 720,696.99 |
| 7.00 | 1,212.00 | 500,000.00 | 490,975.00 | 510,000.00 | 688,740.92 |
| 8.00 | 1,079.00 | 449,000.00 | 425,000.00 | 450,000.00 | 619,552.36 |
| 9.00 | 860.00 | 410,500.00 | 400,000.00 | 425,000.00 | 589,644.19 |
| 10.00 | 597.00 | 340,000.00 | 325,000.00 | 350,000.00 | 507,603.02 |
| 11.00 | 456.00 | 295,000.00 | 275,487.50 | 300,000.00 | 429,061.40 |
| 12.00 | 255.00 | 255,000.00 | 240,000.00 | 275,000.00 | 312,654.90 |
| 13.00 | 203.00 | 210,000.00 | 190,000.00 | 235,000.00 | 278,467.98 |
| 14.00 | 106.00 | 182,500.00 | 157,437.50 | 225,000.00 | 241,179.25 |
| 15.00 | 75.00 | 140,000.00 | 120,000.00 | 155,000.00 | 176,971.67 |
| 16.00 | 22.00 | 97,500.00 | 80,000.00 | 121,000.00 | 125,954.55 |
| 17.00 | 17.00 | 110,000.00 | 80,000.00 | 145,000.00 | 156,470.59 |

## 4. Model-Estimated Price Variation by Age (Fixed Reference Specifications)
- Holding the non-age attributes of a stratified `500`-vehicle reference cohort constant, `models/final_model.joblib` produces the following predicted cross-sectional median prices across reference ages:

| vehicle_age_numeric | median_price_inr | median_ci95_low_inr | median_ci95_high_inr | mean_price_inr |
| --- | --- | --- | --- | --- |
| 1.00 | 692,172.38 | 659,246.53 | 727,103.94 | 981,276.98 |
| 2.00 | 747,088.56 | 720,689.85 | 802,659.34 | 1,098,799.88 |
| 3.00 | 726,191.94 | 700,586.77 | 785,430.21 | 1,061,657.73 |
| 4.00 | 678,266.31 | 656,390.08 | 724,828.14 | 987,656.17 |
| 5.00 | 611,235.72 | 587,803.30 | 646,166.59 | 893,636.01 |
| 6.00 | 562,267.97 | 542,332.65 | 589,386.96 | 801,273.36 |
| 7.00 | 498,051.69 | 483,099.89 | 523,175.44 | 706,003.72 |
| 8.00 | 439,835.53 | 429,136.62 | 454,758.86 | 599,752.73 |
| 9.00 | 410,774.95 | 401,561.13 | 421,777.86 | 544,834.31 |
| 10.00 | 349,673.56 | 337,379.30 | 358,089.78 | 473,283.14 |
| 12.00 | 281,528.58 | 274,602.03 | 287,162.28 | 375,386.40 |
| 15.00 | 182,631.65 | 179,022.10 | 185,734.93 | 255,003.44 |

## 5. Visualizations
- `reports/figures/age_price_relationship.png`
- `reports/figures/age_group_price_distributions.png`
