# Phase 08 Unsupervised Market Segmentation & Clustering Report

## 1. Leakage-Safe Input Design
- **Population:** `12,957` cleaned non-test listings (`train.csv + validation.csv`; `test.csv` never accessed).
- **Excluded Fields:** `selling_price` (target), `record_id`, `Unnamed: 0`, `car_name`, and all `dq_flag_*` diagnostic flags were strictly excluded prior to preprocessing.
- **High-Cardinality Distance Control:** Evaluated `numeric_plus_compact_cat_no_model` (omitting `model` and applying √dim-normalized `0.5`/`0.8` block scaling after `QuantileOutlierClipper(0.5%-99.5%) + RobustScaler`), `numeric_plus_weighted_brand_model` (heavily downweighted rare-grouped `model`), and `numeric_only`.

## 2. Multi-Metric Model Selection
- **Selected Configuration:** **`MiniBatchKMeans`** with representation **`numeric_plus_compact_cat_no_model`** at **`k = 3`**.
- **Selected Metrics:** Silhouette = `0.4703`, Davies-Bouldin = `1.1286`, Calinski-Harabasz = `6,672.5`, Subsample ARI Stability = `0.5824`, Minimum Cluster Share = `9.42%`.
- **Why Not Higher Silhouette at k=2?:** Selecting `k=2` collapses the entire used-car market into a trivial split; multi-metric balancing across Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI stability, and minimum cluster size (`>= 3%`) yielded richer, operationally distinct segments.

### Comparison Across Representations & Algorithms at `k = 3`

| representation | algorithm | k | silhouette_score | davies_bouldin_index | calinski_harabasz_score | stability_ari_mean | min_cluster_share_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| numeric_only | MiniBatchKMeans | 3 | 0.4713 | 1.2103 | 6634.3560 | 0.5718 | 8.7675 |
| numeric_plus_compact_cat_no_model | MiniBatchKMeans | 3 | 0.4703 | 1.1286 | 6672.5063 | 0.5824 | 9.4235 |
| numeric_plus_weighted_brand_model | MiniBatchKMeans | 3 | 0.4700 | 1.1291 | 6665.1314 | 0.3770 | 9.4235 |
| numeric_plus_compact_cat_no_model | AgglomerativeWard | 3 | 0.4685 | 1.2083 | 1472.5246 | 0.9838 | 10.5000 |
| numeric_only | AgglomerativeWard | 3 | 0.4589 | 1.1094 | 1553.0167 | 0.8049 | 9.2333 |
| numeric_plus_weighted_brand_model | AgglomerativeWard | 3 | 0.4522 | 1.1192 | 1512.9719 | 0.9887 | 9.3333 |
| numeric_only | KMeans | 3 | 0.2512 | 1.3610 | 7146.9654 | 0.9874 | 20.7378 |
| numeric_plus_compact_cat_no_model | KMeans | 3 | 0.2418 | 1.4016 | 6921.2191 | 0.9946 | 20.7455 |
| numeric_plus_weighted_brand_model | KMeans | 3 | 0.2415 | 1.4031 | 6913.0670 | 0.9951 | 20.7455 |

## 3. Interpretable Segment Profiles (Post-Clustering Descriptive Target Only)

| cluster_id | descriptive_segment_label | n_vehicles | share_pct | median_vehicle_age | median_km_driven | median_engine | median_max_power | dominant_brands | dominant_fuel_type | dominant_transmission_type | post_hoc_median_selling_price_inr | post_hoc_iqr_selling_price_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Mid-Spec, Mid-Age (Petrol, Manual) | 10209 | 78.8 | 5.0 | 48000.0 | 1199.0 | 82.0 | Maruti (41%), Hyundai (24%), Honda (12%) | Petrol (59%) | Manual (87%) | 500000.0 | 325000.0 |
| 2 | Higher-Output / Larger-Engine, Older / Higher-Mileage (Diesel, Manual) | 1527 | 11.8 | 6.0 | 70765.0 | 2494.0 | 140.0 | Mahindra (46%), Toyota (41%), Tata (7%) | Diesel (99%) | Manual (81%) | 950000.0 | 800500.0 |
| 1 | Higher-Output / Larger-Engine, Mid-Age (Diesel, Automatic) | 1221 | 9.4 | 7.0 | 51000.0 | 1995.0 | 184.0 | BMW (30%), Mercedes-Benz (21%), Audi (11%) | Diesel (71%) | Automatic (89%) | 1750000.0 | 1800000.0 |

## 4. Visualization & Interpretation Caveat
- `reports/figures/clustering_silhouette_scores.png`
- `reports/figures/cluster_visualization.png` *(2D PCA projection is an illustrative visualization aid only and must not be interpreted as proof of hard natural cluster separation.)*
- `reports/figures/cluster_price_profiles.png`
