"""Unit and contract tests for Phase 08 Workstreams 4-7 (clustering & business intelligence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardekho.business_intelligence import (
    analyze_adjusted_brand_resale,
    analyze_age_price_association,
    analyze_market_pricing_signals,
    assign_age_bucket,
    bootstrap_stat_ci,
    classify_pricing_deviations,
    validate_brand_model_combinations,
)
from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
)
from cardekho.clustering import (
    BlockWeightTransformer,
    build_cluster_profiles,
    build_clustering_preprocessor,
    build_clustering_report,
    evaluate_clustering_grid,
    generate_clustering_figures,
    select_best_clustering_configuration,
    validate_clustering_inputs,
)
from tests.test_phase08_explainability_and_ablation import (
    _fit_synthetic_model_bundle,
    _make_synthetic_car_df,
)


def test_clustering_strictly_excludes_target_ids_and_diagnostic_flags() -> None:
    df = _make_synthetic_car_df(n_rows=40, seed=55)
    df[RAW_INDEX_COLUMN] = np.arange(len(df))
    df[REDUNDANT_NAME_COLUMN] = df["brand"] + " " + df["model"]
    df["dq_flag_suspicious_mileage"] = False

    clean_x = validate_clustering_inputs(df)
    assert list(clean_x.columns) == list(DOMAIN_FEATURE_COLUMNS)
    assert TARGET_COLUMN not in clean_x.columns
    assert RECORD_ID_COLUMN not in clean_x.columns

    for bad_col in (
        TARGET_COLUMN,
        RAW_INDEX_COLUMN,
        RECORD_ID_COLUMN,
        REDUNDANT_NAME_COLUMN,
        "dq_flag_suspicious_mileage",
    ):
        with pytest.raises(ValueError, match="Forbidden column"):
            validate_clustering_inputs(df, feature_columns=[*DOMAIN_FEATURE_COLUMNS, bad_col])


def test_clustering_deterministic_grid_selection_profiles_and_caveat(tmp_path: Path) -> None:
    df = _make_synthetic_car_df(n_rows=90, seed=101)
    bw = BlockWeightTransformer(weight=0.8, normalize_by_sqrt_dim=True)
    scaled = bw.fit_transform(np.ones((5, 4)))
    np.testing.assert_allclose(scaled, np.full((5, 4), 0.4))

    for rep in (
        "numeric_plus_compact_cat_no_model",
        "numeric_plus_weighted_brand_model",
        "numeric_only",
    ):
        prep = build_clustering_preprocessor(rep)
        mat = prep.fit_transform(validate_clustering_inputs(df))
        assert mat.shape[0] == len(df)
        assert np.isfinite(mat).all()

    grid_a = evaluate_clustering_grid(
        df,
        k_values=(2, 3, 4),
        representations=("numeric_plus_compact_cat_no_model", "numeric_only"),
        random_state=42,
    )
    grid_b = evaluate_clustering_grid(
        df,
        k_values=(2, 3, 4),
        representations=("numeric_plus_compact_cat_no_model", "numeric_only"),
        random_state=42,
    )
    pd.testing.assert_frame_equal(
        grid_a["comparison_df"].drop(columns=["fit_time_sec"]),
        grid_b["comparison_df"].drop(columns=["fit_time_sec"]),
    )

    from sklearn.cluster import KMeans

    annotated_comp, selected = select_best_clustering_configuration(
        grid_a["comparison_df"], min_cluster_share_pct=3.0
    )
    chosen_mat = grid_a["matrices"][selected["representation"]]
    k_val = int(selected["k"])
    labels_a = KMeans(n_clusters=k_val, n_init=10, random_state=42).fit_predict(chosen_mat)
    labels_b = KMeans(n_clusters=k_val, n_init=10, random_state=42).fit_predict(
        grid_b["matrices"][selected["representation"]]
    )
    np.testing.assert_array_equal(labels_a, labels_b)

    profiled_df, profiles_df = build_cluster_profiles(df, labels_a)
    assert int(profiles_df["n_vehicles"].sum()) == len(df)
    assert "post_hoc_median_selling_price_inr" in profiles_df.columns

    fig_paths = generate_clustering_figures(
        annotated_comp,
        selected,
        chosen_mat,
        profiled_df,
        profiles_df,
        tmp_path,
        random_state=42,
    )
    for p in fig_paths.values():
        assert p.exists() and p.stat().st_size > 0

    report_md = build_clustering_report(
        annotated_comp, selected, profiles_df, n_non_test_rows=len(df)
    )
    assert "2D PCA projection is an illustrative" in report_md
    assert "selling_price" in report_md


def test_age_price_association_and_bootstrap_ci(tmp_path: Path) -> None:
    lo, hi = bootstrap_stat_ci([100.0, 200.0, 300.0, 400.0, 500.0], n_boot=100, random_state=42)
    assert 100.0 <= lo <= hi <= 500.0
    buckets = assign_age_bucket(pd.Series([0, 2, 3, 5, 6, 10, 11]))
    assert list(buckets.astype(str)) == [
        "0-2 yrs",
        "0-2 yrs",
        "3-5 yrs",
        "3-5 yrs",
        "6-10 yrs",
        "6-10 yrs",
        "11+ yrs",
    ]

    df = _make_synthetic_car_df(n_rows=80, seed=42)
    bundle = _fit_synthetic_model_bundle(df)
    res = analyze_age_price_association(
        df,
        bundle["outer_model"],
        reports_dir=tmp_path,
        figures_dir=tmp_path / "figs",
        reference_sample_size=30,
        n_boot=50,
    )
    assert res["spearman_rho"] < 0
    analysis_df = res["analysis_df"]
    pdp_rows = analysis_df.loc[analysis_df["analysis_level"] == "model_estimated_pdp_age"]
    assert not pdp_rows.empty
    assert (pdp_rows["median_ci95_low_inr"] <= pdp_rows["median_price_inr"]).all()
    assert (pdp_rows["median_price_inr"] <= pdp_rows["median_ci95_high_inr"]).all()
    assert (pdp_rows["mean_ci95_low_inr"] <= pdp_rows["mean_price_inr"]).all()
    assert (pdp_rows["mean_price_inr"] <= pdp_rows["mean_ci95_high_inr"]).all()
    assert (pdp_rows["q25_price_inr"] <= pdp_rows["median_price_inr"]).all()
    assert (pdp_rows["median_price_inr"] <= pdp_rows["q75_price_inr"]).all()
    # Mean bootstrap 95% CI must reflect uncertainty of the sample mean rather than raw quartiles
    mean_ci_width = pdp_rows["mean_ci95_high_inr"] - pdp_rows["mean_ci95_low_inr"]
    iqr_width = pdp_rows["q75_price_inr"] - pdp_rows["q25_price_inr"]
    assert not np.allclose(pdp_rows["mean_ci95_low_inr"], pdp_rows["q25_price_inr"])
    assert not np.allclose(pdp_rows["mean_ci95_high_inr"], pdp_rows["q75_price_inr"])
    assert (mean_ci_width <= iqr_width * 2.0 + 1e-6).all()

    assert (tmp_path / "age_price_analysis.csv").exists()
    report_txt = (tmp_path / "age_price_report.md").read_text(encoding="utf-8")
    assert "cross-sectional age-price" in report_txt
    assert "mean_ci95_low_inr" in report_txt
    assert (tmp_path / "figs" / "age_price_relationship.png").exists()


def test_brand_model_combination_validator_and_adjusted_resale(tmp_path: Path) -> None:
    valid_pairs = {("Maruti", "Swift"), ("Hyundai", "i20"), ("Honda", "City")}
    candidates = pd.DataFrame(
        {
            "brand": ["Maruti", "Hyundai", "Honda"],
            "model": ["Swift", "Swift", "City"],
        }
    )
    mask = validate_brand_model_combinations(candidates, valid_pairs)
    assert list(mask) == [True, False, True]

    df = _make_synthetic_car_df(n_rows=140, seed=99)
    bundle = _fit_synthetic_model_bundle(df)
    res = analyze_adjusted_brand_resale(
        df,
        bundle["outer_model"],
        min_brand_count=20,
        reference_size=40,
        n_boot=40,
        reports_dir=tmp_path,
        figures_dir=tmp_path / "figs",
    )
    brand_df = res["brand_df"]
    assert "meets_min_support_30" in brand_df.columns
    assert (tmp_path / "brand_resale_intelligence.csv").exists()
    assert (tmp_path / "brand_resale_report.md").exists()
    assert (tmp_path / "figs" / "brand_adjusted_price_comparison.png").exists()


def test_pricing_deviations_zero_guard_and_signal_classification(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="<= 0 INR"):
        classify_pricing_deviations([500_000.0, 400_000.0], [500_000.0, 0.0])
    with pytest.raises(ValueError, match="<= 0 INR"):
        classify_pricing_deviations([500_000.0], [-100.0])
    with pytest.raises(ValueError, match="finite values"):
        classify_pricing_deviations([500_000.0], [np.nan])

    signals = classify_pricing_deviations(
        actual_prices=[400_000.0, 500_000.0, 650_000.0, 300_000.0],
        predicted_prices=[500_000.0, 500_000.0, 500_000.0, 500_000.0],
    )
    assert list(signals["pricing_signal_label"]) == [
        "below_reference",
        "near_reference",
        "above_reference",
        "below_reference",
    ]
    assert list(signals["is_large_deviation"]) == [False, False, True, True]
    np.testing.assert_allclose(signals["pct_deviation"], [-20.0, 0.0, 30.0, -40.0])

    train_df = _make_synthetic_car_df(n_rows=60, seed=13, id_offset=0)
    val_df = _make_synthetic_car_df(n_rows=30, seed=14, id_offset=500)
    lock_payload = {
        "selected_experiment_id": "SYNTH-XGB",
        "model_family": "XGBRegressor",
        "model_variant": "xgb",
        "preprocessing_configuration": {"preprocessing_mode": "config_a_baseline"},
        "target_transformation": "log1p",
        "hyperparameters": {
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.12,
            "random_state": 42,
            "n_jobs": 1,
            "tree_method": "hist",
        },
    }
    out = analyze_market_pricing_signals(
        lock_payload,
        train_df,
        val_df,
        cv_splits=3,
        reports_dir=tmp_path,
        figures_dir=tmp_path / "figs",
    )
    sig_df = out["signals_df"]
    assert len(sig_df) == 90
    assert sig_df["record_id"].is_unique
    assert set(sig_df["partition"].unique()) == {"train_oof", "validation_diag"}
    assert (tmp_path / "market_pricing_signals.csv").exists()
    assert (tmp_path / "figs" / "price_deviation_distribution.png").exists()
