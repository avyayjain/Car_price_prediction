"""Unit, stability, leakage-safety, and CV tests for Phase 05 feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from cardekho.config import get_project_root
from cardekho.feature_selection import (
    build_feature_selection_pipeline,
    build_feature_selection_report,
    compute_pairwise_jaccard,
    deterministic_mutual_info_regression,
    run_feature_selection_experiments,
)


def _synthetic_selection_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(1, 14, size=n_rows)
    km = rng.integers(5_000, 140_000, size=n_rows)
    power = np.round(rng.uniform(55.0, 220.0, size=n_rows), 1)
    engine = (power * 15.0 + rng.normal(0, 50, size=n_rows)).clip(790, 4000).astype(int)
    mileage = np.round(rng.uniform(11.0, 25.0, size=n_rows), 2)
    seats = rng.choice([5.0, 7.0], size=n_rows)
    # Target driven strongly by power and age
    price = (300_000 + power * 9_500 - age * 35_000 + rng.normal(0, 15_000, size=n_rows)).clip(
        100_000
    )

    df = pd.DataFrame(
        {
            "record_id": [f"cdk_{i:016x}" for i in range(n_rows)],
            "brand": rng.choice(["Maruti", "Hyundai", "BMW"], size=n_rows),
            "model": rng.choice(["Swift", "i20", "X1"], size=n_rows),
            "vehicle_age": age,
            "km_driven": km,
            "seller_type": rng.choice(["Dealer", "Individual"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel"], size=n_rows),
            "transmission_type": ["Manual"] * n_rows,  # Constant column inside all rows
            "mileage": mileage,
            "engine": engine,
            "max_power": power,
            "seats": seats,
            "selling_price": price.astype(int),
            "dq_flag_km_eq_selling_price": [False] * n_rows,
        }
    )
    return df


def test_compute_pairwise_jaccard_exact() -> None:
    assert compute_pairwise_jaccard([{"a", "b"}]) == 1.0
    assert compute_pairwise_jaccard([set(), set()]) == 1.0
    # Pair(0,1): {a,b}&{b,c} = {b} / {a,b,c} = 1/3
    # Pair(0,2): {a,b}&{a,b} = 2/2 = 1.0
    # Pair(1,2): {b,c}&{a,b} = 1/3
    mean_j = compute_pairwise_jaccard([{"a", "b"}, {"b", "c"}, {"a", "b"}])
    assert np.isclose(mean_j, (1 / 3 + 1.0 + 1 / 3) / 3)


def test_feature_selection_pipeline_variants_clone_and_determinism() -> None:
    df = _synthetic_selection_df(60)
    x_df = df.drop(columns=["record_id", "selling_price", "dq_flag_km_eq_selling_price"])
    y = df["selling_price"].to_numpy(dtype=float)

    # VarianceThreshold drops constant column (transmission_type_Manual has variance 0)
    vt_pipe = build_feature_selection_pipeline(
        preprocessing_config="config_a_baseline",
        selector_method="variance_threshold",
        variance_threshold=0.0,
    )
    z_vt = vt_pipe.fit_transform(x_df, y)
    assert (
        z_vt.shape[1]
        < vt_pipe.named_steps["preprocessor"]
        .transform(vt_pipe.named_steps["validator"].transform(x_df))
        .shape[1]
    )

    # f_regression and mutual_info_regression deterministic + cloneable
    for method in ("f_regression", "mutual_info_regression"):
        p1 = build_feature_selection_pipeline(
            preprocessing_config="config_b_standard",
            selector_method=method,
            k=5,
            random_state=42,
        )
        p2 = clone(p1)
        out1 = p1.fit_transform(x_df, y)
        out2 = p2.fit_transform(x_df, y)
        assert out1.shape == (len(x_df), 5)
        np.testing.assert_allclose(out1, out2)

    # Validation checks
    with pytest.raises(ValueError, match="k must be >= 1"):
        build_feature_selection_pipeline(k=0)
    with pytest.raises(ValueError, match="variance_threshold"):
        build_feature_selection_pipeline(variance_threshold=-0.1)
    with pytest.raises(ValueError, match="Unsupported selector_method"):
        build_feature_selection_pipeline(selector_method="chi2")

    rng_x = np.random.default_rng(1).normal(size=(30, 3))
    rng_y = rng_x[:, 0] * 2.0
    mi_a = deterministic_mutual_info_regression(rng_x, rng_y, random_state=42)
    mi_b = deterministic_mutual_info_regression(rng_x, rng_y, random_state=42)
    np.testing.assert_allclose(mi_a, mi_b)


def test_run_feature_selection_experiments_fold_isolation_k_bounding_and_leakage_guard() -> None:
    df = _synthetic_selection_df(80)
    results = run_feature_selection_experiments(
        df,
        cv_splitter=KFold(n_splits=4, shuffle=True, random_state=42),
        preprocessing_config="config_b_standard",
        variance_thresholds=(0.0, 0.05),
        k_values=(3, 100),  # 100 > n_features tests explicit bounding to available dims
        random_state=42,
    )

    kbest_sum = results["kbest_summary_df"]
    freq_df = results["feature_frequency_df"]
    assert not kbest_sum.empty

    # Verify k=100 was bounded cleanly to available feature count
    k100_rows = kbest_sum.loc[kbest_sum["requested_k"] == 100]
    assert (k100_rows["effective_k_max"] < 100).all()
    assert (k100_rows["effective_k_max"] == k100_rows["mean_input_dim"]).all()

    # Forbidden/target columns must NEVER appear in selected features
    selected_names = set(freq_df["feature"].astype(str))
    assert "selling_price" not in selected_names
    assert "record_id" not in selected_names
    assert not any("dq_flag_" in name for name in selected_names)

    # Dominant signal max_power should appear consistently across folds for k=3
    f_k3 = freq_df.loc[(freq_df["method"] == "f_regression") & (freq_df["requested_k"] == 3)]
    assert "max_power" in set(f_k3["feature"])

    report_md = build_feature_selection_report(results, n_train_rows=len(df))
    assert "VarianceThreshold Results" in report_md
    assert "EXP-FS-F_REGRESSION-K3" in report_md


def test_feature_selection_real_train_partition_smoke() -> None:
    train_path = get_project_root() / "data" / "processed" / "train.csv"
    # Stratified sample from train.csv keeps CI test fast while exercising full feature space
    train_df = pd.read_csv(train_path).iloc[:600].copy()

    results = run_feature_selection_experiments(
        train_df,
        cv_splitter=KFold(n_splits=3, shuffle=True, random_state=42),
        preprocessing_config="config_i_engineered_standard",
        variance_thresholds=(0.0, 0.01),
        k_values=(10, 25),
        random_state=42,
    )
    report_md = build_feature_selection_report(results, n_train_rows=len(train_df))
    assert "SelectKBest Stability" in report_md
    assert not results["feature_frequency_df"].empty
