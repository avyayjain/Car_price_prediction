"""Unit, numerical-only enforcement, and CV isolation tests for Phase 05 PCA module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from cardekho.config import get_project_root
from cardekho.dimensionality_reduction import (
    _validate_pca_numeric_columns,
    build_dimensionality_reduction_report,
    build_numerical_pca_pipeline,
    run_pca_experiments,
)


def _synthetic_pca_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    power = np.round(rng.uniform(55.0, 220.0, size=n_rows), 1)
    engine = (power * 14.0 + rng.normal(0, 40, size=n_rows)).clip(790, 4000).astype(int)
    df = pd.DataFrame(
        {
            "record_id": [f"cdk_{i:016x}" for i in range(n_rows)],
            "brand": rng.choice(["Maruti", "Hyundai", "BMW"], size=n_rows),
            "model": rng.choice(["Swift", "i20", "X1"], size=n_rows),
            "vehicle_age": rng.integers(0, 15, size=n_rows),
            "km_driven": rng.integers(5_000, 150_000, size=n_rows),
            "seller_type": rng.choice(["Dealer", "Individual"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel"], size=n_rows),
            "transmission_type": rng.choice(["Manual", "Automatic"], size=n_rows),
            "mileage": np.round(rng.uniform(11.0, 25.0, size=n_rows), 2),
            "engine": engine,
            "max_power": power,
            "seats": rng.choice([5.0, 7.0], size=n_rows),
            "selling_price": rng.integers(200_000, 2_500_000, size=n_rows),
            "dq_flag_km_gt_500k": [False] * n_rows,
        }
    )
    df.loc[0, "vehicle_age"] = 0  # Generates NaN km_per_year when engineered
    df.loc[3, "seats"] = np.nan
    return df


def test_validate_pca_numeric_columns_enforces_numeric_only() -> None:
    with pytest.raises(ValueError, match="at least one numerical feature"):
        _validate_pca_numeric_columns([])
    with pytest.raises(ValueError, match="numerical features ONLY"):
        _validate_pca_numeric_columns(["vehicle_age", "brand"])
    with pytest.raises(ValueError, match="Forbidden non-predictor"):
        _validate_pca_numeric_columns(["vehicle_age", "selling_price"])
    with pytest.raises(ValueError, match="Forbidden non-predictor"):
        _validate_pca_numeric_columns(["vehicle_age", "dq_flag_electric_review"])


def test_pca_pipeline_variants_clone_determinism_and_fold_isolation() -> None:
    df = _synthetic_pca_df(80)
    x_df = df.drop(columns=["record_id", "selling_price", "dq_flag_km_gt_500k"])

    # no_pca baseline keeps exact 6 numeric columns (excludes all 5 categoricals)
    base_pipe = build_numerical_pca_pipeline(n_components=None, include_feature_engineering=False)
    z_base = base_pipe.fit_transform(x_df)
    assert z_base.shape == (len(x_df), 6)
    assert not np.isnan(z_base).any()

    # Variance thresholds 0.90, 0.95, 0.99 with engineered features (12 numeric columns)
    for thresh in (0.90, 0.95, 0.99):
        pca_pipe = build_numerical_pca_pipeline(
            n_components=thresh,
            include_feature_engineering=True,
            random_state=42,
        )
        cloned = clone(pca_pipe)
        z_1 = pca_pipe.fit_transform(x_df)
        z_2 = cloned.fit_transform(x_df)
        np.testing.assert_allclose(z_1, z_2)
        assert not np.isnan(z_1).any()
        assert 1 <= z_1.shape[1] <= 12
        cum_var = float(np.sum(pca_pipe.named_steps["pca"].explained_variance_ratio_))
        assert cum_var >= thresh

    # Confirm fold-specific scaler and PCA statistics differ across folds
    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(x_df))
    p_fold1 = build_numerical_pca_pipeline(n_components=0.95).fit(x_df.iloc[folds[0][0]])
    p_fold2 = build_numerical_pca_pipeline(n_components=0.95).fit(x_df.iloc[folds[1][0]])
    scaler_1 = (
        p_fold1.named_steps["numeric_prep"]
        .named_transformers_["numeric_only"]
        .named_steps["scaler"]
    )
    scaler_2 = (
        p_fold2.named_steps["numeric_prep"]
        .named_transformers_["numeric_only"]
        .named_steps["scaler"]
    )
    assert not np.allclose(scaler_1.mean_, scaler_2.mean_)
    assert not np.allclose(
        p_fold1.named_steps["pca"].explained_variance_ratio_,
        p_fold2.named_steps["pca"].explained_variance_ratio_,
    )

    with pytest.raises(TypeError, match="boolean"):
        build_numerical_pca_pipeline(n_components=True)
    with pytest.raises(ValueError, match="Float variance-threshold"):
        build_numerical_pca_pipeline(n_components=1.5)
    with pytest.raises(ValueError, match="Integer n_components"):
        build_numerical_pca_pipeline(n_components=0)


def test_run_pca_experiments_real_train_partition_smoke() -> None:
    train_path = get_project_root() / "data" / "processed" / "train.csv"
    train_df = pd.read_csv(train_path)

    results = run_pca_experiments(
        train_df,
        cv_splitter=KFold(n_splits=3, shuffle=True, random_state=42),
        variance_thresholds=(0.90, 0.95, 0.99),
        include_engineered_options=(False, True),
        random_state=42,
    )
    exp_df = results["experiments_df"]
    assert "no_pca" in set(exp_df["config"])
    assert "pca_var_0.95" in set(exp_df["config"])
    assert not results["loadings_df"].empty

    report_md = build_dimensionality_reduction_report(results, n_train_rows=len(train_df))
    assert "Does PCA Meaningfully Reduce the Numerical Space?" in report_md
    assert "no_pca" in report_md
