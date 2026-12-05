"""Unit, edge-case, leakage, and integration tests for Phase 05 feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.config import get_project_root
from cardekho.feature_engineering import (
    ALL_ENGINEERED_FEATURE_COLUMNS,
    DomainFeatureEngineer,
    build_feature_engineering_report,
    engineer_domain_features,
    summarize_engineered_features,
    validate_feature_engineering_input,
)


def _sample_predictor_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brand": ["Maruti", "Hyundai", "Honda", "Toyota"],
            "model": ["Swift", "i20", "City", "Fortuner"],
            "vehicle_age": [0, 5, 10, 4],
            "km_driven": [1000, 50000, 120000, 40000],
            "seller_type": ["Dealer", "Individual", "Dealer", "Trustmark Dealer"],
            "fuel_type": ["Petrol", "Diesel", "Petrol", "Diesel"],
            "transmission_type": ["Manual", "Manual", "Automatic", "Automatic"],
            "mileage": [21.0, 22.5, 17.8, 14.2],
            "engine": [1197, 1396, 1498, 2755],
            "max_power": [82.0, 88.7, 117.3, 174.5],
            "seats": [5.0, 5.0, np.nan, 7.0],
        }
    )


def test_domain_feature_engineer_calculations_and_edge_cases() -> None:
    df = _sample_predictor_frame()
    original_snapshot = df.copy(deep=True)

    transformer = DomainFeatureEngineer()
    y_ignored = pd.Series([400_000, 600_000, 900_000, 2_500_000], name="selling_price")
    out = transformer.fit_transform(df, y_ignored)

    # Input DataFrame must never be mutated
    pd.testing.assert_frame_equal(df, original_snapshot)

    expected_cols = [*DOMAIN_FEATURE_COLUMNS, *ALL_ENGINEERED_FEATURE_COLUMNS]
    assert list(out.columns) == expected_cols
    assert list(transformer.get_feature_names_out()) == expected_cols

    # Row 0 has vehicle_age == 0 -> km_per_year must be NaN (never inf or 0)
    assert np.isnan(out.loc[0, "km_per_year"])
    assert np.isclose(out.loc[1, "km_per_year"], 50000 / 5)
    assert np.isclose(out.loc[2, "km_per_year"], 120000 / 10)

    # log1p features preserve raw columns and match np.log1p exactly
    assert np.isclose(out.loc[1, "log1p_km_driven"], np.log1p(50000.0))
    assert np.isclose(out.loc[1, "log1p_engine"], np.log1p(1396.0))
    assert np.isclose(out.loc[1, "log1p_max_power"], np.log1p(88.7))
    assert out["km_driven"].equals(df["km_driven"])

    # Interaction & ratio checks
    assert np.isclose(out.loc[1, "age_x_km"], 5 * 50000)
    assert np.isclose(out.loc[3, "power_to_engine_ratio"], 174.5 / 2755)

    # Pre-existing NaN in seats propagates cleanly without silent global imputation
    assert np.isnan(out.loc[2, "seats"])


def test_domain_feature_engineer_nan_and_zero_engine_propagation() -> None:
    df = _sample_predictor_frame()
    df.loc[1, "km_driven"] = np.nan
    df.loc[2, "engine"] = 0
    df.loc[3, "max_power"] = np.nan

    out = engineer_domain_features(df, keep_original_features=False)
    assert list(out.columns) == list(ALL_ENGINEERED_FEATURE_COLUMNS)
    assert np.isnan(out.loc[1, "km_per_year"])
    assert np.isnan(out.loc[1, "log1p_km_driven"])
    assert np.isnan(out.loc[1, "age_x_km"])
    assert np.isnan(out.loc[2, "power_to_engine_ratio"])
    assert np.isnan(out.loc[3, "log1p_max_power"])
    assert np.isnan(out.loc[3, "power_to_engine_ratio"])


@pytest.mark.parametrize(
    "bad_col,bad_val",
    [
        ("km_driven", -1),
        ("vehicle_age", -2),
        ("engine", -100),
        ("max_power", -5.0),
        ("mileage", np.inf),
    ],
)
def test_feature_engineering_rejects_negative_and_non_finite(bad_col: str, bad_val: float) -> None:
    df = _sample_predictor_frame()
    df.loc[0, bad_col] = bad_val
    with pytest.raises(ValueError):
        validate_feature_engineering_input(df)


@pytest.mark.parametrize(
    "forbidden_col",
    [
        "selling_price",
        "record_id",
        "Unnamed: 0",
        "car_name",
        "dq_flag_age_zero_high_km",
        "dq_flag_km_eq_selling_price",
    ],
)
def test_feature_engineering_rejects_forbidden_or_leakage_columns(forbidden_col: str) -> None:
    df = _sample_predictor_frame()
    df[forbidden_col] = 1
    with pytest.raises(ValueError, match="Forbidden|Diagnostic|Target"):
        DomainFeatureEngineer().fit(df)


def test_feature_engineering_clone_determinism_and_error_contracts() -> None:
    df = _sample_predictor_frame()
    eng = DomainFeatureEngineer(include_age_km_interaction=False)
    cloned = clone(eng)

    with pytest.raises(RuntimeError, match="fitted"):
        cloned.transform(df)
    with pytest.raises(RuntimeError, match="fitted"):
        cloned.get_feature_names_out()

    out_1 = eng.fit_transform(df)
    out_2 = cloned.fit_transform(df)
    pd.testing.assert_frame_equal(out_1, out_2)
    assert "age_x_km" not in out_1.columns

    # Column order mismatch at transform time raises explicitly
    reordered = df[list(reversed(df.columns))]
    with pytest.raises(ValueError, match="do not match fit"):
        eng.transform(reordered)

    # Wrong dtype raises TypeError
    bad_dtype = df.copy()
    bad_dtype["engine"] = "bad"
    with pytest.raises(TypeError, match="numeric dtype"):
        validate_feature_engineering_input(bad_dtype)


def test_feature_engineering_real_train_partition_smoke() -> None:
    train_path = get_project_root() / "data" / "processed" / "train.csv"
    train_df = pd.read_csv(train_path)
    predictors = train_df[list(DOMAIN_FEATURE_COLUMNS)].copy()

    engineered = engineer_domain_features(predictors)
    summary = summarize_engineered_features(engineered)
    report_md = build_feature_engineering_report(train_df, engineered, summary)

    assert len(engineered) == len(train_df)
    assert int(engineered["seats"].isna().sum()) == 2
    assert int(engineered["km_per_year"].isna().sum()) == int((train_df["vehicle_age"] == 0).sum())
    assert "Engineered Feature Catalog" in report_md
    assert "km_per_year" in summary["feature"].tolist()
