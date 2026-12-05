"""Unit, leakage-isolation, and CV tests for Phase 05 preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.config import get_project_root
from cardekho.preprocessing import (
    PREPROCESSING_CONFIG_SPECS,
    QuantileOutlierClipper,
    StrictColumnValidator,
    analyze_categorical_cardinality,
    build_categorical_pipeline,
    build_named_preprocessing_pipeline,
    build_numeric_pipeline,
    build_preprocessing_report,
    run_preprocessing_experiments,
)


def _synthetic_predictor_df(n_rows: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "BMW", "RareLux"], size=n_rows)
    models = rng.choice(["Swift", "i20", "City", "X1", "Phantom"], size=n_rows)
    df = pd.DataFrame(
        {
            "brand": brands,
            "model": models,
            "vehicle_age": rng.integers(0, 15, size=n_rows),
            "km_driven": rng.integers(5_000, 150_000, size=n_rows),
            "seller_type": rng.choice(["Dealer", "Individual", "Trustmark Dealer"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel", "CNG"], size=n_rows),
            "transmission_type": rng.choice(["Manual", "Automatic"], size=n_rows),
            "mileage": np.round(rng.uniform(10.0, 26.0, size=n_rows), 2),
            "engine": rng.choice([998, 1197, 1498, 1995], size=n_rows),
            "max_power": np.round(rng.uniform(60.0, 190.0, size=n_rows), 1),
            "seats": rng.choice([5.0, 7.0], size=n_rows),
        }
    )
    df.loc[2, "seats"] = np.nan
    df.loc[0, "vehicle_age"] = 0
    return df


def test_numeric_pipelines_scaling_indicators_and_all_missing_column() -> None:
    x_tr = pd.DataFrame(
        {
            "a": [10.0, 20.0, 30.0, np.nan],
            "b": [100.0, 200.0, 300.0, 400.0],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    x_va = pd.DataFrame(
        {
            "a": [np.nan, 40.0],
            "b": [np.nan, 500.0],
            "all_missing": [5.0, np.nan],
        }
    )

    pipe_ind = build_numeric_pipeline(add_missing_indicator=True, scaler="none")
    pipe_ind.fit(x_tr)
    va_out = pipe_ind.transform(x_va)
    # 3 kept columns (keep_empty_features=True) + missingness indicators ('a', 'all_missing')
    assert va_out.shape[0] == 2
    assert va_out.shape[1] >= 4
    assert not np.isnan(va_out).any()
    # Unseen NaN in column 'a' must use training median 20.0
    assert np.isclose(va_out[0, 0], 20.0)
    # Unseen NaN in column 'b' must use training median 250.0
    assert np.isclose(va_out[0, 1], 250.0)

    for scaler_name in ("standard", "robust"):
        p = build_numeric_pipeline(add_missing_indicator=False, scaler=scaler_name)
        tr_z = p.fit_transform(x_tr[["a", "b"]])
        va_z = p.transform(x_va[["a", "b"]])
        assert tr_z.shape == (4, 2)
        assert va_z.shape == (2, 2)
        assert not np.isnan(va_z).any()

    with pytest.raises(ValueError, match="Unsupported numeric scaler"):
        build_numeric_pipeline(scaler="minmax")


def test_strict_column_validator_refuses_extra_missing_and_forbidden_cols() -> None:
    df = _synthetic_predictor_df(12)
    validator = StrictColumnValidator()
    validator.fit(df)
    assert list(validator.get_feature_names_out()) == list(DOMAIN_FEATURE_COLUMNS)

    # Extra unexpected column must NEVER be silently dropped
    with pytest.raises(ValueError, match="Unexpected column"):
        validator.fit(df.assign(extra_col=1))

    # Missing column must raise
    with pytest.raises(ValueError, match="Missing required predictor"):
        validator.fit(df.drop(columns=["seats"]))

    # Target or diagnostic flags must raise
    with pytest.raises(ValueError, match="Forbidden"):
        validator.fit(df.assign(selling_price=500_000))
    with pytest.raises(ValueError, match="Forbidden"):
        validator.fit(df.assign(dq_flag_km_gt_500k=False))

    # Reordered columns at transform time must raise
    with pytest.raises(ValueError, match="Column order mismatch"):
        validator.transform(df[list(reversed(df.columns))])


def test_categorical_pipelines_unseen_missing_and_fold_rare_grouping() -> None:
    x_tr = pd.DataFrame(
        {
            "brand": ["Maruti", "Maruti", "Maruti", "Hyundai", "Hyundai", "Hyundai", "Ferrari"],
            "fuel_type": ["Petrol", "Petrol", "Diesel", "Petrol", "Diesel", "Petrol", np.nan],
        }
    )
    x_va = pd.DataFrame(
        {
            "brand": ["Maruti", "Porsche", np.nan],
            "fuel_type": ["Electric", "Petrol", np.nan],
        }
    )

    pipe_const = build_categorical_pipeline(
        impute_strategy="constant",
        fill_value="Unknown",
        ohe_handle_unknown="ignore",
        min_frequency=None,
    )
    pipe_const.fit(x_tr)
    va_const = pipe_const.transform(x_va)
    assert va_const.shape[0] == 3
    assert not np.isnan(va_const).any()
    # Unseen 'Porsche' and unseen 'Electric' produce valid zero-vector features without crash
    enc_names = list(pipe_const.named_steps["encoder"].get_feature_names_out())
    assert any("Unknown" in name for name in enc_names)

    pipe_rare = build_categorical_pipeline(
        impute_strategy="most_frequent",
        ohe_handle_unknown="ignore",
        min_frequency=3,
    )
    pipe_rare.fit(x_tr)
    va_rare = pipe_rare.transform(x_va)
    rare_names = list(pipe_rare.named_steps["encoder"].get_feature_names_out())
    assert any("infrequent" in name for name in rare_names)
    assert va_rare.shape == (3, len(rare_names))

    with pytest.raises(ValueError, match="Unsupported categorical impute"):
        build_categorical_pipeline(impute_strategy="median")


def test_quantile_outlier_clipper_fit_transform_bounds_and_leakage_safety() -> None:
    x_tr = pd.DataFrame(
        {
            "km_driven": [100.0, 10_000.0, 20_000.0, 30_000.0, 1_000_000.0],
            "seats": [5.0, 5.0, np.nan, 7.0, 5.0],
        }
    )
    x_va = pd.DataFrame(
        {
            "km_driven": [10.0, 5_000_000.0, np.nan],
            "seats": [5.0, 5.0, np.nan],
        }
    )
    snap_va = x_va.copy(deep=True)
    y_huge = pd.Series([999_999_999] * 5)

    clipper = QuantileOutlierClipper(
        lower_quantile=0.20,
        upper_quantile=0.80,
        columns=("km_driven",),
    )
    clipper.fit(x_tr, y_huge)
    clipped_va = clipper.transform(x_va)

    pd.testing.assert_frame_equal(x_va, snap_va)
    assert len(clipped_va) == len(x_va)  # Never deletes rows
    assert np.isnan(clipped_va.loc[2, "km_driven"])
    assert np.isclose(clipped_va.loc[0, "km_driven"], clipper.lower_bounds_["km_driven"])
    assert np.isclose(clipped_va.loc[1, "km_driven"], clipper.upper_bounds_["km_driven"])
    # Bounds must come from x_tr, independent of huge validation outlier or y
    assert clipper.upper_bounds_["km_driven"] < 1_000_000.0

    with pytest.raises(ValueError, match="Clip quantiles"):
        QuantileOutlierClipper(lower_quantile=0.9, upper_quantile=0.1).fit(x_tr)


def test_all_named_configs_clone_determinism_fold_isolation_and_regressor_compat() -> None:
    df = _synthetic_predictor_df(60, seed=7)
    y = pd.Series(np.linspace(300_000, 1_500_000, len(df)), name="selling_price")

    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    train_idx_1, val_idx_1 = next(splitter.split(df))

    for cfg_name in PREPROCESSING_CONFIG_SPECS:
        pipe = build_named_preprocessing_pipeline(cfg_name)
        pipe_clone = clone(pipe)

        x_tr = df.iloc[train_idx_1]
        x_va = df.iloc[val_idx_1]
        out_tr_1 = pipe.fit_transform(x_tr)
        out_va_1 = pipe.transform(x_va)
        out_tr_2 = pipe_clone.fit_transform(x_tr)

        assert out_tr_1.shape[1] == out_va_1.shape[1]
        assert not np.isnan(out_tr_1).any()
        assert not np.isnan(out_va_1).any()
        np.testing.assert_allclose(out_tr_1, out_tr_2)

    # Confirm fold-specific fitted statistics differ between Fold 1 and Fold 2
    folds = list(splitter.split(df))
    pipe_b1 = build_named_preprocessing_pipeline("config_b_standard").fit(df.iloc[folds[0][0]])
    pipe_b2 = build_named_preprocessing_pipeline("config_b_standard").fit(df.iloc[folds[1][0]])
    mean_1 = (
        pipe_b1.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["scaler"]
        .mean_
    )
    mean_2 = (
        pipe_b2.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["scaler"]
        .mean_
    )
    assert not np.allclose(mean_1, mean_2)

    # Full sklearn Pipeline(..., Ridge) end-to-end check on synthetic data only
    reg_pipe = Pipeline(
        steps=[
            ("prep", build_named_preprocessing_pipeline("config_i_engineered_standard")),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    reg_pipe.fit(df.iloc[train_idx_1], y.iloc[train_idx_1])
    preds = reg_pipe.predict(df.iloc[val_idx_1])
    assert preds.shape == (len(val_idx_1),)
    assert np.isfinite(preds).all()


def test_preprocessing_experiments_on_real_train_partition() -> None:
    train_path = get_project_root() / "data" / "processed" / "train.csv"
    train_df = pd.read_csv(train_path)

    cardinality = analyze_categorical_cardinality(train_df)
    assert set(cardinality["column"]) == {
        "brand",
        "model",
        "seller_type",
        "fuel_type",
        "transmission_type",
    }

    results = run_preprocessing_experiments(
        train_df,
        cv_splitter=KFold(n_splits=3, shuffle=True, random_state=42),
        config_names=(
            "config_a_baseline",
            "config_b_standard",
            "config_c_robust",
            "config_f_rare_grouped_ohe",
            "config_g_clipped_standard",
        ),
    )
    report_md = build_preprocessing_report(results, n_train_rows=len(train_df))
    assert "Experiment Register" in report_md
    assert "EXP-PRE-A" in report_md
    assert not results["clipping_impact_df"].empty
