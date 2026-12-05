"""Unit and contract tests for Phase 06 model registry and leakage-safe pipeline builder."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import (
    CATEGORICAL_DOMAIN_COLUMNS,
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
)
from cardekho.model_registry import (
    RANDOM_STATE,
    ModelExperimentSpec,
    build_estimator_from_spec,
    get_phase06_experiment_registry,
)
from cardekho.modeling import (
    NativeCategoricalPreprocessor,
    build_model_pipeline,
    build_preprocessing_for_mode,
    extract_fitted_feature_names,
)


def _synthetic_cleaned_df(n_rows: int = 60, seed: int = 42, id_offset: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "BMW", "RareLux"], size=n_rows)
    models = rng.choice(["Swift", "i20", "City", "X1", "Ghost"], size=n_rows)
    age = rng.integers(0, 14, size=n_rows)
    km = rng.integers(3_000, 140_000, size=n_rows)
    power = np.round(rng.uniform(60.0, 190.0, size=n_rows), 1)
    engine = rng.choice([998, 1197, 1498, 1995], size=n_rows)
    mileage = np.round(rng.uniform(11.0, 26.0, size=n_rows), 2)
    seats = rng.choice([5.0, 7.0], size=n_rows)
    base_price = 450_000 + power * 4_500 - age * 35_000 - km * 1.1 + rng.normal(0, 25_000, n_rows)
    selling_price = np.maximum(np.round(base_price), 95_000).astype("int64")

    df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"cdk_syn_{i + id_offset:05d}" for i in range(n_rows)],
            "brand": brands,
            "model": models,
            "vehicle_age": age,
            "km_driven": km,
            "seller_type": rng.choice(["Dealer", "Individual", "Trustmark Dealer"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel", "CNG"], size=n_rows),
            "transmission_type": rng.choice(["Manual", "Automatic"], size=n_rows),
            "mileage": mileage,
            "engine": engine,
            "max_power": power,
            "seats": seats,
            TARGET_COLUMN: selling_price,
        }
    )
    df.loc[0, "vehicle_age"] = 0
    df.loc[3, "seats"] = np.nan
    for flag in DQ_FLAG_COLUMNS:
        df[flag] = False
    return df


def test_registry_covers_all_seven_families_with_unique_ids_and_fixed_seeds() -> None:
    specs = get_phase06_experiment_registry()
    assert len(specs) >= 20
    ids = [s.experiment_id for s in specs]
    assert len(set(ids)) == len(ids)

    families = {s.model_family for s in specs}
    expected_families = {
        "DummyRegressor",
        "LinearRegression",
        "DecisionTreeRegressor",
        "RandomForestRegressor",
        "SVR",
        "XGBRegressor",
        "CatBoostRegressor",
    }
    assert families == expected_families

    for spec in specs:
        assert spec.target_transform in {"raw", "log1p"}
        params = spec.params_dict()
        if spec.model_family in {"DecisionTreeRegressor", "RandomForestRegressor", "XGBRegressor"}:
            assert params.get("random_state") == RANDOM_STATE
        if spec.model_family == "CatBoostRegressor":
            assert params.get("random_seed") == RANDOM_STATE
            assert params.get("allow_writing_files") is False


def test_all_registry_pipelines_build_and_clone_cleanly() -> None:
    specs = get_phase06_experiment_registry()
    for spec in specs:
        est = build_estimator_from_spec(spec)
        assert clone(est) is not None

        pipe = build_model_pipeline(spec)
        cloned = clone(pipe)
        if spec.target_transform == "log1p":
            assert isinstance(cloned, TransformedTargetRegressor)
            assert cloned.func is np.log1p
            assert cloned.inverse_func is np.expm1
        else:
            assert isinstance(cloned, Pipeline)


def test_unknown_family_and_preprocessing_mode_raise() -> None:
    bad_family = ModelExperimentSpec(
        experiment_id="BAD-1",
        model_family="UnknownRegressor",
        model_variant="Unknown",
        preprocessing_mode="config_a_baseline",
        target_transform="raw",
        estimator_params=(),
        rationale="test",
    )
    with pytest.raises(ValueError, match="Unsupported model_family"):
        build_estimator_from_spec(bad_family)

    with pytest.raises(ValueError, match="Unknown preprocessing_mode"):
        build_preprocessing_for_mode("nonexistent_mode")

    bad_ttr = ModelExperimentSpec(
        experiment_id="BAD-2",
        model_family="DummyRegressor",
        model_variant="Dummy",
        preprocessing_mode="config_a_baseline",
        target_transform="sqrt",
        estimator_params=(("strategy", "median"),),
        rationale="test",
    )
    with pytest.raises(ValueError, match="Unsupported target_transform"):
        build_model_pipeline(bad_ttr)


def test_native_categorical_preprocessor_handles_missing_and_preserves_strings() -> None:
    df = _synthetic_cleaned_df(n_rows=40, seed=11)
    x_df = df.loc[:, list(DOMAIN_FEATURE_COLUMNS)].copy()
    x_df.loc[5, "brand"] = np.nan

    prep = NativeCategoricalPreprocessor(
        include_feature_engineering=True,
        include_log_features=False,
    )
    out = prep.fit_transform(x_df.iloc[:30])
    out_val = prep.transform(x_df.iloc[30:])

    assert isinstance(out, pd.DataFrame)
    assert out_val.isna().sum().sum() == 0
    for cat_col in CATEGORICAL_DOMAIN_COLUMNS:
        assert pd.api.types.is_string_dtype(out_val[cat_col]) or pd.api.types.is_object_dtype(
            out_val[cat_col]
        )
    assert "km_per_year" in out_val.columns
    assert "log1p_km_driven" not in out_val.columns


def test_log1p_target_wrapper_and_feature_name_extraction_roundtrip(tmp_path: Path) -> None:
    df = _synthetic_cleaned_df(n_rows=50, seed=7)
    x_df = df.loc[:, list(DOMAIN_FEATURE_COLUMNS)]
    y_df = df[TARGET_COLUMN]

    fast_specs = (
        ModelExperimentSpec(
            experiment_id="FAST-LIN-LOG1P",
            model_family="LinearRegression",
            model_variant="Linear",
            preprocessing_mode="engineered_no_log1p_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="fast log1p roundtrip",
        ),
        ModelExperimentSpec(
            experiment_id="FAST-CAT-NATIVE-LOG1P",
            model_family="CatBoostRegressor",
            model_variant="CatBoostFast",
            preprocessing_mode="native_catboost_engineered_no_log1p",
            target_transform="log1p",
            estimator_params=(
                ("iterations", 15),
                ("depth", 3),
                ("learning_rate", 0.1),
                ("loss_function", "RMSE"),
                ("random_seed", RANDOM_STATE),
                ("verbose", 0),
                ("allow_writing_files", False),
                ("cat_features", CATEGORICAL_DOMAIN_COLUMNS),
            ),
            rationale="fast native catboost roundtrip",
        ),
    )

    for spec in fast_specs:
        model = build_model_pipeline(spec)
        model.fit(x_df, y_df)
        preds = np.asarray(model.predict(x_df), dtype=np.float64)
        assert preds.shape == (len(df),)
        assert np.isfinite(preds).all()
        assert np.all(preds > 0.0)

        names = extract_fitted_feature_names(model)
        assert len(names) > 0

        # Serialization roundtrip
        model_path = tmp_path / f"{spec.experiment_id}.joblib"
        meta_path = tmp_path / f"{spec.experiment_id}.json"
        joblib.dump(model, model_path)
        meta_path.write_text(json.dumps({"features": names}), encoding="utf-8")

        loaded = joblib.load(model_path)
        loaded_preds = np.asarray(loaded.predict(x_df), dtype=np.float64)
        np.testing.assert_allclose(preds, loaded_preds, rtol=1e-12, atol=1e-9)
        assert json.loads(meta_path.read_text(encoding="utf-8"))["features"] == names


def test_pca_numeric_95_plus_ohe_mode_reduces_numeric_only_and_isolates_folds() -> None:
    df = _synthetic_cleaned_df(n_rows=60, seed=19)
    x_df = df.loc[:, list(DOMAIN_FEATURE_COLUMNS)]
    p1 = build_preprocessing_for_mode("pca_numeric_95_plus_ohe")
    p2 = clone(p1)

    p1.fit(x_df.iloc[:30])
    p2.fit(x_df.iloc[30:])
    scaler1 = (
        p1.named_steps["preprocessor"].named_transformers_["numeric_pca"].named_steps["scaler"]
    )
    scaler2 = (
        p2.named_steps["preprocessor"].named_transformers_["numeric_pca"].named_steps["scaler"]
    )
    assert not np.allclose(scaler1.mean_, scaler2.mean_)
    out = p1.transform(x_df.iloc[30:])
    assert out.shape[0] == 30
