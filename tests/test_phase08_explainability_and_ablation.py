"""Unit and contract tests for Phase 08 Workstreams 1-3 (SHAP, permutation, ablation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    compute_file_sha256,
)
from cardekho.explainability import (
    EXPECTED_FINAL_MODEL_SHA256,
    assert_non_test_path,
    build_phase08_data_access_audit,
    compute_diagnostic_permutation_importance,
    compute_shap_explanations,
    compute_shap_interaction_heuristics,
    generate_shap_figures,
    inspect_final_model_for_explainability,
    map_transformed_feature_to_raw_predictor,
    sample_shap_background_and_explanation,
    select_representative_waterfall_examples,
)
from cardekho.feature_ablation import (
    ABLATION_FEATURE_GROUPS,
    build_ablation_experiment_matrix,
    build_ablation_pipeline,
    run_single_ablation_experiment,
)
from cardekho.feature_engineering import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES
from cardekho.preprocessing import (
    StrictColumnValidator,
    build_categorical_pipeline,
    build_numeric_pipeline,
)
from cardekho.utils import get_project_root


def _make_synthetic_car_df(n_rows: int = 80, *, seed: int = 42, id_offset: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "Toyota"], size=n_rows)
    brand_to_models = {
        "Maruti": ["Swift", "Baleno"],
        "Hyundai": ["i20", "Creta"],
        "Honda": ["City", "Amaze"],
        "Toyota": ["Innova", "Fortuner"],
    }
    models = [rng.choice(brand_to_models[b]) for b in brands]
    age = rng.integers(1, 14, size=n_rows)
    km_driven = rng.integers(10_000, 140_000, size=n_rows)
    mileage = rng.uniform(11.0, 25.0, size=n_rows)
    engine = rng.choice([998.0, 1197.0, 1498.0, 1995.0], size=n_rows)
    max_power = engine / 16.0 + rng.normal(0.0, 5.0, size=n_rows)
    seats = rng.choice([5.0, 7.0], size=n_rows, p=[0.85, 0.15])
    seller_type = rng.choice(["Dealer", "Individual"], size=n_rows)
    fuel_type = rng.choice(["Petrol", "Diesel"], size=n_rows)
    transmission = rng.choice(["Manual", "Automatic"], size=n_rows)

    log_price = (
        12.7
        + 0.014 * max_power
        - 0.085 * age
        + np.where(transmission == "Automatic", 0.18, 0.0)
        + rng.normal(0.0, 0.08, size=n_rows)
    )
    selling_price = np.round(np.exp(log_price), -2)

    return pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"rec_{id_offset + i:04d}" for i in range(n_rows)],
            "brand": brands,
            "model": models,
            "vehicle_age": age,
            "km_driven": km_driven,
            "seller_type": seller_type,
            "fuel_type": fuel_type,
            "transmission_type": transmission,
            "mileage": np.round(mileage, 2),
            "engine": engine,
            "max_power": np.round(np.clip(max_power, 45.0, 220.0), 1),
            "seats": seats,
            TARGET_COLUMN: selling_price,
        }
    )


def _fit_synthetic_model_bundle(train_df: pd.DataFrame) -> dict[str, object]:
    col_tx = ColumnTransformer(
        transformers=[
            (
                "numeric",
                build_numeric_pipeline(add_missing_indicator=False, scaler="none"),
                list(BASE_NUMERIC_FEATURES),
            ),
            (
                "categorical",
                build_categorical_pipeline(
                    impute_strategy="most_frequent",
                    ohe_handle_unknown="ignore",
                    min_frequency=None,
                ),
                list(BASE_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    prep_pipe = Pipeline(
        steps=[
            ("validator", StrictColumnValidator(expected_columns=tuple(DOMAIN_FEATURE_COLUMNS))),
            ("preprocessor", col_tx),
        ]
    )
    est = XGBRegressor(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
    )
    inner = Pipeline(steps=[("prep", prep_pipe), ("regressor", est)])
    outer = TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)
    x_tr = train_df[list(DOMAIN_FEATURE_COLUMNS)]
    y_tr = train_df[TARGET_COLUMN]
    outer.fit(x_tr, y_tr)

    fitted_features = list(
        outer.regressor_.named_steps["prep"].named_steps["preprocessor"].get_feature_names_out()
    )
    return {
        "outer_model": outer,
        "inner_pipeline": outer.regressor_,
        "prep_pipeline": outer.regressor_.named_steps["prep"],
        "estimator": outer.regressor_.named_steps["regressor"],
        "fitted_feature_names": fitted_features,
    }


def test_assert_non_test_path_blocks_test_csv() -> None:
    with pytest.raises(PermissionError, match="strictly forbidden"):
        assert_non_test_path(Path("data/processed/test.csv"))
    with pytest.raises(PermissionError, match="strictly forbidden"):
        assert_non_test_path(Path("C:/tmp/TEST.CSV"))
    assert_non_test_path(Path("data/processed/train.csv"))
    assert_non_test_path(Path("data/processed/validation.csv"))


def test_final_model_read_only_hash_preserved() -> None:
    root = get_project_root()
    models_dir = root / "models"
    if not (models_dir / "final_model.joblib").exists():
        pytest.skip("final_model.joblib not present in environment")
    before_sha = compute_file_sha256(models_dir / "final_model.joblib")
    bundle = inspect_final_model_for_explainability(models_dir, verify_artifact_hash=True)
    after_sha = compute_file_sha256(models_dir / "final_model.joblib")
    assert before_sha == EXPECTED_FINAL_MODEL_SHA256
    assert after_sha == before_sha
    assert len(bundle["fitted_feature_names"]) == 167


def test_phase08_modules_contain_zero_test_csv_load_calls() -> None:
    root = get_project_root() / "src" / "cardekho"
    for mod_name in (
        "explainability.py",
        "feature_ablation.py",
        "clustering.py",
        "business_intelligence.py",
    ):
        source = (root / mod_name).read_text(encoding="utf-8")
        assert "read_csv" not in source or "test.csv" not in source.split("read_csv")[1][:40]
        assert "joblib.dump" not in source


def test_map_transformed_feature_to_raw_predictor() -> None:
    assert map_transformed_feature_to_raw_predictor("max_power") == "max_power"
    assert map_transformed_feature_to_raw_predictor("brand_Maruti") == "brand"
    assert (
        map_transformed_feature_to_raw_predictor("transmission_type_Manual") == "transmission_type"
    )
    with pytest.raises(ValueError, match="11 approved predictors"):
        map_transformed_feature_to_raw_predictor("selling_price")


def test_shap_explanations_additivity_alignment_and_figures(tmp_path: Path) -> None:
    df = _make_synthetic_car_df(n_rows=70, seed=42)
    bundle = _fit_synthetic_model_bundle(df)
    bg_df, exp_df = sample_shap_background_and_explanation(
        df, background_size=25, explain_size=30, random_state=42
    )
    assert len(bg_df) == 25
    assert len(exp_df) == 30
    assert set(bg_df[RECORD_ID_COLUMN]).isdisjoint(set(exp_df[RECORD_ID_COLUMN]))

    shap_res = compute_shap_explanations(bundle, bg_df, exp_df)
    sv = shap_res["shap_values"]
    assert sv.shape == (30, len(bundle["fitted_feature_names"]))
    assert np.isfinite(sv).all()
    assert shap_res["max_abs_log_diff"] <= 1e-3
    assert "log1p(selling_price)" in shap_res["output_scale"]

    grouped_df = shap_res["grouped_shap_df"]
    assert list(grouped_df.columns) == list(DOMAIN_FEATURE_COLUMNS)
    np.testing.assert_allclose(grouped_df.sum(axis=1).to_numpy(), sv.sum(axis=1), atol=1e-9)

    inter_df = compute_shap_interaction_heuristics(shap_res)
    assert len(inter_df) == 4
    examples = select_representative_waterfall_examples(exp_df, shap_res)
    assert len(examples) == 4
    fig_paths = generate_shap_figures(shap_res, inter_df, examples, tmp_path)
    for p in fig_paths.values():
        assert p.exists() and p.stat().st_size > 0

    with pytest.raises(ValueError, match="additivity check failed"):
        compute_shap_explanations(bundle, bg_df, exp_df, additivity_tolerance=1e-12)


def test_diagnostic_permutation_importance_is_reproducible(tmp_path: Path) -> None:
    train_df = _make_synthetic_car_df(n_rows=80, seed=11, id_offset=0)
    val_df = _make_synthetic_car_df(n_rows=40, seed=22, id_offset=1000)
    lock_payload = {
        "selected_experiment_id": "SYNTH-XGB",
        "model_family": "XGBRegressor",
        "model_variant": "xgb",
        "preprocessing_configuration": {"preprocessing_mode": "config_a_baseline"},
        "target_transformation": "log1p",
        "hyperparameters": {
            "n_estimators": 30,
            "max_depth": 3,
            "learning_rate": 0.12,
            "random_state": 42,
            "n_jobs": 1,
            "tree_method": "hist",
        },
    }
    res1 = compute_diagnostic_permutation_importance(
        lock_payload, train_df, val_df, n_repeats=4, random_state=42, figures_dir=tmp_path
    )
    res2 = compute_diagnostic_permutation_importance(
        lock_payload, train_df, val_df, n_repeats=4, random_state=42
    )
    pd.testing.assert_frame_equal(res1["permutation_df"], res2["permutation_df"])
    assert len(res1["permutation_df"]) == 11
    assert (tmp_path / "permutation_importance.png").exists()
    with pytest.raises(ValueError, match="n_repeats"):
        compute_diagnostic_permutation_importance(lock_payload, train_df, val_df, n_repeats=0)


def test_ablation_matrix_and_cv_consistency() -> None:
    specs = build_ablation_experiment_matrix()
    assert len(specs) == 5
    assert specs[0].experiment_id == "P08-ABL-ALL11"
    assert len(specs[0].included_features) == 11

    grouped_union = [f for cols in ABLATION_FEATURE_GROUPS.values() for f in cols]
    assert sorted(grouped_union) == sorted(DOMAIN_FEATURE_COLUMNS)
    for spec in specs[1:]:
        assert len(spec.included_features) + len(spec.removed_features) == 11
        assert set(spec.included_features).isdisjoint(set(spec.removed_features))

    lock_payload = {
        "selected_experiment_id": "SYNTH-XGB",
        "model_family": "XGBRegressor",
        "model_variant": "xgb",
        "preprocessing_configuration": {"preprocessing_mode": "config_a_baseline"},
        "target_transformation": "log1p",
        "hyperparameters": {
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.15,
            "random_state": 42,
            "n_jobs": 1,
            "tree_method": "hist",
        },
    }
    with pytest.raises(ValueError, match="Invalid ablation predictor"):
        build_ablation_pipeline(["brand", "selling_price"], lock_payload)

    train_df = _make_synthetic_car_df(n_rows=60, seed=7, id_offset=0)
    val_df = _make_synthetic_car_df(n_rows=30, seed=8, id_offset=500)
    row_a = run_single_ablation_experiment(
        specs[0], lock_payload, train_df, val_df, cv_splits=3, random_state=42
    )
    row_b = run_single_ablation_experiment(
        specs[1], lock_payload, train_df, val_df, cv_splits=3, random_state=42
    )
    assert row_a["n_included_features"] == 11
    assert np.isfinite(row_a["val_mae"])
    assert np.isfinite(row_b["cv_mae_mean"])


def test_data_access_audit_explicitly_excludes_test_csv() -> None:
    root = get_project_root()
    if not (root / "models" / "final_model.joblib").exists():
        pytest.skip("Repository artifacts not present")
    payload = build_phase08_data_access_audit(project_root=root)
    assert payload["test_csv_loaded_into_dataframe"] is False
    assert payload["test_csv_accessed_for_features_clusters_or_thresholds"] is False
    assert payload["protected_artifact_integrity"]["test_csv_sha256_intact"] is True
    assert payload["protected_artifact_integrity"]["final_model_unchanged"] is True
