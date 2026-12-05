"""Unit, leakage-boundary, and integration tests for Phase 06 evaluation & experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
)
from cardekho.config import get_project_root
from cardekho.model_evaluation import (
    compute_mae,
    compute_mdape,
    compute_r2,
    compute_regression_metrics,
    compute_rmse,
    evaluate_experiment_cv,
    prepare_modeling_xy,
    validate_prediction_array,
    verify_train_validation_disjoint,
)
from cardekho.model_experiments import (
    PROVISIONAL_CANDIDATE_FILENAME,
    PROVISIONAL_METADATA_FILENAME,
    _build_experiment_log_dataframe,
    build_model_benchmark_report,
    build_model_selection_decision_report,
    generate_phase06_figures,
    run_phase06_cv_benchmark,
    run_phase06_validation_comparison,
    save_provisional_candidate,
    select_cv_shortlist,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec


def _synthetic_split_df(n_rows: int = 50, seed: int = 101, id_offset: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "Toyota"], size=n_rows)
    models = rng.choice(["Swift", "i20", "City", "Innova"], size=n_rows)
    age = rng.integers(1, 12, size=n_rows)
    km = rng.integers(10_000, 120_000, size=n_rows)
    power = np.round(rng.uniform(70.0, 150.0, size=n_rows), 1)
    engine = rng.choice([1197, 1498, 2393], size=n_rows)
    mileage = np.round(rng.uniform(12.0, 24.0, size=n_rows), 2)
    seats = rng.choice([5.0, 7.0], size=n_rows)
    price = 350_000 + power * 4_200 - age * 28_000 - km * 0.9 + rng.normal(0, 20_000, n_rows)
    selling_price = np.maximum(np.round(price), 120_000).astype("int64")

    df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"cdk_eval_{i + id_offset:05d}" for i in range(n_rows)],
            "brand": brands,
            "model": models,
            "vehicle_age": age,
            "km_driven": km,
            "seller_type": rng.choice(["Dealer", "Individual"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel"], size=n_rows),
            "transmission_type": rng.choice(["Manual", "Automatic"], size=n_rows),
            "mileage": mileage,
            "engine": engine,
            "max_power": power,
            "seats": seats,
            TARGET_COLUMN: selling_price,
        }
    )
    df.loc[2, "seats"] = np.nan
    for flag in DQ_FLAG_COLUMNS:
        df[flag] = False
    return df


def test_regression_metrics_match_hand_calculated_values() -> None:
    y_true = np.array([100_000.0, 200_000.0, 400_000.0])
    y_pred = np.array([110_000.0, 180_000.0, 440_000.0])
    # Abs errors: [10k, 20k, 40k] -> MAE = 70k / 3 = 23333.333333333332
    # Sq errors: [100e6, 400e6, 1600e6] -> MSE = 2100e6 / 3 = 700e6 -> RMSE = sqrt(700e6)
    # APE %: [10.0, 10.0, 10.0] -> MdAPE = 10.0
    assert compute_mae(y_true, y_pred) == pytest.approx(70_000.0 / 3.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt(700_000_000.0))
    assert compute_mdape(y_true, y_pred) == pytest.approx(10.0)
    expected_r2 = 1.0 - (2_100_000_000.0 / np.sum((y_true - np.mean(y_true)) ** 2))
    assert compute_r2(y_true, y_pred) == pytest.approx(expected_r2)

    summary = compute_regression_metrics(y_true, y_pred)
    assert summary["negative_pred_count"] == 0
    assert summary["min_pred_inr"] == 110_000.0


def test_negative_and_non_finite_prediction_handling() -> None:
    y_true = np.array([100_000.0, 200_000.0])
    y_neg = np.array([-25_000.0, 210_000.0])

    # Default preserves negative values without silent clamping and records diagnostics
    metrics = compute_regression_metrics(y_true, y_neg)
    assert metrics["negative_pred_count"] == 1
    assert metrics["min_pred_inr"] == -25_000.0
    assert metrics["mae"] == pytest.approx((125_000.0 + 10_000.0) / 2.0)

    with pytest.raises(ValueError, match="negative prediction"):
        validate_prediction_array(y_true, y_neg, allow_negative=False)

    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_prediction_array(y_true, np.array([100_000.0, np.nan]))

    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_prediction_array(y_true, np.array([np.inf, 200_000.0]))


def test_prepare_modeling_xy_blocks_diagnostic_and_extra_leakage_columns() -> None:
    df = _synthetic_split_df(n_rows=20)
    x_df, y_s, ids = prepare_modeling_xy(df)
    assert list(x_df.columns) == list(DOMAIN_FEATURE_COLUMNS)
    assert len(y_s) == 20
    assert ids is not None and ids.nunique() == 20

    leaked = df.copy()
    leaked["extra_target_proxy"] = leaked[TARGET_COLUMN] * 0.9
    with pytest.raises(ValueError, match="Expected exact 11 predictors"):
        prepare_modeling_xy(leaked)

    bad_target = df.copy()
    bad_target.loc[0, TARGET_COLUMN] = 0
    with pytest.raises(ValueError, match="strictly positive INR"):
        prepare_modeling_xy(bad_target)


def test_verify_train_validation_disjoint_rejects_overlap() -> None:
    train_df = _synthetic_split_df(n_rows=30, seed=1, id_offset=0)
    val_df = _synthetic_split_df(n_rows=15, seed=2, id_offset=100)
    verify_train_validation_disjoint(train_df, val_df)

    val_leaked = val_df.copy()
    val_leaked.iloc[0, val_leaked.columns.get_loc(RECORD_ID_COLUMN)] = train_df.iloc[0][
        RECORD_ID_COLUMN
    ]
    with pytest.raises(ValueError, match="Train/validation split leakage detected"):
        verify_train_validation_disjoint(train_df, val_leaked)


def test_cv_evaluation_is_deterministic_and_covers_all_oof_records() -> None:
    train_df = _synthetic_split_df(n_rows=45, seed=42, id_offset=0)
    spec = ModelExperimentSpec(
        experiment_id="TEST-LIN-LOG1P",
        model_family="LinearRegression",
        model_variant="LinearRegression",
        preprocessing_mode="config_b_standard",
        target_transform="log1p",
        estimator_params=(),
        rationale="deterministic cv check",
    )

    res_a = evaluate_experiment_cv(spec, train_df)
    res_b = evaluate_experiment_cv(spec, train_df)

    assert res_a["summary"]["status"] == "SUCCESS"
    assert res_a["summary"]["cv_mae_mean"] == pytest.approx(res_b["summary"]["cv_mae_mean"])
    assert res_a["summary"]["negative_pred_total"] == 0
    assert len(res_a["oof_df"]) == len(train_df)
    assert res_a["oof_df"][RECORD_ID_COLUMN].nunique() == len(train_df)
    np.testing.assert_allclose(
        res_a["oof_df"]["predicted_inr"].to_numpy(),
        res_b["oof_df"]["predicted_inr"].to_numpy(),
    )


def test_cv_evaluation_records_failure_cleanly_on_invalid_spec() -> None:
    train_df = _synthetic_split_df(n_rows=30, seed=5)
    failing_spec = ModelExperimentSpec(
        experiment_id="TEST-FAIL-DUMMY",
        model_family="DummyRegressor",
        model_variant="Dummy(constant_nan)",
        preprocessing_mode="config_a_baseline",
        target_transform="raw",
        estimator_params=(("strategy", "constant"), ("constant", float("nan"))),
        rationale="force non-finite prediction failure handling",
    )
    res = evaluate_experiment_cv(failing_spec, train_df)
    assert res["summary"]["status"] == "FAILED"
    assert (
        "non-finite" in res["summary"]["error_message"].lower() or res["summary"]["error_message"]
    )
    assert res["oof_df"].empty


def test_end_to_end_synthetic_shortlist_validation_and_provisional_save(tmp_path: Path) -> None:
    train_df = _synthetic_split_df(n_rows=60, seed=10, id_offset=0)
    val_df = _synthetic_split_df(n_rows=24, seed=20, id_offset=500)

    specs = (
        ModelExperimentSpec(
            experiment_id="P06-01-DUMMY-MEDIAN-RAW",
            model_family="DummyRegressor",
            model_variant="Dummy(median)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=(("strategy", "median"),),
            rationale="baseline",
            is_baseline=True,
        ),
        ModelExperimentSpec(
            experiment_id="SYN-LIN-LOG1P",
            model_family="LinearRegression",
            model_variant="Linear",
            preprocessing_mode="config_b_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="linear log1p",
        ),
        ModelExperimentSpec(
            experiment_id="SYN-RF-LOG1P",
            model_family="RandomForestRegressor",
            model_variant="RF(n=20)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=(
                ("n_estimators", 20),
                ("max_depth", 6),
                ("random_state", RANDOM_STATE),
                ("n_jobs", 1),
            ),
            rationale="rf log1p",
        ),
    )

    cv_out = run_phase06_cv_benchmark(train_df, specs=specs)
    assert len(cv_out["cv_summary_df"]) == 3
    shortlist_df = select_cv_shortlist(cv_out["cv_summary_df"], max_shortlist=3)
    assert "P06-01-DUMMY-MEDIAN-RAW" in set(shortlist_df["experiment_id"])
    assert "SYN-LIN-LOG1P" in set(shortlist_df["experiment_id"])
    assert "SYN-RF-LOG1P" in set(shortlist_df["experiment_id"])

    val_out = run_phase06_validation_comparison(
        shortlist_df,
        cv_out["specs_by_id"],
        train_df,
        val_df,
    )
    val_comp = val_out["val_comparison_df"]
    assert int(val_comp["is_provisional_champion"].sum()) == 1
    champ_row = val_comp.loc[val_comp["is_provisional_champion"]].iloc[0]
    champ_id = str(champ_row["experiment_id"])
    assert champ_id != "P06-01-DUMMY-MEDIAN-RAW"

    art_path, meta_path = save_provisional_candidate(
        cv_out["specs_by_id"][champ_id],
        val_out["fitted_models"][champ_id],
        train_sha256="dummy_train_sha",
        val_sha256="dummy_val_sha",
        val_row=champ_row,
        models_dir=tmp_path,
    )
    assert art_path.name == PROVISIONAL_CANDIDATE_FILENAME
    assert meta_path.name == PROVISIONAL_METADATA_FILENAME
    assert not (tmp_path / "final_model.joblib").exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["test_set_untouched"] is True
    assert meta["approved_input_predictors"] == list(DOMAIN_FEATURE_COLUMNS)


def test_real_train_and_validation_splits_are_disjoint_without_reading_test() -> None:
    root = get_project_root()
    train_path = root / "data" / "processed" / "train.csv"
    val_path = root / "data" / "processed" / "validation.csv"
    if not (train_path.exists() and val_path.exists()):
        pytest.skip("Processed splits unavailable in CI checkout.")
    train_df = pd.read_csv(train_path, usecols=[RECORD_ID_COLUMN])
    val_df = pd.read_csv(val_path, usecols=[RECORD_ID_COLUMN])
    verify_train_validation_disjoint(train_df, val_df)
    final_model_path = root / "models" / "final_model.joblib"
    lock_path = root / "models" / "model_selection_lock.json"
    if final_model_path.exists():
        assert lock_path.exists()


def test_reporting_and_figure_generation_on_synthetic_data(tmp_path: Path) -> None:
    train_df = _synthetic_split_df(n_rows=60, seed=10, id_offset=0)
    val_df = _synthetic_split_df(n_rows=24, seed=20, id_offset=500)
    specs = (
        ModelExperimentSpec(
            experiment_id="P06-01-DUMMY-MEDIAN-RAW",
            model_family="DummyRegressor",
            model_variant="Dummy(median)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=(("strategy", "median"),),
            rationale="baseline",
            is_baseline=True,
        ),
        ModelExperimentSpec(
            experiment_id="SYN-LIN-RAW",
            model_family="LinearRegression",
            model_variant="Linear",
            preprocessing_mode="config_b_standard",
            target_transform="raw",
            estimator_params=(),
            rationale="linear raw",
        ),
        ModelExperimentSpec(
            experiment_id="SYN-XGB-LOG1P",
            model_family="XGBRegressor",
            model_variant="XGB(n=20)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=(
                ("n_estimators", 20),
                ("max_depth", 3),
                ("random_state", RANDOM_STATE),
                ("n_jobs", 1),
                ("verbosity", 0),
            ),
            rationale="xgb log1p",
        ),
    )

    cv_out = run_phase06_cv_benchmark(train_df, specs=specs)
    shortlist_df = select_cv_shortlist(cv_out["cv_summary_df"], max_shortlist=3)
    val_out = run_phase06_validation_comparison(
        shortlist_df,
        cv_out["specs_by_id"],
        train_df,
        val_df,
    )
    val_comp = val_out["val_comparison_df"]
    champ_row = val_comp.loc[val_comp["is_provisional_champion"]].iloc[0]
    champ_id = str(champ_row["experiment_id"])
    art_path, meta_path = save_provisional_candidate(
        cv_out["specs_by_id"][champ_id],
        val_out["fitted_models"][champ_id],
        train_sha256="syn_train_sha",
        val_sha256="syn_val_sha",
        val_row=champ_row,
        models_dir=tmp_path,
    )

    exp_log = _build_experiment_log_dataframe(cv_out["cv_summary_df"], val_comp)
    assert len(exp_log) == len(cv_out["cv_summary_df"]) + len(val_comp)

    fig_paths = generate_phase06_figures(
        cv_out["cv_summary_df"],
        val_comp,
        val_out["val_predictions"],
        tmp_path / "figures",
    )
    assert set(fig_paths) == {"cv_mae", "cv_rmse", "actual_vs_predicted", "residual_analysis"}
    for path in fig_paths.values():
        assert path.exists() and path.stat().st_size > 0

    bench_md = build_model_benchmark_report(
        train_shape=train_df.shape,
        train_sha256="syn_train_sha",
        cv_summary_df=cv_out["cv_summary_df"],
        shortlist_df=shortlist_df,
    )
    dec_md = build_model_selection_decision_report(
        val_shape=val_df.shape,
        val_sha256="syn_val_sha",
        val_comparison_df=val_comp,
        val_predictions=val_out["val_predictions"],
        metadata_path=meta_path,
        artifact_path=art_path,
    )
    assert "Phase 06 Regression Model Benchmark Report" in bench_md
    assert "Provisional Champion Selection Decision" in dec_md
