"""Unit and integration tests for Phase 07 Optuna objectives, search spaces, and studies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from cardekho.cleaning_rules import (
    DQ_FLAG_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
)
from cardekho.optimization import (
    build_optuna_optimization_report,
    generate_phase07_optuna_plots,
    run_optuna_study,
    run_phase07_config_comparison,
)
from cardekho.optuna_objectives import (
    SUPPORTED_OPTUNA_FAMILIES,
    build_phase07_config_comparison_specs,
    build_tuned_experiment_spec,
    create_cv_mae_objective,
    sample_hyperparameters,
    validate_sampled_params,
)


def _synthetic_train_df(n_rows: int = 55, seed: int = 42, id_offset: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "Toyota"], size=n_rows)
    models = rng.choice(["Swift", "i20", "City", "Innova"], size=n_rows)
    age = rng.integers(0, 12, size=n_rows)
    km = rng.integers(8_000, 120_000, size=n_rows)
    power = np.round(rng.uniform(68.0, 165.0, size=n_rows), 1)
    engine = rng.choice([1197, 1498, 1995], size=n_rows)
    mileage = np.round(rng.uniform(12.0, 24.0, size=n_rows), 2)
    seats = rng.choice([5.0, 7.0], size=n_rows)
    price = 360_000 + power * 4_300 - age * 29_000 - km * 0.8 + rng.normal(0, 18_000, n_rows)
    selling_price = np.maximum(np.round(price), 110_000).astype("int64")

    df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"cdk_opt_{i + id_offset:05d}" for i in range(n_rows)],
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
    df.loc[3, "seats"] = np.nan
    for flag in DQ_FLAG_COLUMNS:
        df[flag] = False
    return df


def _fast_sampler(family: str):
    """Tiny valid hyperparameters within official search bounds for fast synthetic testing."""

    def _sample(trial: optuna.Trial) -> dict[str, object]:
        if family == "XGBRegressor":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 300, 305),
                "max_depth": trial.suggest_int("max_depth", 3, 4),
                "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 3),
                "subsample": trial.suggest_float("subsample", 0.7, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 0.1, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            }
        if family == "CatBoostRegressor":
            return {
                "iterations": trial.suggest_int("iterations", 300, 302),
                "depth": trial.suggest_int("depth", 4, 4),
                "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 5.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 1.0),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
                "loss_function": trial.suggest_categorical("loss_function", ["RMSE"]),
            }
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 302),
            "max_depth": (
                None
                if trial.suggest_categorical("max_depth_choice", ["none", "bounded"]) == "none"
                else trial.suggest_int("max_depth_value", 5, 8)
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 5),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 3),
            "max_features": trial.suggest_float("max_features", 0.6, 0.9),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }

    return _sample


def test_search_space_sampling_and_boundary_validation() -> None:
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    for fam in SUPPORTED_OPTUNA_FAMILIES:
        trial = study.ask()
        params = sample_hyperparameters(trial, fam)
        validate_sampled_params(fam, params)

    # Out-of-bounds rejections
    bad_xgb = {
        "n_estimators": 50,  # below 300
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 2,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    }
    with pytest.raises(ValueError, match="outside"):
        validate_sampled_params("XGBRegressor", bad_xgb)

    bad_rf = {
        "n_estimators": 350,
        "max_depth": 99,  # above 40
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 0.8,
        "bootstrap": True,
    }
    with pytest.raises(ValueError, match="out of bounds"):
        validate_sampled_params("RandomForestRegressor", bad_rf)


def test_objective_rejects_leakage_and_enforces_train_only() -> None:
    train_df = _synthetic_train_df(n_rows=45)
    leaked = train_df.copy()
    leaked["extra_leak"] = 123
    with pytest.raises(ValueError, match="Expected exact 11 predictors"):
        create_cv_mae_objective(leaked, model_family="XGBRegressor")

    obj = create_cv_mae_objective(
        train_df,
        model_family="XGBRegressor",
        n_threads=1,
        sampler_override=_fast_sampler("XGBRegressor"),
    )
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(obj, n_trials=1)
    t = study.best_trial
    assert len(t.user_attrs["fold_maes"]) == 5
    assert t.user_attrs["cv_mae_mean"] == pytest.approx(float(np.mean(t.user_attrs["fold_maes"])))
    assert t.user_attrs["negative_pred_total"] == 0
    assert t.user_attrs["target_transform"] == "log1p"


def test_optuna_study_reproducibility_and_sqlite_resume(tmp_path: Path) -> None:
    train_df = _synthetic_train_df(n_rows=45, seed=7)
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"

    res_a = run_optuna_study(
        train_df,
        model_family="XGBRegressor",
        n_trials=3,
        storage_path=db_a,
        study_name="repro_xgb",
        seed=42,
        n_threads=1,
        use_pruner=False,
        enable_convergence_stop=False,
        sampler_override=_fast_sampler("XGBRegressor"),
    )
    res_b = run_optuna_study(
        train_df,
        model_family="XGBRegressor",
        n_trials=3,
        storage_path=db_b,
        study_name="repro_xgb",
        seed=42,
        n_threads=1,
        use_pruner=False,
        enable_convergence_stop=False,
        sampler_override=_fast_sampler("XGBRegressor"),
    )

    assert res_a["summary"]["best_cv_mae_mean"] == pytest.approx(
        res_b["summary"]["best_cv_mae_mean"]
    )
    assert res_a["summary"]["best_params"] == res_b["summary"]["best_params"]

    # Resume existing study with larger budget adds only remaining trials
    res_resumed = run_optuna_study(
        train_df,
        model_family="XGBRegressor",
        n_trials=4,
        storage_path=db_a,
        study_name="repro_xgb",
        seed=42,
        n_threads=1,
        use_pruner=False,
        enable_convergence_stop=False,
        sampler_override=_fast_sampler("XGBRegressor"),
    )
    assert res_resumed["summary"]["total_trials"] == 4
    assert res_resumed["summary"]["completed_trials"] == 4


def test_optuna_trial_failure_handling_records_fail_without_crashing(tmp_path: Path) -> None:
    train_df = _synthetic_train_df(n_rows=35)

    def _failing_then_ok(trial: optuna.Trial) -> dict[str, object]:
        if trial.number == 0:
            return {
                "n_estimators": 10,  # out of bounds -> ValueError inside objective
                "max_depth": 4,
                "learning_rate": 0.05,
                "min_child_weight": 1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.01,
                "reg_lambda": 1.0,
                "gamma": 0.0,
            }
        return _fast_sampler("XGBRegressor")(trial)

    res = run_optuna_study(
        train_df,
        model_family="XGBRegressor",
        n_trials=2,
        storage_path=tmp_path / "fail_test.db",
        use_pruner=False,
        enable_convergence_stop=False,
        n_threads=1,
        sampler_override=_failing_then_ok,
    )
    assert res["summary"]["failed_trials"] == 1
    assert res["summary"]["completed_trials"] == 1
    assert res["summary"]["best_trial_number"] == 1
    fail_row = res["trials_df"].loc[res["trials_df"]["trial_number"] == 0].iloc[0]
    assert fail_row["state"] == "FAIL"
    assert "outside" in fail_row["error_message"]


def test_tuned_spec_config_comparison_and_plots_on_synthetic_data(tmp_path: Path) -> None:
    train_df = _synthetic_train_df(n_rows=45, seed=13)
    res_xgb = run_optuna_study(
        train_df,
        model_family="XGBRegressor",
        n_trials=3,
        use_pruner=False,
        enable_convergence_stop=False,
        n_threads=1,
        sampler_override=_fast_sampler("XGBRegressor"),
    )
    spec = build_tuned_experiment_spec(
        experiment_id="SYN-XGB-TUNED",
        model_family="XGBRegressor",
        sampled_params=res_xgb["summary"]["best_params"],
        n_threads=1,
    )
    assert spec.model_family == "XGBRegressor"

    cfg_specs = build_phase07_config_comparison_specs(
        {"XGBRegressor": res_xgb["summary"]["best_params"]},
        n_threads=1,
    )
    assert any(s.experiment_id == "P07-CFG-XGB-BASE-LOG1P" for s in cfg_specs)

    cfg_df = run_phase07_config_comparison(
        train_df,
        {"XGBRegressor": res_xgb["summary"]["best_params"]},
        n_threads=1,
    )
    assert len(cfg_df) == 6
    assert (cfg_df["status"] == "SUCCESS").all()

    plots = generate_phase07_optuna_plots({"XGBRegressor": res_xgb}, tmp_path / "figs")
    assert plots["xgb_history"].exists()
    assert plots["parameter_importance"].exists()
    assert plots["parallel_coordinates"].exists()

    report_md = build_optuna_optimization_report(
        train_shape=train_df.shape,
        train_sha256="syn_train_sha",
        study_results={"XGBRegressor": res_xgb},
        config_comparison_df=cfg_df,
    )
    assert "not causal feature importance" in report_md.lower()
    assert "Phase 07 Optuna Hyperparameter Optimization Report" in report_md
