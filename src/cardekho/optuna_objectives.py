"""Optuna search spaces, fold-isolated CV objectives, and Phase 07 config experiments."""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from cardekho.cleaning_rules import CATEGORICAL_DOMAIN_COLUMNS, TARGET_COLUMN
from cardekho.logging_config import get_logger
from cardekho.model_evaluation import compute_regression_metrics, prepare_modeling_xy
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec
from cardekho.modeling import build_model_pipeline
from cardekho.splitting import create_training_cv_splitter

logger = get_logger(__name__)

OPTUNA_RANDOM_SEED = RANDOM_STATE
SAFE_CPU_THREADS = 4

SUPPORTED_OPTUNA_FAMILIES: tuple[str, ...] = (
    "XGBRegressor",
    "CatBoostRegressor",
    "RandomForestRegressor",
)

DEFAULT_PREPROCESSING_BY_FAMILY: dict[str, str] = {
    "XGBRegressor": "config_a_baseline",
    "CatBoostRegressor": "native_catboost_base",
    "RandomForestRegressor": "config_a_baseline",
}

DEFAULT_STUDY_BUDGETS: dict[str, int] = {
    "XGBRegressor": 60,
    # Adjusted from 60 to 30 due to measured 98s-290s per 5-fold CPU trial with native categoricals.
    "CatBoostRegressor": 30,
    "RandomForestRegressor": 40,
}


@dataclass(frozen=True)
class HyperparamSpec:
    """Bounded hyperparameter specification for validation, reporting, and Optuna sampling."""

    name: str
    kind: str  # "int", "float", "categorical"
    low: float | int | None = None
    high: float | int | None = None
    log: bool = False
    choices: tuple[Any, ...] = ()
    adjustment_note: str = "As specified in Phase 07 design"


XGBOOST_SEARCH_SPACE: tuple[HyperparamSpec, ...] = (
    HyperparamSpec("n_estimators", "int", low=300, high=1500),
    HyperparamSpec("max_depth", "int", low=3, high=10),
    HyperparamSpec("learning_rate", "float", low=0.01, high=0.20, log=True),
    HyperparamSpec("min_child_weight", "int", low=1, high=15),
    HyperparamSpec("subsample", "float", low=0.65, high=1.0),
    HyperparamSpec("colsample_bytree", "float", low=0.60, high=1.0),
    HyperparamSpec("reg_alpha", "float", low=1e-5, high=10.0, log=True),
    HyperparamSpec("reg_lambda", "float", low=0.1, high=20.0, log=True),
    HyperparamSpec("gamma", "float", low=0.0, high=5.0),
)

CATBOOST_SEARCH_SPACE: tuple[HyperparamSpec, ...] = (
    HyperparamSpec(
        "iterations",
        "int",
        low=300,
        high=700,
        adjustment_note=(
            "Upper bound tightened from 1500 -> 900 -> 700 based on measured 5-fold CPU trial "
            "runtimes (iterations=887, depth=6 required 290.4s for a single trial; budget adjusted "
            "to 30 trials). Higher learning_rate compensates within 300-700 trees."
        ),
    ),
    HyperparamSpec(
        "depth",
        "int",
        low=4,
        high=7,
        adjustment_note=(
            "Upper bound tightened from 10 -> 8 -> 7 based on empirical CPU benchmark "
            "(depth=8 required 177.5s at 525 trees and depth=7 required 205.9s at 574 trees; "
            "depth=6 outperformed depth=8 in initial trials while avoiding exponential leaves)."
        ),
    ),
    HyperparamSpec("learning_rate", "float", low=0.01, high=0.20, log=True),
    HyperparamSpec("l2_leaf_reg", "float", low=1.0, high=20.0, log=True),
    HyperparamSpec("random_strength", "float", low=0.0, high=3.0),
    HyperparamSpec(
        "bagging_temperature",
        "float",
        low=0.0,
        high=5.0,
        adjustment_note="Supported via default Bayesian bootstrap under RMSE regression loss.",
    ),
    HyperparamSpec(
        "loss_function",
        "categorical",
        choices=("RMSE",),
        adjustment_note=(
            "Fixed to RMSE in log1p target space for stability and Bayesian bootstrap."
        ),
    ),
)

RANDOM_FOREST_SEARCH_SPACE: tuple[HyperparamSpec, ...] = (
    HyperparamSpec(
        "n_estimators",
        "int",
        low=300,
        high=800,
        adjustment_note=(
            "Upper bound tightened from 1200 -> 800 based on measured 5-fold CPU runtime "
            "(1046-1173 trees took 80.6s-97.4s/trial over dense OHE features); 300-800 "
            "retains full bagging stability within CPU budget."
        ),
    ),
    HyperparamSpec(
        "max_depth_choice",
        "categorical",
        choices=("none", "bounded"),
        adjustment_note="Selects between unpruned None or bounded depth [5, 40].",
    ),
    HyperparamSpec(
        "max_depth_value",
        "int",
        low=5,
        high=40,
        adjustment_note="Sampled when max_depth_choice == 'bounded'.",
    ),
    HyperparamSpec("min_samples_split", "int", low=2, high=20),
    HyperparamSpec("min_samples_leaf", "int", low=1, high=10),
    HyperparamSpec(
        "max_features",
        "float",
        low=0.5,
        high=1.0,
        adjustment_note="Continuous fraction [0.5, 1.0] compatible with fANOVA importance.",
    ),
    HyperparamSpec("bootstrap", "categorical", choices=(True, False)),
)

SEARCH_SPACES_BY_FAMILY: dict[str, tuple[HyperparamSpec, ...]] = {
    "XGBRegressor": XGBOOST_SEARCH_SPACE,
    "CatBoostRegressor": CATBOOST_SEARCH_SPACE,
    "RandomForestRegressor": RANDOM_FOREST_SEARCH_SPACE,
}


def get_search_space_specs(model_family: str) -> tuple[HyperparamSpec, ...]:
    """Return the documented bounded search space for ``model_family``."""
    if model_family not in SEARCH_SPACES_BY_FAMILY:
        raise ValueError(
            f"Unsupported Optuna model_family '{model_family}'. "
            f"Expected one of {SUPPORTED_OPTUNA_FAMILIES}."
        )
    return SEARCH_SPACES_BY_FAMILY[model_family]


def validate_sampled_params(model_family: str, params: Mapping[str, Any]) -> None:
    """Assert that every sampled hyperparameter strictly obeys defined Phase 07 bounds."""
    specs = {spec.name: spec for spec in get_search_space_specs(model_family)}

    if model_family == "RandomForestRegressor":
        depth = params.get("max_depth")
        if depth is not None:
            depth_spec = specs["max_depth_value"]
            if not (int(depth_spec.low or 5) <= int(depth) <= int(depth_spec.high or 40)):
                raise ValueError(f"RandomForest max_depth {depth} out of bounds [5, 40].")

    for name, spec in specs.items():
        if model_family == "RandomForestRegressor" and name in {
            "max_depth_choice",
            "max_depth_value",
        }:
            continue
        if name not in params:
            raise ValueError(f"Missing required parameter '{name}' for {model_family}.")
        val = params[name]
        if spec.kind in {"int", "float"}:
            assert spec.low is not None and spec.high is not None
            if float(val) < float(spec.low) or float(val) > float(spec.high):
                raise ValueError(
                    f"Parameter {model_family}.{name}={val} outside [{spec.low}, {spec.high}]."
                )
        elif spec.kind == "categorical":
            if val not in spec.choices:
                raise ValueError(f"Parameter {model_family}.{name}={val} not in {spec.choices}.")


def sample_hyperparameters(
    trial: optuna.Trial,
    model_family: str,
) -> dict[str, Any]:
    """Sample bounded hyperparameters from ``trial`` for ``model_family``."""
    specs = {spec.name: spec for spec in get_search_space_specs(model_family)}

    def _suggest(name: str) -> Any:
        sp = specs[name]
        if sp.kind == "int":
            assert sp.low is not None and sp.high is not None
            return trial.suggest_int(name, int(sp.low), int(sp.high), log=sp.log)
        if sp.kind == "float":
            assert sp.low is not None and sp.high is not None
            return trial.suggest_float(name, float(sp.low), float(sp.high), log=sp.log)
        if sp.kind == "categorical":
            return trial.suggest_categorical(name, list(sp.choices))
        raise ValueError(f"Unsupported HyperparamSpec kind '{sp.kind}'.")

    if model_family in {"XGBRegressor", "CatBoostRegressor"}:
        sampled: dict[str, Any] = {name: _suggest(name) for name in specs}
    elif model_family == "RandomForestRegressor":
        depth_mode = _suggest("max_depth_choice")
        max_depth = None if depth_mode == "none" else _suggest("max_depth_value")
        sampled = {
            "n_estimators": _suggest("n_estimators"),
            "max_depth": max_depth,
            "min_samples_split": _suggest("min_samples_split"),
            "min_samples_leaf": _suggest("min_samples_leaf"),
            "max_features": _suggest("max_features"),
            "bootstrap": _suggest("bootstrap"),
        }
    else:
        raise ValueError(f"Unsupported model_family '{model_family}'.")

    validate_sampled_params(model_family, sampled)
    return sampled


def reconstruct_params_from_trial(
    model_family: str,
    trial_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconstruct estimator-ready parameter dictionary from stored Optuna ``trial.params``."""
    if model_family == "RandomForestRegressor":
        depth_mode = trial_params["max_depth_choice"]
        max_depth = None if depth_mode == "none" else int(trial_params["max_depth_value"])
        params = {
            "n_estimators": int(trial_params["n_estimators"]),
            "max_depth": max_depth,
            "min_samples_split": int(trial_params["min_samples_split"]),
            "min_samples_leaf": int(trial_params["min_samples_leaf"]),
            "max_features": float(trial_params["max_features"]),
            "bootstrap": bool(trial_params["bootstrap"]),
        }
    elif model_family == "XGBRegressor":
        params = {
            "n_estimators": int(trial_params["n_estimators"]),
            "max_depth": int(trial_params["max_depth"]),
            "learning_rate": float(trial_params["learning_rate"]),
            "min_child_weight": int(trial_params["min_child_weight"]),
            "subsample": float(trial_params["subsample"]),
            "colsample_bytree": float(trial_params["colsample_bytree"]),
            "reg_alpha": float(trial_params["reg_alpha"]),
            "reg_lambda": float(trial_params["reg_lambda"]),
            "gamma": float(trial_params["gamma"]),
        }
    elif model_family == "CatBoostRegressor":
        params = {
            "iterations": int(trial_params["iterations"]),
            "depth": int(trial_params["depth"]),
            "learning_rate": float(trial_params["learning_rate"]),
            "l2_leaf_reg": float(trial_params["l2_leaf_reg"]),
            "random_strength": float(trial_params["random_strength"]),
            "bagging_temperature": float(trial_params["bagging_temperature"]),
            "loss_function": str(trial_params["loss_function"]),
        }
    else:
        raise ValueError(f"Unsupported model_family '{model_family}'.")

    validate_sampled_params(model_family, params)
    return params


def build_tuned_experiment_spec(
    *,
    experiment_id: str,
    model_family: str,
    sampled_params: Mapping[str, Any],
    preprocessing_mode: str | None = None,
    target_transform: str = "log1p",
    rationale: str = "",
    n_threads: int = SAFE_CPU_THREADS,
) -> ModelExperimentSpec:
    """Create a reproducible, CPU-safe ``ModelExperimentSpec`` from tuned hyperparameters."""
    validate_sampled_params(model_family, sampled_params)
    prep_mode = preprocessing_mode or DEFAULT_PREPROCESSING_BY_FAMILY[model_family]

    items: list[tuple[str, Any]] = []
    if model_family == "XGBRegressor":
        for key in (
            "n_estimators",
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "gamma",
        ):
            items.append((key, sampled_params[key]))
        items.extend(
            [
                ("tree_method", "hist"),
                ("random_state", RANDOM_STATE),
                ("n_jobs", n_threads),
                ("verbosity", 0),
            ]
        )
        variant = (
            f"XGBoost(Optuna,n={sampled_params['n_estimators']},"
            f"d={sampled_params['max_depth']},lr={sampled_params['learning_rate']:.4f})"
        )
    elif model_family == "CatBoostRegressor":
        for key in (
            "iterations",
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "random_strength",
            "bagging_temperature",
            "loss_function",
        ):
            items.append((key, sampled_params[key]))
        items.extend(
            [
                ("random_seed", RANDOM_STATE),
                ("thread_count", n_threads),
                ("verbose", 0),
                ("allow_writing_files", False),
            ]
        )
        if prep_mode.startswith("native_catboost"):
            items.append(("cat_features", tuple(CATEGORICAL_DOMAIN_COLUMNS)))
        variant = (
            f"CatBoost(Optuna,iter={sampled_params['iterations']},"
            f"d={sampled_params['depth']},lr={sampled_params['learning_rate']:.4f})"
        )
    elif model_family == "RandomForestRegressor":
        for key in (
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
            "bootstrap",
        ):
            items.append((key, sampled_params[key]))
        items.extend([("random_state", RANDOM_STATE), ("n_jobs", n_threads)])
        variant = (
            f"RandomForest(Optuna,n={sampled_params['n_estimators']},"
            f"d={sampled_params['max_depth']})"
        )
    else:
        raise ValueError(f"Unsupported model_family '{model_family}'.")

    return ModelExperimentSpec(
        experiment_id=experiment_id,
        model_family=model_family,
        model_variant=variant,
        preprocessing_mode=prep_mode,
        target_transform=target_transform,
        estimator_params=tuple(items),
        rationale=rationale or f"Phase 07 Optuna-tuned {model_family} ({prep_mode}).",
        is_baseline=False,
    )


def create_cv_mae_objective(
    train_df: pd.DataFrame,
    *,
    model_family: str,
    preprocessing_mode: str | None = None,
    target_transform: str = "log1p",
    n_splits: int = 5,
    random_state: int = OPTUNA_RANDOM_SEED,
    n_threads: int = SAFE_CPU_THREADS,
    target_col: str = TARGET_COLUMN,
    sampler_override: Callable[[optuna.Trial], dict[str, Any]] | None = None,
) -> Callable[[optuna.Trial], float]:
    """Create a fold-isolated 5-fold CV INR MAE objective strictly bound to ``train_df``.

    No validation or test data is accepted or referenced. Preprocessing and target
    transforms are cloned and fitted inside each training fold independently.
    """
    x_train, y_train, _ = prepare_modeling_xy(train_df, target_col=target_col)
    splitter: KFold = create_training_cv_splitter(
        train_df,
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_indices = list(splitter.split(x_train, y_train))
    resolved_prep = preprocessing_mode or DEFAULT_PREPROCESSING_BY_FAMILY[model_family]

    def objective(trial: optuna.Trial) -> float:
        trial_start = time.perf_counter()
        try:
            sampled_params = (
                sampler_override(trial)
                if sampler_override is not None
                else sample_hyperparameters(trial, model_family)
            )
            spec = build_tuned_experiment_spec(
                experiment_id=f"P07-OPT-{model_family.upper()}-T{trial.number:03d}",
                model_family=model_family,
                sampled_params=sampled_params,
                preprocessing_mode=resolved_prep,
                target_transform=target_transform,
                n_threads=n_threads,
            )
            base_pipeline = build_model_pipeline(spec)

            fold_maes: list[float] = []
            fold_rmses: list[float] = []
            fold_r2s: list[float] = []
            fold_mdapes: list[float] = []
            fold_negatives: list[int] = []
            fold_min_preds: list[float] = []
            fit_times: list[float] = []
            predict_times: list[float] = []

            for fold_idx, (tr_idx, va_idx) in enumerate(fold_indices, start=1):
                x_tr = x_train.iloc[tr_idx]
                y_tr = y_train.iloc[tr_idx]
                x_va = x_train.iloc[va_idx]
                y_va = y_train.iloc[va_idx]

                fold_pipe = clone(base_pipeline)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    t_fit0 = time.perf_counter()
                    fold_pipe.fit(x_tr, y_tr)
                    fit_times.append(float(time.perf_counter() - t_fit0))

                    t_pred0 = time.perf_counter()
                    y_pred = np.asarray(fold_pipe.predict(x_va), dtype=np.float64)
                    predict_times.append(float(time.perf_counter() - t_pred0))

                metrics = compute_regression_metrics(
                    y_va,
                    y_pred,
                    context=f"{spec.experiment_id} fold {fold_idx}",
                    allow_negative=True,
                )
                fold_maes.append(float(metrics["mae"]))
                fold_rmses.append(float(metrics["rmse"]))
                fold_r2s.append(float(metrics["r2"]))
                fold_mdapes.append(float(metrics["mdape"]))
                fold_negatives.append(int(metrics["negative_pred_count"]))
                fold_min_preds.append(float(metrics["min_pred_inr"]))

                running_mean_mae = float(np.mean(fold_maes))
                trial.report(running_mean_mae, step=fold_idx)
                if trial.should_prune():
                    trial.set_user_attr("pruned_at_fold", int(fold_idx))
                    trial.set_user_attr("partial_fold_maes", [float(v) for v in fold_maes])
                    trial.set_user_attr("runtime_sec", float(time.perf_counter() - trial_start))
                    trial.set_user_attr("preprocessing_mode", resolved_prep)
                    trial.set_user_attr("target_transform", target_transform)
                    trial.set_user_attr(
                        "estimator_params_json",
                        json.dumps(spec.params_dict(), default=str, sort_keys=True),
                    )
                    raise optuna.TrialPruned()

            cv_mae_mean = float(np.mean(fold_maes))
            cv_mae_std = float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0
            cv_rmse_mean = float(np.mean(fold_rmses))
            cv_rmse_std = float(np.std(fold_rmses, ddof=1)) if len(fold_rmses) > 1 else 0.0
            cv_r2_mean = float(np.mean(fold_r2s))
            cv_mdape_mean = float(np.mean(fold_mdapes))
            runtime_sec = float(time.perf_counter() - trial_start)

            trial.set_user_attr("fold_maes", [float(v) for v in fold_maes])
            trial.set_user_attr("cv_mae_mean", cv_mae_mean)
            trial.set_user_attr("cv_mae_std", cv_mae_std)
            trial.set_user_attr("cv_rmse_mean", cv_rmse_mean)
            trial.set_user_attr("cv_rmse_std", cv_rmse_std)
            trial.set_user_attr("cv_r2_mean", cv_r2_mean)
            trial.set_user_attr("cv_mdape_mean", cv_mdape_mean)
            trial.set_user_attr("negative_pred_total", int(sum(fold_negatives)))
            trial.set_user_attr("min_pred_inr", float(min(fold_min_preds)))
            trial.set_user_attr("fit_time_total_sec", float(sum(fit_times)))
            trial.set_user_attr("predict_time_total_sec", float(sum(predict_times)))
            trial.set_user_attr("runtime_sec", runtime_sec)
            trial.set_user_attr("preprocessing_mode", resolved_prep)
            trial.set_user_attr("target_transform", target_transform)
            trial.set_user_attr(
                "estimator_params_json",
                json.dumps(spec.params_dict(), default=str, sort_keys=True),
            )
            return cv_mae_mean
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            trial.set_user_attr("error_message", f"{type(exc).__name__}: {exc}")
            trial.set_user_attr("runtime_sec", float(time.perf_counter() - trial_start))
            trial.set_user_attr("preprocessing_mode", resolved_prep)
            trial.set_user_attr("target_transform", target_transform)
            logger.warning(
                "Optuna trial %d (%s) failed: %s: %s",
                trial.number,
                model_family,
                type(exc).__name__,
                exc,
            )
            raise

    return objective


def build_phase07_config_comparison_specs(
    tuned_params_by_family: Mapping[str, Mapping[str, Any]],
    *,
    n_threads: int = SAFE_CPU_THREADS,
) -> tuple[ModelExperimentSpec, ...]:
    """Create controlled Requirement G configuration-ablation specs on ``train.csv`` CV.

    Compares prioritized Phase 06 preprocessing paths against feature engineering enabled,
    rare-category grouping, and raw target formulations without PCA sweeps.
    """
    specs: list[ModelExperimentSpec] = []

    if "XGBRegressor" in tuned_params_by_family:
        xgb_p = tuned_params_by_family["XGBRegressor"]
        for suffix, prep_mode, tgt, rationale in (
            (
                "BASE-LOG1P",
                "config_a_baseline",
                "log1p",
                "Primary prioritized XGBoost baseline OHE + log1p target.",
            ),
            (
                "RARE-LOG1P",
                "config_f_rare_grouped_ohe",
                "log1p",
                "Controlled rare-category OHE (min_frequency=20) vs standard OHE on tuned XGB.",
            ),
            (
                "ENG-LOG1P",
                "engineered_no_log1p_unscaled",
                "log1p",
                "Controlled feature engineering enabled vs disabled on tuned XGB.",
            ),
            (
                "BASE-RAW",
                "config_a_baseline",
                "raw",
                "Controlled raw INR target vs log1p target comparison on tuned XGB.",
            ),
        ):
            specs.append(
                build_tuned_experiment_spec(
                    experiment_id=f"P07-CFG-XGB-{suffix}",
                    model_family="XGBRegressor",
                    sampled_params=xgb_p,
                    preprocessing_mode=prep_mode,
                    target_transform=tgt,
                    rationale=rationale,
                    n_threads=n_threads,
                )
            )

    if "CatBoostRegressor" in tuned_params_by_family:
        cb_p = tuned_params_by_family["CatBoostRegressor"]
        for suffix, prep_mode, tgt, rationale in (
            (
                "NATIVE-LOG1P",
                "native_catboost_base",
                "log1p",
                "Primary prioritized CatBoost native categorical + log1p target.",
            ),
            (
                "NATIVE-ENG-LOG1P",
                "native_catboost_engineered_no_log1p",
                "log1p",
                "Controlled feature engineering enabled vs disabled on tuned native CatBoost.",
            ),
            (
                "OHE-LOG1P",
                "config_a_baseline",
                "log1p",
                "Controlled OHE vs native categorical comparison on tuned CatBoost.",
            ),
            (
                "NATIVE-RAW",
                "native_catboost_base",
                "raw",
                "Controlled raw INR target vs log1p target comparison on tuned CatBoost.",
            ),
        ):
            specs.append(
                build_tuned_experiment_spec(
                    experiment_id=f"P07-CFG-CAT-{suffix}",
                    model_family="CatBoostRegressor",
                    sampled_params=cb_p,
                    preprocessing_mode=prep_mode,
                    target_transform=tgt,
                    rationale=rationale,
                    n_threads=n_threads,
                )
            )

    if "RandomForestRegressor" in tuned_params_by_family:
        rf_p = tuned_params_by_family["RandomForestRegressor"]
        for suffix, prep_mode, tgt, rationale in (
            (
                "BASE-LOG1P",
                "config_a_baseline",
                "log1p",
                "Primary prioritized RandomForest baseline OHE + log1p target.",
            ),
            (
                "RARE-LOG1P",
                "config_f_rare_grouped_ohe",
                "log1p",
                "Controlled rare-category OHE vs standard OHE on tuned RandomForest.",
            ),
            (
                "ENG-LOG1P",
                "engineered_no_log1p_unscaled",
                "log1p",
                "Controlled feature engineering enabled vs disabled on tuned RandomForest.",
            ),
            (
                "BASE-RAW",
                "config_a_baseline",
                "raw",
                "Controlled raw INR target vs log1p target comparison on tuned RandomForest.",
            ),
        ):
            specs.append(
                build_tuned_experiment_spec(
                    experiment_id=f"P07-CFG-RF-{suffix}",
                    model_family="RandomForestRegressor",
                    sampled_params=rf_p,
                    preprocessing_mode=prep_mode,
                    target_transform=tgt,
                    rationale=rationale,
                    n_threads=n_threads,
                )
            )

    # Small scaling contrast for scale-sensitive SVR carried from Phase 06
    svr_params: tuple[tuple[str, Any], ...] = (
        ("kernel", "rbf"),
        ("C", 10.0),
        ("gamma", "scale"),
        ("epsilon", 0.1),
        ("cache_size", 1000),
    )
    specs.extend(
        [
            ModelExperimentSpec(
                experiment_id="P07-CFG-SVR-STD-LOG1P",
                model_family="SVR",
                model_variant="SVR(rbf,C=10)",
                preprocessing_mode="config_b_standard",
                target_transform="log1p",
                estimator_params=svr_params,
                rationale=(
                    "Controlled StandardScaler vs RobustScaler contrast on scale-sensitive SVR."
                ),
            ),
            ModelExperimentSpec(
                experiment_id="P07-CFG-SVR-ROBUST-LOG1P",
                model_family="SVR",
                model_variant="SVR(rbf,C=10)",
                preprocessing_mode="config_c_robust",
                target_transform="log1p",
                estimator_params=svr_params,
                rationale=(
                    "Controlled RobustScaler vs StandardScaler contrast on scale-sensitive SVR."
                ),
            ),
        ]
    )

    return tuple(specs)
