"""Optuna hyperparameter optimization, convergence diagnostics, config checks, and plots."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import optuna
import pandas as pd
from optuna.importance import get_param_importances
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from cardekho.cleaning_rules import TARGET_COLUMN
from cardekho.logging_config import get_logger
from cardekho.model_evaluation import evaluate_experiment_cv
from cardekho.model_registry import ModelExperimentSpec
from cardekho.optuna_objectives import (
    DEFAULT_PREPROCESSING_BY_FAMILY,
    DEFAULT_STUDY_BUDGETS,
    OPTUNA_RANDOM_SEED,
    SAFE_CPU_THREADS,
    SEARCH_SPACES_BY_FAMILY,
    SUPPORTED_OPTUNA_FAMILIES,
    build_phase07_config_comparison_specs,
    build_tuned_experiment_spec,
    create_cv_mae_objective,
    reconstruct_params_from_trial,
)
from cardekho.utils import ensure_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

OPTUNA_VERBOSITY_QUIET = optuna.logging.WARNING


class ConvergenceStopper:
    """Stop an Optuna study once completed trials plateau past a minimum exploration window."""

    def __init__(
        self,
        *,
        min_completed_trials: int = 24,
        patience: int = 12,
        min_delta_inr: float = 50.0,
    ) -> None:
        self.min_completed_trials = int(min_completed_trials)
        self.patience = int(patience)
        self.min_delta_inr = float(min_delta_inr)
        self.best_seen: float | None = None
        self.no_improve_streak: int = 0
        self.stopped_early: bool = False
        self.stop_reason: str = "budget_exhausted"

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state != TrialState.COMPLETE or trial.value is None:
            return
        completed = [
            t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None
        ]
        if not completed:
            return

        best_seen = float(completed[0].value)  # type: ignore[arg-type]
        streak = 0
        for comp_trial in completed[1:]:
            val = float(comp_trial.value)  # type: ignore[arg-type]
            if val < best_seen - self.min_delta_inr:
                best_seen = val
                streak = 0
            else:
                streak += 1

        self.best_seen = best_seen
        self.no_improve_streak = streak

        if len(completed) >= self.min_completed_trials and self.no_improve_streak >= self.patience:
            self.stopped_early = True
            self.stop_reason = (
                f"converged_plateau (no >{self.min_delta_inr:.0f} INR improvement "
                f"over {self.patience} completed trials after {len(completed)} completions)"
            )
            study.stop()


def get_sqlite_storage_url(db_path: Path) -> str:
    """Build a cross-platform SQLite Optuna storage URL."""
    resolved = db_path.resolve()
    ensure_directory(resolved.parent)
    return f"sqlite:///{resolved.as_posix()}"


def run_optuna_study(
    train_df: pd.DataFrame,
    *,
    model_family: str,
    n_trials: int | None = None,
    max_trials_per_call: int | None = None,
    preprocessing_mode: str | None = None,
    target_transform: str = "log1p",
    study_name: str | None = None,
    storage_path: Path | None = None,
    seed: int = OPTUNA_RANDOM_SEED,
    n_splits: int = 5,
    n_threads: int = SAFE_CPU_THREADS,
    use_pruner: bool = True,
    n_startup_trials: int = 10,
    n_warmup_steps: int = 2,
    enable_convergence_stop: bool = True,
    min_completed_before_stop: int = 24,
    convergence_patience: int = 12,
    convergence_min_delta_inr: float = 50.0,
    sampler_override: Callable[[optuna.Trial], dict[str, Any]] | None = None,
    catch_exceptions: tuple[type[Exception], ...] = (ValueError, RuntimeError, TypeError),
) -> dict[str, Any]:
    """Create/resume and optimize a single bounded Optuna study strictly on ``train_df``."""
    if model_family not in SUPPORTED_OPTUNA_FAMILIES:
        raise ValueError(
            f"Unsupported model_family '{model_family}'. "
            f"Expected one of {SUPPORTED_OPTUNA_FAMILIES}."
        )

    budget = int(n_trials if n_trials is not None else DEFAULT_STUDY_BUDGETS[model_family])
    if budget <= 0:
        raise ValueError(f"n_trials must be positive, got {budget}.")

    resolved_prep = preprocessing_mode or DEFAULT_PREPROCESSING_BY_FAMILY[model_family]
    resolved_study_name = (
        study_name or f"phase07_{model_family.lower()}_{resolved_prep}_{target_transform}"
    )
    storage_url = get_sqlite_storage_url(storage_path) if storage_path is not None else None

    optuna.logging.set_verbosity(OPTUNA_VERBOSITY_QUIET)
    sampler = TPESampler(seed=seed)
    pruner: optuna.pruners.BasePruner = (
        MedianPruner(
            n_startup_trials=n_startup_trials,
            n_warmup_steps=n_warmup_steps,
            interval_steps=1,
        )
        if use_pruner
        else optuna.pruners.NopPruner()
    )

    study = optuna.create_study(
        study_name=resolved_study_name,
        storage=storage_url,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )

    objective = create_cv_mae_objective(
        train_df,
        model_family=model_family,
        preprocessing_mode=resolved_prep,
        target_transform=target_transform,
        n_splits=n_splits,
        random_state=seed,
        n_threads=n_threads,
        sampler_override=sampler_override,
    )

    existing_terminal = sum(
        1
        for t in study.trials
        if t.state in {TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL}
    )
    already_converged = str(study.user_attrs.get("converged_early", "false")).lower() == "true"
    remaining_trials = 0 if already_converged else max(0, budget - existing_terminal)
    trials_to_run = (
        min(remaining_trials, int(max_trials_per_call))
        if max_trials_per_call is not None and max_trials_per_call > 0
        else remaining_trials
    )

    stopper = (
        ConvergenceStopper(
            min_completed_trials=min_completed_before_stop,
            patience=convergence_patience,
            min_delta_inr=convergence_min_delta_inr,
        )
        if enable_convergence_stop
        else None
    )

    wall_start = time.perf_counter()
    if trials_to_run > 0:
        logger.info(
            "Starting Optuna study '%s' (%s | %s | target=%s): running %d of %d remaining "
            "(budget=%d).",
            resolved_study_name,
            model_family,
            resolved_prep,
            target_transform,
            trials_to_run,
            remaining_trials,
            budget,
        )
        callbacks = [stopper] if stopper is not None else []
        study.optimize(
            objective,
            n_trials=trials_to_run,
            n_jobs=1,
            callbacks=callbacks,
            catch=catch_exceptions,
            show_progress_bar=False,
        )
        post_terminal = sum(
            1
            for t in study.trials
            if t.state in {TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL}
        )
        converged_now = bool(stopper is not None and stopper.stopped_early)
        if converged_now:
            resolved_stop_reason = stopper.stop_reason  # type: ignore[union-attr]
        elif post_terminal >= budget:
            resolved_stop_reason = "budget_exhausted"
        else:
            resolved_stop_reason = f"partial_batch ({post_terminal}/{budget} terminal trials)"
        study.set_user_attr("stop_reason", resolved_stop_reason)
        study.set_user_attr("converged_early", "true" if converged_now else "false")
        prior_wall = float(study.user_attrs.get("study_wall_time_sec", 0.0))
        study_wall_time_sec = prior_wall + float(time.perf_counter() - wall_start)
        study.set_user_attr("study_wall_time_sec", study_wall_time_sec)
    else:
        resolved_stop_reason = str(
            study.user_attrs.get(
                "stop_reason",
                "converged_early" if already_converged else "budget_exhausted",
            )
        )
        study_wall_time_sec = float(
            study.user_attrs.get("study_wall_time_sec", time.perf_counter() - wall_start)
        )
        logger.info(
            "Resumed Optuna study '%s' (%s) with %d terminal trials (budget=%d); skipping.",
            resolved_study_name,
            resolved_stop_reason,
            existing_terminal,
            budget,
        )

    trials_df = extract_study_trials_df(study, model_family=model_family)
    summary = summarize_study(
        study,
        model_family=model_family,
        preprocessing_mode=resolved_prep,
        target_transform=target_transform,
        budget=budget,
        runtime_sec=study_wall_time_sec,
        stop_reason=resolved_stop_reason,
    )
    best_spec = build_best_spec_from_study(
        study,
        model_family=model_family,
        preprocessing_mode=resolved_prep,
        target_transform=target_transform,
        n_threads=n_threads,
    )
    importances = compute_optuna_param_importances(study)

    return {
        "study": study,
        "model_family": model_family,
        "preprocessing_mode": resolved_prep,
        "target_transform": target_transform,
        "summary": summary,
        "trials_df": trials_df,
        "best_spec": best_spec,
        "param_importances": importances,
    }


def extract_study_trials_df(study: optuna.Study, *, model_family: str) -> pd.DataFrame:
    """Convert all trials in ``study`` into a standardized summary DataFrame."""
    rows: list[dict[str, Any]] = []
    for t in study.trials:
        duration_sec = (
            float((t.datetime_complete - t.datetime_start).total_seconds())
            if (t.datetime_complete is not None and t.datetime_start is not None)
            else float(t.user_attrs.get("runtime_sec", float("nan")))
        )
        rows.append(
            {
                "study_name": study.study_name,
                "model_family": model_family,
                "trial_number": int(t.number),
                "state": t.state.name,
                "objective_cv_mae_inr": float(t.value) if t.value is not None else float("nan"),
                "cv_mae_std_inr": float(t.user_attrs.get("cv_mae_std", float("nan"))),
                "cv_rmse_mean_inr": float(t.user_attrs.get("cv_rmse_mean", float("nan"))),
                "cv_r2_mean": float(t.user_attrs.get("cv_r2_mean", float("nan"))),
                "cv_mdape_mean": float(t.user_attrs.get("cv_mdape_mean", float("nan"))),
                "negative_pred_total": int(t.user_attrs.get("negative_pred_total", 0))
                if "negative_pred_total" in t.user_attrs
                else pd.NA,
                "fit_time_total_sec": float(t.user_attrs.get("fit_time_total_sec", float("nan"))),
                "runtime_sec": float(t.user_attrs.get("runtime_sec", duration_sec)),
                "pruned_at_fold": t.user_attrs.get("pruned_at_fold", pd.NA),
                "preprocessing_mode": t.user_attrs.get("preprocessing_mode", ""),
                "target_transform": t.user_attrs.get("target_transform", ""),
                "params_json": json.dumps(t.params, sort_keys=True),
                "fold_maes_json": json.dumps(t.user_attrs.get("fold_maes", [])),
                "error_message": str(t.user_attrs.get("error_message", "")),
            }
        )
    return pd.DataFrame(rows)


def summarize_study(
    study: optuna.Study,
    *,
    model_family: str,
    preprocessing_mode: str,
    target_transform: str,
    budget: int,
    runtime_sec: float,
    stop_reason: str,
) -> dict[str, Any]:
    """Summarize trial counts, best objective, convergence, and stable-region metrics."""
    states = [t.state for t in study.trials]
    n_complete = sum(1 for s in states if s == TrialState.COMPLETE)
    n_pruned = sum(1 for s in states if s == TrialState.PRUNED)
    n_fail = sum(1 for s in states if s == TrialState.FAIL)
    n_running = sum(1 for s in states if s == TrialState.RUNNING)

    completed_trials = [
        t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None
    ]
    if not completed_trials:
        return {
            "study_name": study.study_name,
            "model_family": model_family,
            "preprocessing_mode": preprocessing_mode,
            "target_transform": target_transform,
            "budget_max_trials": int(budget),
            "total_trials": int(len(study.trials)),
            "completed_trials": n_complete,
            "pruned_trials": n_pruned,
            "failed_trials": n_fail,
            "running_trials": n_running,
            "best_trial_number": None,
            "best_cv_mae_mean": float("nan"),
            "best_cv_mae_std": float("nan"),
            "best_cv_rmse_mean": float("nan"),
            "best_cv_r2_mean": float("nan"),
            "best_cv_mdape_mean": float("nan"),
            "best_params": {},
            "trials_within_0_5pct_of_best": 0,
            "trials_within_1_0pct_of_best": 0,
            "is_stable_region": False,
            "study_wall_time_sec": float(runtime_sec),
            "sum_trial_runtime_sec": 0.0,
            "stop_reason": "no_completed_trials",
        }

    best = study.best_trial
    best_val = float(best.value)  # type: ignore[arg-type]
    within_0_5pct = sum(1 for t in completed_trials if float(t.value) <= best_val * 1.005)  # type: ignore[arg-type]
    within_1_0pct = sum(1 for t in completed_trials if float(t.value) <= best_val * 1.010)  # type: ignore[arg-type]
    total_trial_sec = float(sum(float(t.user_attrs.get("runtime_sec", 0.0)) for t in study.trials))

    return {
        "study_name": study.study_name,
        "model_family": model_family,
        "preprocessing_mode": preprocessing_mode,
        "target_transform": target_transform,
        "budget_max_trials": int(budget),
        "total_trials": int(len(study.trials)),
        "completed_trials": int(n_complete),
        "pruned_trials": int(n_pruned),
        "failed_trials": int(n_fail),
        "running_trials": int(n_running),
        "best_trial_number": int(best.number),
        "best_cv_mae_mean": best_val,
        "best_cv_mae_std": float(best.user_attrs.get("cv_mae_std", float("nan"))),
        "best_cv_rmse_mean": float(best.user_attrs.get("cv_rmse_mean", float("nan"))),
        "best_cv_r2_mean": float(best.user_attrs.get("cv_r2_mean", float("nan"))),
        "best_cv_mdape_mean": float(best.user_attrs.get("cv_mdape_mean", float("nan"))),
        "best_params": reconstruct_params_from_trial(model_family, best.params),
        "trials_within_0_5pct_of_best": int(within_0_5pct),
        "trials_within_1_0pct_of_best": int(within_1_0pct),
        "is_stable_region": bool(within_0_5pct >= 3 or within_1_0pct >= 5),
        "study_wall_time_sec": float(runtime_sec),
        "sum_trial_runtime_sec": total_trial_sec,
        "stop_reason": stop_reason if len(study.trials) < budget else "budget_exhausted",
    }


def build_best_spec_from_study(
    study: optuna.Study,
    *,
    model_family: str,
    preprocessing_mode: str,
    target_transform: str = "log1p",
    n_threads: int = SAFE_CPU_THREADS,
) -> ModelExperimentSpec | None:
    """Construct the Phase 07 candidate ``ModelExperimentSpec`` from ``study.best_trial``."""
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    if not completed:
        return None
    best = study.best_trial
    best_params = reconstruct_params_from_trial(model_family, best.params)
    short_tag = {
        "XGBRegressor": "XGB",
        "CatBoostRegressor": "CAT",
        "RandomForestRegressor": "RF",
    }.get(model_family, model_family.upper())
    return build_tuned_experiment_spec(
        experiment_id=f"P07-TUNED-{short_tag}-T{best.number:03d}",
        model_family=model_family,
        sampled_params=best_params,
        preprocessing_mode=preprocessing_mode,
        target_transform=target_transform,
        rationale=(
            f"Best Optuna trial (#{best.number}) for {model_family} ({preprocessing_mode}, "
            f"target={target_transform}) achieving 5-fold CV MAE={float(best.value):,.2f} INR."
        ),
        n_threads=n_threads,
    )


def compute_optuna_param_importances(study: optuna.Study) -> dict[str, float]:
    """Compute fANOVA hyperparameter sensitivity over CV objective when >= 3 completed trials exist.

    Note: Reflects hyperparameter sensitivity across Optuna trials, NOT causal feature importance.
    """
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    if len(completed) < 3:
        return {}
    try:
        raw = get_param_importances(study)
        return {str(k): float(v) for k, v in raw.items()}
    except Exception as exc:
        logger.warning(
            "Could not compute Optuna parameter importances for %s: %s", study.study_name, exc
        )
        return {}


def _build_config_spec_cache_key(
    spec: ModelExperimentSpec,
    *,
    train_sha256: str | None,
    n_splits: int,
    random_state: int,
) -> str:
    payload = {
        "experiment_id": spec.experiment_id,
        "model_family": spec.model_family,
        "preprocessing_mode": spec.preprocessing_mode,
        "target_transform": spec.target_transform,
        "estimator_params": list(spec.estimator_params),
        "train_sha256": train_sha256 or "",
        "n_splits": int(n_splits),
        "random_state": int(random_state),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_phase07_config_comparison(
    train_df: pd.DataFrame,
    tuned_params_by_family: Mapping[str, Mapping[str, Any]],
    *,
    n_splits: int = 5,
    random_state: int = OPTUNA_RANDOM_SEED,
    n_threads: int = SAFE_CPU_THREADS,
    cache_path: Path | None = None,
    train_sha256: str | None = None,
    family_filter: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Evaluate controlled preprocessing/target configs strictly on ``train_df``."""
    specs = build_phase07_config_comparison_specs(tuned_params_by_family, n_threads=n_threads)
    if family_filter is not None:
        specs = tuple(sp for sp in specs if sp.model_family in family_filter)

    cache_entries: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cache_entries = dict(loaded)

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs, start=1):
        spec_key = _build_config_spec_cache_key(
            spec,
            train_sha256=train_sha256,
            n_splits=n_splits,
            random_state=random_state,
        )
        if spec_key in cache_entries:
            logger.info(
                "Loaded cached Phase 07 config check [%d/%d]: %s",
                idx,
                len(specs),
                spec.experiment_id,
            )
            rows.append(dict(cache_entries[spec_key]))
            continue

        logger.info(
            "Running Phase 07 config check [%d/%d]: %s (%s | %s)",
            idx,
            len(specs),
            spec.experiment_id,
            spec.preprocessing_mode,
            spec.target_transform,
        )
        res = evaluate_experiment_cv(
            spec,
            train_df,
            target_col=TARGET_COLUMN,
        )
        summary = dict(res["summary"])
        summary["model_family"] = spec.model_family
        rows.append(summary)
        if cache_path is not None:
            ensure_directory(cache_path.parent)
            cache_entries[spec_key] = summary
            cache_path.write_text(
                json.dumps(cache_entries, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
    return pd.DataFrame(rows)


def _plot_single_study_history(
    trials_df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
) -> Path:
    """Render an Optuna optimization history chart with best-so-far envelope & pruned markers."""
    ensure_directory(out_path.parent)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=110)

    comp = trials_df.loc[trials_df["state"] == "COMPLETE"].sort_values("trial_number")
    pruned = trials_df.loc[trials_df["state"] == "PRUNED"].sort_values("trial_number")

    if not comp.empty:
        ax.scatter(
            comp["trial_number"],
            comp["objective_cv_mae_inr"],
            color="#1f77b4",
            alpha=0.75,
            s=36,
            label="Completed trial (5-fold CV MAE)",
            zorder=3,
        )
        best_so_far = comp["objective_cv_mae_inr"].cummin()
        ax.plot(
            comp["trial_number"],
            best_so_far,
            color="#d62728",
            linewidth=2.2,
            label="Best objective so far",
            zorder=4,
        )
        best_row = comp.loc[comp["objective_cv_mae_inr"].idxmin()]
        best_label = (
            f"Best Trial #{int(best_row['trial_number'])} "
            f"({best_row['objective_cv_mae_inr']:,.0f} INR)"
        )
        ax.scatter(
            [best_row["trial_number"]],
            [best_row["objective_cv_mae_inr"]],
            color="#d62728",
            marker="*",
            s=170,
            zorder=5,
            label=best_label,
        )

    if not pruned.empty and not comp.empty:
        y_top = float(comp["objective_cv_mae_inr"].quantile(0.95))
        ax.scatter(
            pruned["trial_number"],
            np.full(len(pruned), y_top),
            color="#7f7f7f",
            marker="x",
            s=34,
            alpha=0.65,
            label=f"Pruned trials ({len(pruned)})",
        )

    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Optuna Trial Number")
    ax.set_ylabel("5-Fold CV Mean MAE (INR)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def _plot_parameter_importances(
    study_results: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Render side-by-side Optuna fANOVA hyperparameter importance panels across studies."""
    ensure_directory(out_path.parent)
    families = [fam for fam in SUPPORTED_OPTUNA_FAMILIES if fam in study_results]
    n_panels = max(1, len(families))
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.6), dpi=110)
    if n_panels == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)

    for ax, fam in zip(axes_list, families, strict=False):
        imp = dict(study_results[fam].get("param_importances", {}))
        if not imp:
            ax.text(
                0.5,
                0.5,
                "Insufficient completed trials\nfor fANOVA importance",
                ha="center",
                va="center",
            )
            ax.set_title(fam)
            ax.set_axis_off()
            continue

        sorted_items = sorted(imp.items(), key=lambda kv: kv[1])
        names = [k for k, _ in sorted_items]
        vals = [v for _, v in sorted_items]
        ax.barh(names, vals, color="#2a7b9b", alpha=0.88)
        ax.set_xlim(0.0, max(0.05, max(vals) * 1.15))
        ax.set_xlabel("Hyperparameter Importance (fANOVA)")
        ax.set_title(fam, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Optuna Hyperparameter Sensitivity over CV MAE (Not Causal Feature Importance)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_parallel_coordinates(
    study_results: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Render normalized parallel-coordinate curves across completed trials for each family."""
    ensure_directory(out_path.parent)
    families = [fam for fam in SUPPORTED_OPTUNA_FAMILIES if fam in study_results]
    n_panels = len(families)
    fig, axes = plt.subplots(n_panels, 1, figsize=(10.5, 3.3 * max(1, n_panels)), dpi=110)
    if n_panels == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)

    cmap = plt.get_cmap("viridis_r")
    for ax, fam in zip(axes_list, families, strict=False):
        tdf = study_results[fam]["trials_df"]
        comp = tdf.loc[tdf["state"] == "COMPLETE"].copy()
        if comp.empty or len(comp) < 2:
            ax.text(0.5, 0.5, f"{fam}: < 2 completed trials", ha="center", va="center")
            ax.set_axis_off()
            continue

        parsed_rows: list[dict[str, float]] = []
        objs: list[float] = []
        for _, row in comp.iterrows():
            raw_p = json.loads(str(row["params_json"]))
            num_p: dict[str, float] = {}
            for k, v in raw_p.items():
                if isinstance(v, bool):
                    num_p[k] = 1.0 if v else 0.0
                elif isinstance(v, int | float):
                    num_p[k] = float(v)
            if num_p:
                parsed_rows.append(num_p)
                objs.append(float(row["objective_cv_mae_inr"]))

        pdf = pd.DataFrame(parsed_rows)
        if pdf.empty:
            ax.set_axis_off()
            continue
        pdf = pdf.fillna(pdf.median(numeric_only=True))
        # Min-max normalize each axis independently to [0, 1]
        norm_df = pd.DataFrame(index=pdf.index)
        for col in pdf.columns:
            col_min, col_max = float(pdf[col].min()), float(pdf[col].max())
            span = col_max - col_min
            norm_df[col] = (pdf[col] - col_min) / span if span > 0 else 0.5

        obj_arr = np.asarray(objs, dtype=float)
        obj_min, obj_max = float(obj_arr.min()), float(obj_arr.max())
        obj_span = max(1e-9, obj_max - obj_min)
        xs = np.arange(len(norm_df.columns))

        for idx in range(len(norm_df)):
            color_val = 1.0 - ((obj_arr[idx] - obj_min) / obj_span)
            ax.plot(
                xs,
                norm_df.iloc[idx].to_numpy(),
                color=cmap(color_val),
                alpha=0.55 if obj_arr[idx] > obj_min else 0.98,
                linewidth=1.1 if obj_arr[idx] > obj_min else 2.6,
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(list(norm_df.columns), rotation=18, ha="right", fontsize=8.5)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["Min", "Mid", "Max"], fontsize=8)
        ax.set_title(
            f"{fam} — Normalized Hyperparameter Coordinates (Best CV MAE: {obj_min:,.0f} INR)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def generate_phase07_optuna_plots(
    study_results: Mapping[str, Mapping[str, Any]],
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate all required Phase 07 Optuna optimization & sensitivity plots."""
    ensure_directory(figures_dir)
    paths: dict[str, Path] = {}

    file_map = {
        "XGBRegressor": (
            "xgb_history",
            "phase07_xgb_optimization_history.png",
            "XGBoost Optuna Optimization History (5-Fold CV MAE)",
        ),
        "CatBoostRegressor": (
            "catboost_history",
            "phase07_catboost_optimization_history.png",
            "CatBoost Optuna Optimization History (5-Fold CV MAE)",
        ),
        "RandomForestRegressor": (
            "rf_history",
            "phase07_random_forest_optimization_history.png",
            "Random Forest Optuna Optimization History (5-Fold CV MAE)",
        ),
    }
    for fam, (key, fname, title) in file_map.items():
        if fam in study_results:
            paths[key] = _plot_single_study_history(
                study_results[fam]["trials_df"],
                title=title,
                out_path=figures_dir / fname,
            )

    paths["parameter_importance"] = _plot_parameter_importances(
        study_results,
        figures_dir / "phase07_parameter_importance.png",
    )
    paths["parallel_coordinates"] = _plot_parallel_coordinates(
        study_results,
        figures_dir / "phase07_parallel_coordinates.png",
    )
    return paths


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a GitHub-flavored markdown table cleanly."""
    if df.empty:
        return "_No records._"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [header, sep]
    for _, r in df.iterrows():
        cells: list[str] = []
        for col in cols:
            val = r[col]
            if isinstance(val, float):
                cells.append(
                    "NaN" if pd.isna(val) else f"{val:,.2f}" if abs(val) >= 100 else f"{val:.4f}"
                )
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def build_optuna_optimization_report(
    *,
    train_shape: tuple[int, int],
    train_sha256: str,
    study_results: Mapping[str, Mapping[str, Any]],
    config_comparison_df: pd.DataFrame | None = None,
) -> str:
    """Generate comprehensive ``reports/optuna_optimization_report.md``."""
    summary_rows: list[dict[str, Any]] = []
    best_param_blocks: list[str] = []
    convergence_blocks: list[str] = []

    for fam in SUPPORTED_OPTUNA_FAMILIES:
        if fam not in study_results:
            continue
        s = study_results[fam]["summary"]
        summary_rows.append(
            {
                "model_family": fam,
                "preprocessing_mode": s["preprocessing_mode"],
                "target_transform": s["target_transform"],
                "budget_max": s["budget_max_trials"],
                "total_trials": s["total_trials"],
                "completed": s["completed_trials"],
                "pruned": s["pruned_trials"],
                "failed": s["failed_trials"],
                "running": s["running_trials"],
                "best_trial": s["best_trial_number"],
                "best_cv_mae_inr": s["best_cv_mae_mean"],
                "best_cv_mae_std": s["best_cv_mae_std"],
                "best_cv_rmse_inr": s["best_cv_rmse_mean"],
                "best_cv_r2": s["best_cv_r2_mean"],
                "best_cv_mdape_pct": s["best_cv_mdape_mean"],
                "runtime_sec": s["study_wall_time_sec"],
                "stop_reason": s["stop_reason"],
            }
        )

        params_tbl = pd.DataFrame(
            [{"parameter": k, "best_value": v} for k, v in s["best_params"].items()]
        )
        best_param_blocks.extend(
            [
                f"### {fam} (Best Trial #{s['best_trial_number']})",
                _df_to_markdown(params_tbl),
                "",
            ]
        )

        region_label = (
            "Stable optimal region" if s["is_stable_region"] else "Narrow/isolated optimum"
        )
        imp = study_results[fam].get("param_importances", {})
        top_imp = ", ".join(f"`{k}` ({v:.3f})" for k, v in list(imp.items())[:4]) or "N/A"
        convergence_blocks.append(
            f"- **{fam}:** `{s['trials_within_0_5pct_of_best']}` completed trials within `+0.5%` "
            f"of best MAE and `{s['trials_within_1_0pct_of_best']}` within `+1.0%` "
            f"(**{region_label}**). Top hyperparameter sensitivities (fANOVA over CV MAE, "
            f"**not causal feature importance**): {top_imp}."
        )

    space_rows: list[dict[str, Any]] = []
    for fam, specs in SEARCH_SPACES_BY_FAMILY.items():
        for sp in specs:
            bound_str = (
                f"[{sp.low}, {sp.high}] ({'log' if sp.log else 'linear'})"
                if sp.kind in {"int", "float"}
                else str(list(sp.choices))
            )
            space_rows.append(
                {
                    "model_family": fam,
                    "parameter": sp.name,
                    "type": sp.kind,
                    "search_space": bound_str,
                    "notes": sp.adjustment_note,
                }
            )

    lines = [
        "# Phase 07 Optuna Hyperparameter Optimization Report (Training 5-Fold CV Only)",
        "",
        "## 1. Optimization Protocol & Leakage Boundaries",
        f"- **Training source:** `data/processed/train.csv` (`{train_shape[0]:,}` rows "
        f"x `{train_shape[1]}` columns; SHA-256 `{train_sha256}`).",
        "- **Holdout isolation:** `data/processed/validation.csv` and `data/processed/test.csv` "
        "were **never passed** into any Optuna objective or preprocessing fit.",
        f"- **Sampler & Seed:** `optuna.samplers.TPESampler(seed={OPTUNA_RANDOM_SEED})`, "
        "direction `minimize` (5-fold CV mean MAE in INR).",
        "- **CV Splitter:** Deterministic `KFold(n_splits=5, shuffle=True, random_state=42)` "
        "inside `train.csv` with fold-isolated preprocessing "
        "(`Pipeline` + `TransformedTargetRegressor(log1p/expm1)`).",
        "- **Pruning & CPU-Safe Execution:** `MedianPruner(n_startup_trials=10, n_warmup_steps=2)` "
        "prunes unpromising trials only after fold 2 using cumulative fold mean MAE, keeping "
        "completed trials 100% 5-fold comparable. Studies execute sequentially (`n_jobs=1`) with "
        "estimator parallelism capped at `4` threads.",
        "",
        "## 2. Optuna Trial & Status Summary (Training CV)",
        "",
        _df_to_markdown(pd.DataFrame(summary_rows)),
        "",
        "## 3. Bounded Search Spaces & Documented Adjustments",
        "",
        _df_to_markdown(pd.DataFrame(space_rows)),
        "",
        "## 4. Best-Trial Hyperparameters",
        "",
        *best_param_blocks,
        "## 5. Convergence & Hyperparameter Sensitivity Analysis",
        *convergence_blocks,
        "- **Important Interpretation Boundary:** Optuna fANOVA parameter importance measures how "
        "strongly tuning choices affected the 5-fold CV MAE objective; it does **not** represent "
        "domain or causal feature importance.",
        "",
    ]

    if config_comparison_df is not None and not config_comparison_df.empty:
        cfg_cols = [
            "experiment_id",
            "model_family",
            "preprocessing_mode",
            "target_transform",
            "cv_mae_mean",
            "cv_mae_std",
            "cv_rmse_mean",
            "cv_r2_mean",
            "cv_mdape_mean",
            "negative_pred_total",
            "fit_time_total_sec",
        ]
        present = [c for c in cfg_cols if c in config_comparison_df.columns]
        lines.extend(
            [
                "## 6. Controlled Preprocessing & Target Configuration Comparison (Training CV)",
                "",
                _df_to_markdown(config_comparison_df.loc[:, present].sort_values("cv_mae_mean")),
                "",
            ]
        )

    lines.extend(
        [
            "## 7. Referenced Diagnostic Plots",
            "- `reports/figures/phase07_xgb_optimization_history.png`",
            "- `reports/figures/phase07_catboost_optimization_history.png`",
            "- `reports/figures/phase07_random_forest_optimization_history.png`",
            "- `reports/figures/phase07_parameter_importance.png`",
            "- `reports/figures/phase07_parallel_coordinates.png`",
            "",
        ]
    )
    return "\n".join(lines)
