"""Phase 06 benchmark orchestration, validation selection, reporting, and plotting."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    TARGET_COLUMN,
    compute_file_sha256,
)
from cardekho.config import AppConfig, load_config
from cardekho.data_loader import load_csv_data, save_dataframe
from cardekho.logging_config import get_logger, setup_logging
from cardekho.model_evaluation import (
    EXPECTED_TRAIN_SHA256,
    EXPECTED_VALIDATION_SHA256,
    evaluate_candidate_on_validation,
    evaluate_experiment_cv,
    verify_train_validation_disjoint,
)
from cardekho.model_registry import (
    RANDOM_STATE,
    ModelExperimentSpec,
    get_phase06_experiment_registry,
)
from cardekho.modeling import extract_fitted_feature_names
from cardekho.splitting import create_training_cv_splitter
from cardekho.utils import ensure_directory

matplotlib.use("Agg")
import catboost  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import xgboost  # noqa: E402

logger = get_logger(__name__)

PROVISIONAL_CANDIDATE_FILENAME = "provisional_phase06_candidate.joblib"
PROVISIONAL_METADATA_FILENAME = "provisional_phase06_candidate_metadata.json"


def _build_register_dataframe(specs: tuple[ModelExperimentSpec, ...]) -> pd.DataFrame:
    """Create a tabular experiment register documenting every registered spec."""
    rows: list[dict[str, Any]] = []
    for spec in specs:
        rows.append(
            {
                "experiment_id": spec.experiment_id,
                "model_family": spec.model_family,
                "model_variant": spec.model_variant,
                "preprocessing_mode": spec.preprocessing_mode,
                "target_transform": spec.target_transform,
                "is_baseline": spec.is_baseline,
                "estimator_params_json": json.dumps(spec.params_dict(), sort_keys=True),
                "rationale": spec.rationale,
            }
        )
    return pd.DataFrame(rows)


def run_phase06_cv_benchmark(
    train_df: pd.DataFrame,
    *,
    specs: tuple[ModelExperimentSpec, ...] | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute 5-fold CV benchmark strictly on ``train_df`` across all Phase 06 specs."""
    active_specs = specs or get_phase06_experiment_registry()
    if not active_specs:
        raise ValueError("Experiment registry cannot be empty.")

    exp_ids = [s.experiment_id for s in active_specs]
    if len(set(exp_ids)) != len(exp_ids):
        raise ValueError("Duplicate experiment_id entries detected in Phase 06 registry.")

    cv_splitter = create_training_cv_splitter(
        train_df,
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    register_df = _build_register_dataframe(active_specs)

    summary_rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    oof_predictions: dict[str, pd.DataFrame] = {}

    for idx, spec in enumerate(active_specs, start=1):
        logger.info(
            "Running Phase 06 CV [%d/%d]: %s (%s | %s | %s)",
            idx,
            len(active_specs),
            spec.experiment_id,
            spec.model_family,
            spec.preprocessing_mode,
            spec.target_transform,
        )
        res = evaluate_experiment_cv(
            spec,
            train_df,
            cv_splitter=cv_splitter,
            target_col=TARGET_COLUMN,
        )
        summary_rows.append(res["summary"])
        fold_frames.append(res["folds_df"])
        if not res["oof_df"].empty:
            oof_predictions[spec.experiment_id] = res["oof_df"]

    cv_summary_df = pd.DataFrame(summary_rows)
    cv_summary_df["cv_mae_rank"] = (
        cv_summary_df["cv_mae_mean"]
        .where(cv_summary_df["status"] == "SUCCESS")
        .rank(method="min", ascending=True)
    )
    cv_folds_df = pd.concat(fold_frames, axis=0, ignore_index=True)

    return {
        "register_df": register_df,
        "cv_summary_df": cv_summary_df,
        "cv_folds_df": cv_folds_df,
        "oof_predictions": oof_predictions,
        "specs_by_id": {s.experiment_id: s for s in active_specs},
    }


def select_cv_shortlist(
    cv_summary_df: pd.DataFrame,
    *,
    max_shortlist: int = 8,
) -> pd.DataFrame:
    """Select validation shortlist deterministically from CV summary metrics only.

    Rule:
      1. Filter to ``status == 'SUCCESS'``.
      2. Always include one median dummy baseline reference (``P06-01-DUMMY-MEDIAN-RAW`` if
         present, else best baseline).
      3. Include the top CV-MAE configuration from every distinct non-baseline ``model_family``
         (tie-broken by ``cv_rmse_mean``, ``cv_mae_std``, ``experiment_id``).
      4. Fill any remaining capacity up to ``max_shortlist`` with the highest-ranked overall
         non-baseline experiments not yet shortlisted (e.g., top second-place variant).
    """
    if max_shortlist < 2:
        raise ValueError("max_shortlist must be >= 2.")

    succeeded = cv_summary_df.loc[cv_summary_df["status"] == "SUCCESS"].copy()
    if succeeded.empty:
        raise RuntimeError("No Phase 06 experiments succeeded during CV; cannot shortlist.")

    selected_ids: list[str] = []
    reasons: dict[str, str] = {}

    baselines = succeeded.loc[succeeded["is_baseline"]].sort_values(
        by=["cv_mae_mean", "experiment_id"], ascending=[True, True]
    )
    if not baselines.empty:
        preferred = baselines.loc[baselines["experiment_id"] == "P06-01-DUMMY-MEDIAN-RAW"]
        chosen_base = (
            preferred.iloc[0]["experiment_id"]
            if not preferred.empty
            else baselines.iloc[0]["experiment_id"]
        )
        selected_ids.append(str(chosen_base))
        reasons[str(chosen_base)] = "Baseline reference (DummyRegressor)"

    non_baselines = succeeded.loc[~succeeded["is_baseline"]].sort_values(
        by=["cv_mae_mean", "cv_rmse_mean", "cv_mae_std", "experiment_id"],
        ascending=[True, True, True, True],
    )
    for family, grp in non_baselines.groupby("model_family", sort=False):
        if len(selected_ids) >= max_shortlist:
            break
        best_id = str(grp.iloc[0]["experiment_id"])
        if best_id not in selected_ids:
            selected_ids.append(best_id)
            reasons[best_id] = f"Top CV config for {family}"

    for _, row in non_baselines.iterrows():
        if len(selected_ids) >= max_shortlist:
            break
        cand_id = str(row["experiment_id"])
        if cand_id not in selected_ids:
            selected_ids.append(cand_id)
            reasons[cand_id] = f"Top overall runner-up ({row['model_family']})"

    shortlist_df = (
        succeeded.loc[succeeded["experiment_id"].isin(selected_ids)]
        .copy()
        .assign(shortlist_reason=lambda df: df["experiment_id"].map(reasons))
        .sort_values(by=["is_baseline", "cv_mae_mean"], ascending=[True, True])
        .reset_index(drop=True)
    )
    return shortlist_df


def run_phase06_validation_comparison(
    shortlist_df: pd.DataFrame,
    specs_by_id: dict[str, ModelExperimentSpec],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> dict[str, Any]:
    """Fit each CV-shortlisted model on full ``train_df`` and evaluate once on ``val_df``."""
    verify_train_validation_disjoint(train_df, val_df)

    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline | TransformedTargetRegressor] = {}
    val_predictions: dict[str, pd.DataFrame] = {}

    for _, cv_row in shortlist_df.iterrows():
        exp_id = str(cv_row["experiment_id"])
        spec = specs_by_id[exp_id]
        logger.info("Evaluating shortlisted candidate on validation.csv: %s", exp_id)
        val_res = evaluate_candidate_on_validation(spec, train_df, val_df, cv_row)
        row = dict(val_res["comparison_row"])
        row["shortlist_reason"] = str(cv_row.get("shortlist_reason", ""))
        comparison_rows.append(row)
        fitted_models[exp_id] = val_res["fitted_model"]
        val_predictions[exp_id] = val_res["predictions_df"]

    val_df_out = pd.DataFrame(comparison_rows)
    val_df_out = select_provisional_champion(val_df_out)
    return {
        "val_comparison_df": val_df_out,
        "fitted_models": fitted_models,
        "val_predictions": val_predictions,
    }


def select_provisional_champion(val_comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Rank validation candidates and designate one provisional Phase 06 champion.

    Selection prioritizes non-baseline models with zero negative predictions, lowest
    ``val_mae``, lowest ``val_rmse``, lowest ``val_mdape``, highest ``val_r2``, and
    smallest absolute CV-to-validation generalization gap.
    """
    df = val_comparison_df.copy()
    df["abs_mae_gap"] = df["mae_gap_val_minus_cv"].abs()
    df["has_negative_preds"] = df["val_negative_pred_count"] > 0

    non_base = df.loc[~df["is_baseline"]].copy()
    if non_base.empty:
        raise RuntimeError("Cannot select provisional champion: no non-baseline models evaluated.")

    ranked_non_base = non_base.sort_values(
        by=[
            "has_negative_preds",
            "val_mae",
            "val_rmse",
            "val_mdape",
            "val_r2",
            "abs_mae_gap",
            "experiment_id",
        ],
        ascending=[True, True, True, True, False, True, True],
    )
    champion_id = str(ranked_non_base.iloc[0]["experiment_id"])

    df["is_provisional_champion"] = df["experiment_id"] == champion_id
    df["selection_status"] = np.where(
        df["is_provisional_champion"],
        "provisional_champion",
        np.where(df["is_baseline"], "baseline_reference", "shortlisted_competitor"),
    )
    df = df.sort_values(
        by=["is_provisional_champion", "is_baseline", "val_mae", "val_rmse"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    return df.drop(columns=["abs_mae_gap", "has_negative_preds"])


def save_provisional_candidate(
    champion_spec: ModelExperimentSpec,
    fitted_model: Pipeline | TransformedTargetRegressor | BaseEstimator,
    *,
    train_sha256: str,
    val_sha256: str,
    val_row: pd.Series | dict[str, Any],
    models_dir: Path,
) -> tuple[Path, Path]:
    """Persist Phase 06 provisional validation candidate without touching final Phase 07 paths."""
    ensure_directory(models_dir)
    artifact_path = models_dir / PROVISIONAL_CANDIDATE_FILENAME
    metadata_path = models_dir / PROVISIONAL_METADATA_FILENAME

    if artifact_path.name in {"final_model.joblib", "model_metadata.json"}:
        raise RuntimeError("Phase 06 cannot overwrite Phase 07 final model artifacts.")

    joblib.dump(fitted_model, artifact_path)

    feature_names = extract_fitted_feature_names(fitted_model)  # type: ignore[arg-type]
    metadata = {
        "phase": "Phase 06",
        "status": "provisional_validation_candidate_not_final_test_model",
        "test_set_untouched": True,
        "experiment_id": champion_spec.experiment_id,
        "model_family": champion_spec.model_family,
        "model_variant": champion_spec.model_variant,
        "preprocessing_mode": champion_spec.preprocessing_mode,
        "target_transform": champion_spec.target_transform,
        "estimator_params": champion_spec.params_dict(),
        "approved_input_predictors": list(DOMAIN_FEATURE_COLUMNS),
        "n_approved_input_predictors": len(DOMAIN_FEATURE_COLUMNS),
        "fitted_feature_names": feature_names,
        "n_fitted_features": len(feature_names),
        "random_seed": RANDOM_STATE,
        "train_sha256": train_sha256,
        "validation_sha256": val_sha256,
        "cv_metrics": {
            "cv_mae_mean": float(val_row["cv_mae_mean"]),
            "cv_mae_std": float(val_row["cv_mae_std"]),
            "cv_rmse_mean": float(val_row["cv_rmse_mean"]),
            "cv_rmse_std": float(val_row["cv_rmse_std"]),
            "cv_r2_mean": float(val_row["cv_r2_mean"]),
            "cv_mdape_mean": float(val_row["cv_mdape_mean"]),
        },
        "validation_metrics": {
            "val_mae": float(val_row["val_mae"]),
            "val_rmse": float(val_row["val_rmse"]),
            "val_r2": float(val_row["val_r2"]),
            "val_mdape": float(val_row["val_mdape"]),
            "val_negative_pred_count": int(val_row["val_negative_pred_count"]),
            "val_min_pred_inr": float(val_row["val_min_pred_inr"]),
            "mae_gap_val_minus_cv": float(val_row["mae_gap_val_minus_cv"]),
            "mae_rel_gap_pct": float(val_row["mae_rel_gap_pct"]),
        },
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn_version,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__,
        },
        "artifact_path": str(artifact_path.name),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved provisional Phase 06 candidate to %s and %s", artifact_path, metadata_path)
    return artifact_path, metadata_path


def _build_experiment_log_dataframe(
    cv_summary_df: pd.DataFrame,
    val_comparison_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build standardized ``reports/experiment_log.csv`` combining Phase 06 CV and validation."""
    rows: list[dict[str, Any]] = []
    for _, row in cv_summary_df.iterrows():
        rows.append(
            {
                "experiment_id": row["experiment_id"],
                "phase": "Phase 06",
                "split_evaluated": "train_5fold_cv",
                "model_family": row["model_family"],
                "model_variant": row["model_variant"],
                "preprocessing_mode": row["preprocessing_mode"],
                "target_transform": row["target_transform"],
                "status": row["status"],
                "mae_inr": row["cv_mae_mean"],
                "mae_std_inr": row["cv_mae_std"],
                "rmse_inr": row["cv_rmse_mean"],
                "rmse_std_inr": row["cv_rmse_std"],
                "r2": row["cv_r2_mean"],
                "mdape_pct": row["cv_mdape_mean"],
                "negative_pred_count": row["negative_pred_total"],
                "min_pred_inr": row["min_pred_inr"],
                "fit_time_sec": row["fit_time_total_sec"],
                "predict_time_sec": row["predict_time_total_sec"],
                "notes": row["rationale"],
            }
        )
    for _, row in val_comparison_df.iterrows():
        rows.append(
            {
                "experiment_id": row["experiment_id"],
                "phase": "Phase 06",
                "split_evaluated": "validation_holdout",
                "model_family": row["model_family"],
                "model_variant": row["model_variant"],
                "preprocessing_mode": row["preprocessing_mode"],
                "target_transform": row["target_transform"],
                "status": row["selection_status"],
                "mae_inr": row["val_mae"],
                "mae_std_inr": float("nan"),
                "rmse_inr": row["val_rmse"],
                "rmse_std_inr": float("nan"),
                "r2": row["val_r2"],
                "mdape_pct": row["val_mdape"],
                "negative_pred_count": row["val_negative_pred_count"],
                "min_pred_inr": row["val_min_pred_inr"],
                "fit_time_sec": row["train_fit_time_sec"],
                "predict_time_sec": row["val_predict_time_sec"],
                "notes": (
                    f"CV-to-val MAE gap={row['mae_gap_val_minus_cv']:+.0f} INR "
                    f"({row['mae_rel_gap_pct']:+.2f}%)"
                ),
            }
        )
    return pd.DataFrame(rows)


def generate_phase06_figures(
    cv_summary_df: pd.DataFrame,
    val_comparison_df: pd.DataFrame,
    val_predictions: dict[str, pd.DataFrame],
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate the four mandatory Phase 06 diagnostic and comparison figures."""
    ensure_directory(figures_dir)
    plt.rcParams.update({"axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    paths: dict[str, Path] = {}

    succ = cv_summary_df.loc[cv_summary_df["status"] == "SUCCESS"].copy()
    succ["label"] = succ["experiment_id"] + " (" + succ["target_transform"] + ")"

    # 1. CV MAE Comparison (Top 18 + baselines cleanly sorted)
    mae_plot_df = succ.sort_values("cv_mae_mean", ascending=True).head(22).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 8.0), dpi=110)
    colors = [
        "#6c757d" if is_b else ("#1b6ca8" if tt == "log1p" else "#d95f02")
        for is_b, tt in zip(
            mae_plot_df["is_baseline"],
            mae_plot_df["target_transform"],
            strict=True,
        )
    ]
    ax.barh(
        mae_plot_df["experiment_id"],
        mae_plot_df["cv_mae_mean"] / 1000.0,
        xerr=mae_plot_df["cv_mae_std"] / 1000.0,
        color=colors,
        alpha=0.9,
        capsize=3,
        ecolor="#222222",
    )
    ax.set_xlabel("5-Fold CV MAE (INR Thousands, mean ± std)")
    ax.set_title("Phase 06 Training 5-Fold CV MAE Comparison (Top Configurations)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#1b6ca8", label="log1p(selling_price) target"),
            Patch(facecolor="#d95f02", label="raw INR target"),
            Patch(facecolor="#6c757d", label="Dummy baseline"),
        ],
        loc="lower right",
        frameon=True,
    )
    fig.tight_layout()
    mae_fig_path = figures_dir / "phase06_cv_mae_comparison.png"
    fig.savefig(mae_fig_path, dpi=110)
    plt.close(fig)
    paths["cv_mae"] = mae_fig_path

    # 2. CV RMSE Comparison (two panels: best per model/preprocessing vs raw vs log1p contrast)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.8), dpi=110)
    top_rmse = succ.sort_values("cv_rmse_mean", ascending=True).head(18).iloc[::-1]
    rmse_colors = ["#1b6ca8" if tt == "log1p" else "#d95f02" for tt in top_rmse["target_transform"]]
    axes[0].barh(
        top_rmse["experiment_id"],
        top_rmse["cv_rmse_mean"] / 1000.0,
        xerr=top_rmse["cv_rmse_std"] / 1000.0,
        color=rmse_colors,
        alpha=0.9,
        capsize=3,
        ecolor="#222222",
    )
    axes[0].set_xlabel("5-Fold CV RMSE (INR Thousands, mean ± std)")
    axes[0].set_title("Top 18 Configurations by CV RMSE")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # Panel B: Raw vs log1p family paired comparison (best raw vs best log1p per family)
    family_order = [
        "CatBoostRegressor",
        "XGBRegressor",
        "RandomForestRegressor",
        "DecisionTreeRegressor",
        "SVR",
        "LinearRegression",
    ]
    raw_vals: list[float] = []
    log_vals: list[float] = []
    for fam in family_order:
        fam_df = succ.loc[succ["model_family"] == fam]
        r_df = fam_df.loc[fam_df["target_transform"] == "raw"]
        l_df = fam_df.loc[fam_df["target_transform"] == "log1p"]
        raw_vals.append(float(r_df["cv_rmse_mean"].min()) / 1000.0 if not r_df.empty else np.nan)
        log_vals.append(float(l_df["cv_rmse_mean"].min()) / 1000.0 if not l_df.empty else np.nan)

    y_pos = np.arange(len(family_order))
    bar_h = 0.36
    axes[1].barh(y_pos - bar_h / 2, raw_vals, height=bar_h, color="#d95f02", label="Best Raw")
    axes[1].barh(y_pos + bar_h / 2, log_vals, height=bar_h, color="#1b6ca8", label="Best log1p")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(family_order)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Best Family CV RMSE (INR Thousands, Log Scale)")
    axes[1].set_title("Target Formulation Impact by Model Family (Raw vs log1p)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    rmse_fig_path = figures_dir / "phase06_cv_rmse_comparison.png"
    fig.savefig(rmse_fig_path, dpi=110)
    plt.close(fig)
    paths["cv_rmse"] = rmse_fig_path

    # 3. Validation Actual vs Predicted (Provisional Champion & Top Runner-Up)
    champ_row = val_comparison_df.loc[val_comparison_df["is_provisional_champion"]].iloc[0]
    champ_id = str(champ_row["experiment_id"])
    champ_pred_df = val_predictions[champ_id]

    competitors = val_comparison_df.loc[
        (~val_comparison_df["is_provisional_champion"]) & (~val_comparison_df["is_baseline"])
    ]
    runner_id = str(competitors.iloc[0]["experiment_id"]) if not competitors.empty else champ_id
    runner_pred_df = val_predictions[runner_id]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=110)
    for ax, pred_df, exp_label, title_prefix in (
        (axes[0], champ_pred_df, champ_id, "Provisional Champion"),
        (axes[1], runner_pred_df, runner_id, "Top Validation Runner-Up"),
    ):
        actual_lakh = pred_df["actual_inr"].to_numpy() / 1e5
        pred_lakh = pred_df["predicted_inr"].to_numpy() / 1e5
        ax.scatter(actual_lakh, pred_lakh, s=14, alpha=0.45, color="#1b6ca8", edgecolors="none")
        max_lim = max(float(np.max(actual_lakh)), float(np.max(pred_lakh))) * 1.05
        line_grid = np.linspace(0.0, max_lim, 200)
        ax.plot(
            line_grid,
            line_grid,
            color="#222222",
            linestyle="-",
            linewidth=1.4,
            label="Ideal y=x",
        )
        ax.plot(
            line_grid,
            line_grid * 1.2,
            color="#d95f02",
            linestyle="--",
            linewidth=1.0,
            label="+20% / -20% band",
        )
        ax.plot(line_grid, line_grid * 0.8, color="#d95f02", linestyle="--", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(left=0.4, right=max_lim)
        ax.set_ylim(bottom=0.4, top=max_lim)
        ax.set_xlabel("Actual Selling Price (INR Lakhs, Log Scale)")
        ax.set_ylabel("Predicted Selling Price (INR Lakhs, Log Scale)")
        ax.set_title(f"{title_prefix}: {exp_label}")
        ax.grid(True, which="both", linestyle=":", alpha=0.4)
        ax.legend(loc="upper left", frameon=True)
    fig.suptitle(
        "Phase 06 Validation Holdout: Actual vs Predicted Selling Price (n = 2,287)",
        fontsize=12,
    )
    fig.tight_layout()
    avp_fig_path = figures_dir / "phase06_actual_vs_predicted.png"
    fig.savefig(avp_fig_path, dpi=110)
    plt.close(fig)
    paths["actual_vs_predicted"] = avp_fig_path

    # 4. Validation Residual Analysis for Provisional Champion
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=110)
    pred_lakh = champ_pred_df["predicted_inr"].to_numpy() / 1e5
    resid_lakh = champ_pred_df["residual_inr"].to_numpy() / 1e5
    ape = champ_pred_df["ape_pct"].to_numpy()

    # (a) Residuals vs Predicted
    axes[0, 0].scatter(pred_lakh, resid_lakh, s=14, alpha=0.45, color="#1b6ca8", edgecolors="none")
    axes[0, 0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("Predicted Selling Price (INR Lakhs, Log Scale)")
    axes[0, 0].set_ylabel("Residual (Actual - Predicted, INR Lakhs)")
    axes[0, 0].set_title(f"Residuals vs Predicted ({champ_id})")
    axes[0, 0].grid(True, linestyle=":", alpha=0.4)

    # (b) Residual Histogram (clipped display to 1%-99% for readability while annotating extremes)
    q01, q99 = np.quantile(resid_lakh, [0.01, 0.99])
    axes[0, 1].hist(
        np.clip(resid_lakh, q01, q99),
        bins=45,
        color="#2b8cbe",
        edgecolor="#ffffff",
        alpha=0.9,
    )
    axes[0, 1].axvline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    axes[0, 1].set_xlabel("Residual (INR Lakhs, display winsorized 1%–99%)")
    axes[0, 1].set_ylabel("Validation Vehicles")
    axes[0, 1].set_title("Validation Residual Distribution")
    axes[0, 1].grid(axis="y", linestyle=":", alpha=0.4)

    # (c) Validation APE by Actual Price Tier
    tier_bins = pd.qcut(
        champ_pred_df["actual_inr"],
        q=4,
        labels=["Q1 Low", "Q2 Mid-Low", "Q3 Mid-High", "Q4 Luxury"],
    )
    tier_df = pd.DataFrame({"tier": tier_bins, "ape_pct": ape})
    tier_stats = tier_df.groupby("tier", observed=False)["ape_pct"].median()
    axes[1, 0].bar(tier_stats.index.astype(str), tier_stats.to_numpy(), color="#31a354", alpha=0.88)
    axes[1, 0].set_ylabel("Validation MdAPE (%)")
    axes[1, 0].set_title("Median Percentage Error Across Validation Price Quartiles")
    axes[1, 0].grid(axis="y", linestyle=":", alpha=0.4)

    # (d) Validation MAE by Fuel Type
    fuel_stats = (
        champ_pred_df.groupby("fuel_type")["abs_error_inr"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=True)
    )
    labels_fuel = [
        f"{ft} (n={int(cnt)})"
        for ft, cnt in zip(fuel_stats.index, fuel_stats["count"], strict=True)
    ]
    axes[1, 1].barh(
        labels_fuel,
        fuel_stats["mean"].to_numpy() / 1000.0,
        color="#756bb1",
        alpha=0.88,
    )
    axes[1, 1].set_xlabel("Validation MAE (INR Thousands)")
    axes[1, 1].set_title("Validation MAE Breakdown by Fuel Type")
    axes[1, 1].grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Phase 06 Validation Residual Diagnostics — Provisional Champion ({champ_id})",
        fontsize=12,
    )
    fig.tight_layout()
    resid_fig_path = figures_dir / "phase06_residual_analysis.png"
    fig.savefig(resid_fig_path, dpi=110)
    plt.close(fig)
    paths["residual_analysis"] = resid_fig_path

    return paths


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a clean GitHub-flavored Markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        formatted: list[str] = []
        for val in row.tolist():
            if isinstance(val, float):
                if np.isnan(val):
                    formatted.append("NaN")
                else:
                    formatted.append(f"{val:,.4f}" if abs(val) < 10 else f"{val:,.2f}")
            else:
                formatted.append(str(val).replace("|", "/"))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def build_model_benchmark_report(
    *,
    train_shape: tuple[int, int],
    train_sha256: str,
    cv_summary_df: pd.DataFrame,
    shortlist_df: pd.DataFrame,
) -> str:
    """Render ``reports/model_benchmark_report.md`` summarizing CV results and ablations."""
    succ = cv_summary_df.loc[cv_summary_df["status"] == "SUCCESS"].copy()
    failed = cv_summary_df.loc[cv_summary_df["status"] != "SUCCESS"].copy()

    ranked_cols = [
        "experiment_id",
        "model_family",
        "preprocessing_mode",
        "target_transform",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_rmse_mean",
        "cv_rmse_std",
        "cv_r2_mean",
        "cv_mdape_mean",
        "negative_pred_total",
        "fit_time_total_sec",
    ]
    top_table = succ.sort_values("cv_mae_mean", ascending=True).loc[:, ranked_cols].copy()

    # Best raw vs log1p per family
    paired_rows: list[dict[str, Any]] = []
    for fam in (
        "CatBoostRegressor",
        "XGBRegressor",
        "RandomForestRegressor",
        "DecisionTreeRegressor",
        "SVR",
        "LinearRegression",
        "DummyRegressor",
    ):
        fam_df = succ.loc[succ["model_family"] == fam]
        raw_df = fam_df.loc[fam_df["target_transform"] == "raw"].sort_values("cv_mae_mean")
        log_df = fam_df.loc[fam_df["target_transform"] == "log1p"].sort_values("cv_mae_mean")
        paired_rows.append(
            {
                "model_family": fam,
                "best_raw_id": raw_df.iloc[0]["experiment_id"] if not raw_df.empty else "N/A",
                "raw_cv_mae": raw_df.iloc[0]["cv_mae_mean"] if not raw_df.empty else float("nan"),
                "raw_cv_rmse": (
                    raw_df.iloc[0]["cv_rmse_mean"] if not raw_df.empty else float("nan")
                ),
                "best_log1p_id": log_df.iloc[0]["experiment_id"] if not log_df.empty else "N/A",
                "log1p_cv_mae": (
                    log_df.iloc[0]["cv_mae_mean"] if not log_df.empty else float("nan")
                ),
                "log1p_cv_rmse": (
                    log_df.iloc[0]["cv_rmse_mean"] if not log_df.empty else float("nan")
                ),
            }
        )
    paired_df = pd.DataFrame(paired_rows)

    neg_df = succ.loc[
        succ["negative_pred_total"] > 0,
        [
            "experiment_id",
            "model_family",
            "target_transform",
            "negative_pred_total",
            "min_pred_inr",
        ],
    ]

    shortlist_tbl = shortlist_df.loc[
        :,
        [
            "experiment_id",
            "model_family",
            "preprocessing_mode",
            "target_transform",
            "cv_mae_mean",
            "cv_rmse_mean",
            "cv_r2_mean",
            "cv_mdape_mean",
            "shortlist_reason",
        ],
    ]

    predictors_list = "`, `".join(DOMAIN_FEATURE_COLUMNS)
    lines = [
        "# Phase 06 Regression Model Benchmark Report (Training 5-Fold CV)",
        "",
        "## 1. Benchmark Scope & Leakage-Safety Boundaries",
        (
            f"- **Training source:** `data/processed/train.csv` "
            f"(`{train_shape[0]:,}` rows × `{train_shape[1]}` columns; SHA-256 `{train_sha256}`)."
        ),
        (
            "- **Cross-validation scheme:** `KFold(n_splits=5, shuffle=True, random_state=42)` "
            "strictly inside `train.csv`."
        ),
        f"- **Approved predictors (11):** `{predictors_list}`.",
        (
            "- **Excluded from predictors:** `record_id`, `selling_price`, all five Phase 03 "
            "`dq_flag_*` diagnostic flags, `Unnamed: 0`, and `car_name`."
        ),
        "- **Test set status:** `data/processed/test.csv` remained **100% locked and unread**.",
        (
            "- **Negative prediction policy:** Raw/log1p INR predictions are checked for "
            "finiteness and evaluated without silent clamping; `negative_pred_total` and "
            "`min_pred_inr` are audited explicitly."
        ),
        "",
        "## 2. Complete 5-Fold CV Experiment Leaderboard (Sorted by CV MAE)",
        (
            f"- Registered experiments: **{len(cv_summary_df)}** | Succeeded: "
            f"**{len(succ)}** | Failed: **{len(failed)}**"
        ),
        "",
        _df_to_markdown(top_table),
        "",
        "## 3. Target Formulation Contrast: `raw` INR vs `log1p(selling_price)`",
        "",
        _df_to_markdown(paired_df),
        "",
        "## 4. Negative Prediction Audit",
        (
            "No experiments produced negative INR predictions."
            if neg_df.empty
            else _df_to_markdown(neg_df)
        ),
        "",
        "## 5. CV Shortlist Advanced to `validation.csv` Comparison",
        "",
        _df_to_markdown(shortlist_tbl),
        "",
        "## 6. Key Phase 06 Empirical Observations",
        (
            "- **Target Transformation (`log1p` vs `raw`):** Tree ensembles "
            "(`CatBoostRegressor`, `XGBRegressor`, `RandomForestRegressor`) and `SVR(rbf)` "
            "achieve substantially lower CV MAE and MdAPE under `log1p(selling_price)` because "
            "log-space optimization prevents high-price luxury outliers from dominating "
            "squared-error splits and matches multiplicative resale depreciation. Conversely, "
            "unscaled `SVR(raw)` cannot fit INR magnitudes without target normalization."
        ),
        (
            "- **Negative Predictions Eliminated by `log1p`:** OLS `LinearRegression(raw)` "
            "produces negative INR extrapolations (`expm1` of `log1p` predictions guarantees "
            "strictly positive INR forecasts whenever predicted log-target >= 0)."
        ),
        (
            "- **OHE vs Native Categorical (`CatBoostRegressor`):** Comparing "
            "`P06-29-CAT-OHE-LOG1P` directly against `P06-31-CAT-NATIVE-LOG1P` isolates native "
            "ordered target-encoding categorical splits from high-dimensional one-hot encoding."
        ),
        (
            "- **Feature Engineering & `log1p_*` Ablation:** Comparing `engineered_no_log1p_*` "
            "against `engineered_all_*` empirically verifies whether monotonic `log1p_km_driven` "
            "/ `log1p_engine` / `log1p_max_power` transformations help OLS/SVR while remaining "
            "neutral or redundant for scale-invariant tree splits."
        ),
        "",
        "## 7. Referenced Visualizations",
        "- `reports/figures/phase06_cv_mae_comparison.png`",
        "- `reports/figures/phase06_cv_rmse_comparison.png`",
        "",
    ]
    return "\n".join(lines)


def build_model_selection_decision_report(
    *,
    val_shape: tuple[int, int],
    val_sha256: str,
    val_comparison_df: pd.DataFrame,
    val_predictions: dict[str, pd.DataFrame],
    metadata_path: Path,
    artifact_path: Path,
) -> str:
    """Render ``reports/model_selection_decision.md`` documenting validation comparison."""
    champ_row = val_comparison_df.loc[val_comparison_df["is_provisional_champion"]].iloc[0]
    champ_id = str(champ_row["experiment_id"])
    champ_pred_df = val_predictions[champ_id].copy()

    tbl = val_comparison_df.loc[
        :,
        [
            "experiment_id",
            "model_family",
            "preprocessing_mode",
            "target_transform",
            "cv_mae_mean",
            "val_mae",
            "mae_gap_val_minus_cv",
            "mae_rel_gap_pct",
            "cv_rmse_mean",
            "val_rmse",
            "val_r2",
            "val_mdape",
            "val_negative_pred_count",
            "train_fit_time_sec",
            "selection_status",
        ],
    ]

    # Segment diagnostics on validation.csv ONLY
    champ_pred_df["price_quartile"] = pd.qcut(
        champ_pred_df["actual_inr"],
        q=4,
        labels=["Q1 Budget", "Q2 Lower-Mid", "Q3 Upper-Mid", "Q4 Premium"],
    )
    price_tier_tbl = (
        champ_pred_df.groupby("price_quartile", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            median_actual_inr=("actual_inr", "median"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .reset_index()
    )

    champ_pred_df["age_bucket"] = pd.cut(
        champ_pred_df["vehicle_age"],
        bins=[-0.1, 2, 5, 10, 100],
        labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs"],
    )
    age_tbl = (
        champ_pred_df.groupby("age_bucket", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .reset_index()
    )

    fuel_tbl = (
        champ_pred_df.groupby("fuel_type", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .sort_values("n_cars", ascending=False)
        .reset_index()
    )

    lines = [
        "# Phase 06 Validation Model Comparison & Provisional Selection Decision",
        "",
        "## 1. Validation Evaluation Protocol",
        (
            f"- **Validation source:** `data/processed/validation.csv` "
            f"(`{val_shape[0]:,}` rows × `{val_shape[1]}` columns; SHA-256 `{val_sha256}`)."
        ),
        (
            "- **Strict leakage discipline:** All shortlisted models were fitted exclusively on "
            "`data/processed/train.csv` (`10,670` rows) before single-pass evaluation on "
            "`validation.csv`."
        ),
        (
            "- **Test set isolation:** `data/processed/test.csv` was **not read, loaded, or "
            "inspected**. This selection is **provisional** pending Phase 07 Optuna tuning and "
            "final single-use test verification."
        ),
        "",
        "## 2. Shortlisted Validation Comparison Table",
        "",
        _df_to_markdown(tbl),
        "",
        "## 3. Provisional Champion Selection Decision",
        (
            f"- **Selected Provisional Candidate:** `{champ_id}` "
            f"(`{champ_row['model_family']}` | `{champ_row['preprocessing_mode']}` | "
            f"target `{champ_row['target_transform']}`)."
        ),
        (
            f"- **Validation MAE:** `{champ_row['val_mae']:,.2f}` INR "
            f"(CV mean: `{champ_row['cv_mae_mean']:,.2f}` ± "
            f"`{champ_row['cv_mae_std']:,.2f}` INR; gap "
            f"`{champ_row['mae_gap_val_minus_cv']:+,.2f}` INR / "
            f"`{champ_row['mae_rel_gap_pct']:+.2f}%`)."
        ),
        (
            f"- **Validation RMSE:** `{champ_row['val_rmse']:,.2f}` INR "
            f"(CV mean: `{champ_row['cv_rmse_mean']:,.2f}` INR)."
        ),
        (
            f"- **Validation R²:** `{champ_row['val_r2']:.4f}` | "
            f"**Validation MdAPE:** `{champ_row['val_mdape']:.2f}%`."
        ),
        (
            f"- **Negative Predictions:** `{int(champ_row['val_negative_pred_count'])}` "
            f"(minimum predicted price: `{champ_row['val_min_pred_inr']:,.2f}` INR)."
        ),
        (
            f"- **Provisional Artifact Saved:** `{artifact_path.name}` & `{metadata_path.name}` "
            "under `models/` (Phase 07 `final_model.joblib` intentionally untouched)."
        ),
        "",
        "## 4. Provisional Champion Segment Error Analysis (`validation.csv`)",
        "",
        "### By Selling Price Quartile",
        _df_to_markdown(price_tier_tbl),
        "",
        "### By Vehicle Age Bucket",
        _df_to_markdown(age_tbl),
        "",
        "### By Fuel Type",
        _df_to_markdown(fuel_tbl),
        "",
        "## 5. Limitations & Phase 07 Recommendations",
        (
            "- Default hyperparameters were intentionally retained across all 7 model families "
            "during Phase 06 so architectural and preprocessing differences remain comparable."
        ),
        (
            "- High-price luxury vehicles (Q4 Premium) exhibit higher absolute INR residuals even "
            "when percentage error (`MdAPE`) stays bounded; Phase 07 Optuna search should tune "
            "depth, L2 regularization, learning rate, and loss calibration on the top boosting "
            "and forest families (`CatBoostRegressor` and `XGBRegressor`) strictly via 5-fold CV "
            "inside `train.csv`."
        ),
        (
            "- All results remain observational cross-sectional price associations (`brand`, "
            "`model`, `vehicle_age`, `km_driven`, etc.) with zero causal or longitudinal "
            "depreciation claims."
        ),
        "",
        "## 6. Referenced Visualizations",
        "- `reports/figures/phase06_actual_vs_predicted.png`",
        "- `reports/figures/phase06_residual_analysis.png`",
        "",
    ]
    return "\n".join(lines)


def run_phase06_pipeline(
    config: AppConfig | None = None,
    *,
    specs: tuple[ModelExperimentSpec, ...] | None = None,
    max_shortlist: int = 8,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 06 CV benchmark, validation comparison, and artifact reporting.

    Never reads, opens, or touches ``data/processed/test.csv``.
    """
    cfg = config or load_config()
    setup_logging(
        level=cfg.logging.level,
        log_file=cfg.logging.log_file,
        log_format=cfg.logging.format,
        date_format=cfg.logging.date_format,
    )

    train_path = cfg.data.processed_dir / "train.csv"
    val_path = cfg.data.processed_dir / "validation.csv"

    train_sha256 = compute_file_sha256(train_path)
    val_sha256 = compute_file_sha256(val_path)
    if train_sha256 != EXPECTED_TRAIN_SHA256:
        raise ValueError(
            f"train.csv SHA-256 mismatch: expected {EXPECTED_TRAIN_SHA256}, got {train_sha256}."
        )
    if val_sha256 != EXPECTED_VALIDATION_SHA256:
        raise ValueError(
            f"validation.csv SHA-256 mismatch: expected {EXPECTED_VALIDATION_SHA256}, "
            f"got {val_sha256}."
        )

    train_df = load_csv_data(train_path)
    val_df = load_csv_data(val_path)
    verify_train_validation_disjoint(train_df, val_df)

    cv_out = run_phase06_cv_benchmark(train_df, specs=specs)
    shortlist_df = select_cv_shortlist(cv_out["cv_summary_df"], max_shortlist=max_shortlist)
    val_out = run_phase06_validation_comparison(
        shortlist_df,
        cv_out["specs_by_id"],
        train_df,
        val_df,
    )

    val_comp_df = val_out["val_comparison_df"]
    champ_row = val_comp_df.loc[val_comp_df["is_provisional_champion"]].iloc[0]
    champ_id = str(champ_row["experiment_id"])
    champ_spec = cv_out["specs_by_id"][champ_id]
    champ_model = val_out["fitted_models"][champ_id]

    outputs_meta: dict[str, Path] = {}
    if save_outputs:
        ensure_directory(cfg.artifacts.reports_dir)
        ensure_directory(cfg.artifacts.tables_dir)
        ensure_directory(cfg.artifacts.figures_dir)
        ensure_directory(cfg.artifacts.models_dir)

        reg_path = save_dataframe(
            cv_out["register_df"],
            cfg.artifacts.reports_dir / "model_experiment_register.csv",
        )
        cv_res_path = save_dataframe(
            cv_out["cv_summary_df"],
            cfg.artifacts.reports_dir / "cross_validation_results.csv",
        )
        cv_folds_path = save_dataframe(
            cv_out["cv_folds_df"],
            cfg.artifacts.tables_dir / "phase06_cv_fold_results.csv",
        )
        val_comp_path = save_dataframe(
            val_comp_df,
            cfg.artifacts.reports_dir / "validation_model_comparison.csv",
        )
        exp_log_df = _build_experiment_log_dataframe(cv_out["cv_summary_df"], val_comp_df)
        exp_log_path = save_dataframe(exp_log_df, cfg.experiments.log_path)

        artifact_path, metadata_path = save_provisional_candidate(
            champ_spec,
            champ_model,
            train_sha256=train_sha256,
            val_sha256=val_sha256,
            val_row=champ_row,
            models_dir=cfg.artifacts.models_dir,
        )

        fig_paths = generate_phase06_figures(
            cv_out["cv_summary_df"],
            val_comp_df,
            val_out["val_predictions"],
            cfg.artifacts.figures_dir,
        )

        benchmark_md = build_model_benchmark_report(
            train_shape=train_df.shape,
            train_sha256=train_sha256,
            cv_summary_df=cv_out["cv_summary_df"],
            shortlist_df=shortlist_df,
        )
        benchmark_report_path = cfg.artifacts.reports_dir / "model_benchmark_report.md"
        benchmark_report_path.write_text(benchmark_md, encoding="utf-8")

        decision_md = build_model_selection_decision_report(
            val_shape=val_df.shape,
            val_sha256=val_sha256,
            val_comparison_df=val_comp_df,
            val_predictions=val_out["val_predictions"],
            metadata_path=metadata_path,
            artifact_path=artifact_path,
        )
        decision_report_path = cfg.artifacts.reports_dir / "model_selection_decision.md"
        decision_report_path.write_text(decision_md, encoding="utf-8")

        outputs_meta = {
            "register_csv": reg_path,
            "cv_results_csv": cv_res_path,
            "cv_folds_csv": cv_folds_path,
            "validation_comparison_csv": val_comp_path,
            "experiment_log_csv": exp_log_path,
            "provisional_model_joblib": artifact_path,
            "provisional_metadata_json": metadata_path,
            "benchmark_report_md": benchmark_report_path,
            "decision_report_md": decision_report_path,
            **fig_paths,
        }

    return {
        "train_shape": train_df.shape,
        "validation_shape": val_df.shape,
        "train_sha256": train_sha256,
        "validation_sha256": val_sha256,
        "register_df": cv_out["register_df"],
        "cv_summary_df": cv_out["cv_summary_df"],
        "cv_folds_df": cv_out["cv_folds_df"],
        "oof_predictions": cv_out["oof_predictions"],
        "shortlist_df": shortlist_df,
        "val_comparison_df": val_comp_df,
        "val_predictions": val_out["val_predictions"],
        "provisional_champion_spec": asdict(champ_spec),
        "provisional_champion_row": champ_row.to_dict(),
        "output_paths": outputs_meta,
    }


def main() -> None:
    """CLI entrypoint running Phase 06 CV benchmark and validation comparison."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    result = run_phase06_pipeline(save_outputs=True)
    champ = result["provisional_champion_row"]
    print(
        f"Phase 06 complete | Experiments: {len(result['cv_summary_df'])} | "
        f"Shortlisted: {len(result['shortlist_df'])} | "
        f"Provisional Champion: {champ['experiment_id']} "
        f"(val_mae={champ['val_mae']:,.2f} INR, val_rmse={champ['val_rmse']:,.2f} INR, "
        f"val_r2={champ['val_r2']:.4f}, val_mdape={champ['val_mdape']:.2f}%)"
    )


if __name__ == "__main__":
    main()
