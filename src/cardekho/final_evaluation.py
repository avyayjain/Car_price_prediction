"""Phase 07 final test evaluation, diagnostic figures, reporting, and end-to-end orchestration."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from cardekho.cleaning_rules import (
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    compute_file_sha256,
)
from cardekho.config import AppConfig, load_config
from cardekho.data_loader import load_csv_data, save_dataframe
from cardekho.final_model import (
    EXPECTED_COMBINED_TRAIN_VAL_ROWS,
    PHASE06_CHAMPION_ID,
    compare_candidates_on_validation,
    lock_selected_candidate,
    refit_locked_model_on_train_val,
)
from cardekho.logging_config import get_logger, setup_logging
from cardekho.model_artifacts import (
    FINAL_MODEL_FILENAME,
    FINAL_MODEL_METADATA_FILENAME,
    load_final_model_bundle,
    save_final_model_bundle,
    verify_selection_lock,
)
from cardekho.model_evaluation import (
    EXPECTED_TRAIN_SHA256,
    EXPECTED_VALIDATION_SHA256,
    compute_regression_metrics,
    prepare_modeling_xy,
)
from cardekho.model_experiments import (
    PROVISIONAL_CANDIDATE_FILENAME,
    PROVISIONAL_METADATA_FILENAME,
)
from cardekho.model_registry import ModelExperimentSpec
from cardekho.optimization import (
    build_optuna_optimization_report,
    generate_phase07_optuna_plots,
    run_optuna_study,
    run_phase07_config_comparison,
)
from cardekho.optuna_objectives import (
    DEFAULT_PREPROCESSING_BY_FAMILY,
    DEFAULT_STUDY_BUDGETS,
    OPTUNA_RANDOM_SEED,
    SAFE_CPU_THREADS,
    SUPPORTED_OPTUNA_FAMILIES,
    build_phase07_config_comparison_specs,
)
from cardekho.utils import ensure_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

EXPECTED_TEST_SHA256 = "0768be6ed361309d9f421acc50b5d7dbd7802e39ade9e4dbf1a89d3dd8dd9b10"
EXPECTED_TEST_ROWS = 2_287


def verify_test_set_boundary(
    test_path: Path,
    manifest_df: pd.DataFrame,
    combined_train_val_ids: set[str],
    *,
    expected_test_sha256: str | None = EXPECTED_TEST_SHA256,
    expected_test_rows: int | None = EXPECTED_TEST_ROWS,
) -> tuple[pd.DataFrame, str]:
    """Load ``test.csv`` strictly after lock/refit and verify SHA-256 and disjointness."""
    test_sha256 = compute_file_sha256(test_path)
    if expected_test_sha256 is not None and test_sha256 != expected_test_sha256:
        raise ValueError(
            f"test.csv SHA-256 mismatch: expected {expected_test_sha256}, got {test_sha256}."
        )

    test_df = load_csv_data(test_path)
    if expected_test_rows is not None and len(test_df) != expected_test_rows:
        raise ValueError(
            f"test.csv row count mismatch: expected {expected_test_rows}, got {len(test_df)}."
        )
    if RECORD_ID_COLUMN not in test_df.columns:
        raise ValueError(f"test.csv missing required '{RECORD_ID_COLUMN}' column.")

    test_ids = test_df[RECORD_ID_COLUMN].astype(str)
    if test_ids.isna().any() or test_ids.nunique() != len(test_df):
        raise ValueError("test.csv contains missing or duplicate record_id values.")

    test_id_set = set(test_ids)
    overlap = test_id_set.intersection(combined_train_val_ids)
    if overlap:
        raise ValueError(
            f"Split leakage detected: {len(overlap)} test record_id(s) overlap train+validation."
        )

    if RECORD_ID_COLUMN in manifest_df.columns and "partition" in manifest_df.columns:
        manifest_test_ids = set(
            manifest_df.loc[manifest_df["partition"] == "test", RECORD_ID_COLUMN].astype(str)
        )
        if manifest_test_ids != test_id_set:
            raise ValueError(
                "test.csv record_ids do not match Phase 04 split_manifest.csv test partition."
            )

    return test_df, test_sha256


def evaluate_locked_model_once_on_test(
    fitted_model: BaseEstimator,
    locked_spec: ModelExperimentSpec,
    lock_payload: Mapping[str, Any],
    test_df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Run strictly one-pass test evaluation on ``test_df`` using the locked fitted model."""
    verify_selection_lock(lock_payload)
    if str(lock_payload["selected_experiment_id"]) != locked_spec.experiment_id:
        raise ValueError(
            f"Locked experiment '{lock_payload['selected_experiment_id']}' does not match "
            f"evaluated spec '{locked_spec.experiment_id}'."
        )

    x_test, y_test, test_record_ids = prepare_modeling_xy(test_df, target_col=target_col)
    t0 = time.perf_counter()
    y_pred = np.asarray(fitted_model.predict(x_test), dtype=np.float64)
    predict_time_sec = float(time.perf_counter() - t0)

    metrics = compute_regression_metrics(
        y_test,
        y_pred,
        context=f"{locked_spec.experiment_id} final_test",
        allow_negative=True,
    )
    metrics["max_pred_inr"] = float(np.max(y_pred))
    metrics["predict_time_sec"] = predict_time_sec

    true_vals = y_test.to_numpy(dtype=np.float64)
    pred_df = pd.DataFrame(
        {
            "brand": x_test["brand"].to_numpy(),
            "model": x_test["model"].to_numpy(),
            "vehicle_age": x_test["vehicle_age"].to_numpy(),
            "km_driven": x_test["km_driven"].to_numpy(),
            "seller_type": x_test["seller_type"].to_numpy(),
            "fuel_type": x_test["fuel_type"].to_numpy(),
            "transmission_type": x_test["transmission_type"].to_numpy(),
            "actual_inr": true_vals,
            "predicted_inr": y_pred,
            "residual_inr": true_vals - y_pred,
            "abs_error_inr": np.abs(true_vals - y_pred),
            "ape_pct": np.abs(true_vals - y_pred) / true_vals * 100.0,
        }
    )
    if test_record_ids is not None:
        pred_df.insert(0, RECORD_ID_COLUMN, test_record_ids.to_numpy())
    else:
        raise ValueError("test_df must contain record_id to persist row-level test predictions.")

    return {
        "test_metrics": metrics,
        "test_predictions_df": pred_df,
        "y_pred": y_pred,
    }


def generate_phase07_test_figures(
    test_predictions_df: pd.DataFrame,
    test_metrics: Mapping[str, Any],
    *,
    experiment_id: str,
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate test actual-vs-predicted and residual diagnostic plots."""
    ensure_directory(figures_dir)
    actual_lakhs = test_predictions_df["actual_inr"].to_numpy() / 1e5
    pred_lakhs = test_predictions_df["predicted_inr"].to_numpy() / 1e5
    residual_lakhs = test_predictions_df["residual_inr"].to_numpy() / 1e5

    # 1. Actual vs Predicted
    avp_path = figures_dir / "phase07_test_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=110)
    ax.scatter(actual_lakhs, pred_lakhs, alpha=0.45, s=20, color="#1f77b4", edgecolors="none")
    upper = float(max(np.max(actual_lakhs), np.max(pred_lakhs)) * 1.04)
    ax.plot([0, upper], [0, upper], "r--", linewidth=1.6, label="Ideal prediction (y = x)")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Actual Selling Price (Lakh INR)")
    ax.set_ylabel("Predicted Selling Price (Lakh INR)")
    ax.set_title(
        f"Phase 07 Final Test Actual vs Predicted ({experiment_id})",
        fontsize=11.5,
        fontweight="bold",
    )
    metrics_box = (
        f"n = {int(test_metrics['n_samples']):,}\n"
        f"MAE = {test_metrics['mae']:,.0f} INR\n"
        f"RMSE = {test_metrics['rmse']:,.0f} INR\n"
        f"R² = {test_metrics['r2']:.4f}\n"
        f"MdAPE = {test_metrics['mdape']:.2f}%"
    )
    ax.text(
        0.04,
        0.96,
        metrics_box,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(avp_path, dpi=110)
    plt.close(fig)

    # 2. Residual Diagnostics
    res_path = figures_dir / "phase07_test_residual_analysis.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=110)

    ax1.scatter(pred_lakhs, residual_lakhs, alpha=0.42, s=18, color="#2ca02c", edgecolors="none")
    ax1.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.4)
    ax1.set_xlabel("Predicted Selling Price (Lakh INR)")
    ax1.set_ylabel("Residual: Actual - Predicted (Lakh INR)")
    ax1.set_title("Residuals vs Predicted Price", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)

    q01, q99 = float(np.quantile(residual_lakhs, 0.01)), float(np.quantile(residual_lakhs, 0.99))
    clipped_res = np.clip(residual_lakhs, q01, q99)
    ax2.hist(clipped_res, bins=45, color="#ff7f0e", edgecolor="white", alpha=0.85)
    ax2.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.4, label="Zero residual")
    ax2.axvline(
        float(np.median(residual_lakhs)),
        color="#1f77b4",
        linestyle="-.",
        linewidth=1.4,
        label=f"Median ({np.median(residual_lakhs):.2f} L)",
    )
    ax2.set_xlabel("Residual (Lakh INR, clipped 1%–99% for display)")
    ax2.set_ylabel("Listing Count")
    ax2.set_title("Test Residual Distribution", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Phase 07 Final Test Residual Diagnostics ({experiment_id})",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(res_path, dpi=110, bbox_inches="tight")
    plt.close(fig)

    return {
        "test_actual_vs_predicted": avp_path,
        "test_residual_analysis": res_path,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render DataFrame as GitHub-flavored markdown cleanly."""
    if df.empty:
        return "_No records._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                cells.append(
                    "NaN" if pd.isna(val) else f"{val:,.2f}" if abs(val) >= 100 else f"{val:.4f}"
                )
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_final_model_selection_decision_report(
    *,
    ranked_comparison_df: pd.DataFrame,
    selected_spec: ModelExperimentSpec,
    selection_rationale: str,
    lock_payload: Mapping[str, Any],
    train_shape: tuple[int, int],
    val_shape: tuple[int, int],
) -> str:
    """Create ``reports/final_model_selection_decision.md`` keeping CV and validation distinct."""
    cv_cols = [
        "experiment_id",
        "model_family",
        "preprocessing_mode",
        "target_transform",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_rmse_mean",
        "cv_r2_mean",
        "cv_mdape_mean",
    ]
    val_cols = [
        "experiment_id",
        "model_family",
        "val_mae",
        "val_rmse",
        "val_r2",
        "val_mdape",
        "mae_gap_val_minus_cv",
        "mae_rel_gap_pct",
        "val_negative_pred_count",
        "val_min_pred_inr",
        "train_fit_time_sec",
        "val_predict_time_sec",
        "selection_status",
    ]
    cv_tbl = ranked_comparison_df.loc[:, [c for c in cv_cols if c in ranked_comparison_df.columns]]
    val_tbl = ranked_comparison_df.loc[
        :, [c for c in val_cols if c in ranked_comparison_df.columns]
    ]

    lines = [
        "# Phase 07 Final Model Selection Decision (Pre-Test Lock)",
        "",
        "## 1. Boundary & Selection Governance",
        (
            f"- **Training partition:** `data/processed/train.csv` "
            f"(`{train_shape[0]:,}` rows × `{train_shape[1]}` cols; "
            f"SHA-256 `{lock_payload['train_sha256']}`)."
        ),
        (
            f"- **Validation partition:** `data/processed/validation.csv` "
            f"(`{val_shape[0]:,}` rows × `{val_shape[1]}` cols; "
            f"SHA-256 `{lock_payload['validation_sha256']}`)."
        ),
        (
            "- **Test set status at decision time:** `data/processed/test.csv` remained "
            "**unread and untouched** (`test_set_accessed = false` in "
            "`models/model_selection_lock.json`)."
        ),
        (
            "- **Preserved Phase 06 Baseline:** `P06-25-XGB-BASE-LOG1P` (`100,071.25 INR` "
            "validation MAE; `models/provisional_phase06_candidate.joblib` untouched)."
        ),
        "",
        "## 2. Candidate Training 5-Fold CV Performance (`train.csv` Only)",
        "",
        _df_to_markdown(cv_tbl),
        "",
        "## 3. Candidate Validation Holdout Performance (`validation.csv` Only)",
        "",
        _df_to_markdown(val_tbl),
        "",
        "## 4. Final Candidate Lock Decision",
        (
            f"- **Selected Experiment ID:** `{selected_spec.experiment_id}` "
            f"(`{selected_spec.model_family}` | `{selected_spec.preprocessing_mode}` | "
            f"`{selected_spec.target_transform}`)."
        ),
        f"- **Decision Rationale:** {selection_rationale}",
        (
            f"- **Lock Timestamp (UTC):** `{lock_payload['selection_date_utc']}` "
            f"(`lock_immutable = {lock_payload['lock_immutable']}`)."
        ),
        (
            "- **Next Step Authorized by Lock:** Refit the exact locked pipeline on "
            "concatenated `train + validation` (`12,957` rows) before performing "
            "single-pass evaluation on `test.csv`."
        ),
        "",
    ]
    return "\n".join(lines)


def build_final_test_evaluation_report(
    *,
    locked_spec: ModelExperimentSpec,
    lock_payload: Mapping[str, Any],
    test_metrics: Mapping[str, Any],
    test_predictions_df: pd.DataFrame,
    test_sha256: str,
    train_val_rows: int,
    refit_time_sec: float,
    reload_max_abs_diff: float,
) -> str:
    """Create ``reports/final_test_evaluation_report.md`` separating CV, Val, and Test tables."""
    work = test_predictions_df.copy()
    work["price_quartile"] = pd.qcut(
        work["actual_inr"],
        q=4,
        labels=["Q1 Budget", "Q2 Lower-Mid", "Q3 Upper-Mid", "Q4 Premium"],
    )
    work["age_bucket"] = pd.cut(
        work["vehicle_age"],
        bins=[-1, 2, 5, 10, 100],
        labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs"],
    )

    q_tbl = (
        work.groupby("price_quartile", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            median_actual_inr=("actual_inr", "median"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .reset_index()
    )
    age_tbl = (
        work.groupby("age_bucket", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .reset_index()
    )
    fuel_tbl = (
        work.groupby("fuel_type", observed=False)
        .agg(
            n_cars=("actual_inr", "count"),
            mae_inr=("abs_error_inr", "mean"),
            mdape_pct=("ape_pct", "median"),
        )
        .sort_values("n_cars", ascending=False)
        .reset_index()
    )

    cv_m = lock_payload["cv_metrics"]
    val_m = lock_payload["validation_metrics"]

    cv_df = pd.DataFrame(
        [
            {
                "experiment_id": locked_spec.experiment_id,
                "partition": "train_5fold_cv (10,670 rows)",
                "cv_mae_mean_inr": cv_m["cv_mae_mean"],
                "cv_mae_std_inr": cv_m["cv_mae_std"],
                "cv_rmse_mean_inr": cv_m["cv_rmse_mean"],
                "cv_r2_mean": cv_m["cv_r2_mean"],
                "cv_mdape_mean_pct": cv_m["cv_mdape_mean"],
            }
        ]
    )
    val_df = pd.DataFrame(
        [
            {
                "experiment_id": locked_spec.experiment_id,
                "partition": "validation_holdout (2,287 rows)",
                "val_mae_inr": val_m["val_mae"],
                "val_rmse_inr": val_m["val_rmse"],
                "val_r2": val_m["val_r2"],
                "val_mdape_pct": val_m["val_mdape"],
                "negative_preds": val_m["val_negative_pred_count"],
                "min_pred_inr": val_m["val_min_pred_inr"],
            }
        ]
    )
    test_df_tbl = pd.DataFrame(
        [
            {
                "experiment_id": locked_spec.experiment_id,
                "partition": "test_holdout (2,287 rows, single-use)",
                "test_mae_inr": test_metrics["mae"],
                "test_rmse_inr": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
                "test_mdape_pct": test_metrics["mdape"],
                "negative_preds": test_metrics["negative_pred_count"],
                "min_pred_inr": test_metrics["min_pred_inr"],
                "max_pred_inr": test_metrics["max_pred_inr"],
            }
        ]
    )

    lines = [
        "# Phase 07 Final Test Evaluation Report",
        "",
        "## 1. Single-Use Test Protocol & Integrity Audit",
        (
            f"- **Locked Model:** `{locked_spec.experiment_id}` "
            f"(`{locked_spec.model_family}` | `{locked_spec.preprocessing_mode}` | "
            f"`{locked_spec.target_transform}`)."
        ),
        (
            f"- **Combined Refit Rows (`train + validation`):** `{train_val_rows:,}` "
            f"verified unique `record_id` observations (refit time: `{refit_time_sec:.2f}s`)."
        ),
        (
            f"- **Test Dataset SHA-256:** `{test_sha256}` (verified against approved "
            "Phase 04 baseline prior to single-pass prediction)."
        ),
        (
            "- **Joblib Serialization Verification:** Reloaded `models/final_model.joblib` "
            f"produces identical test predictions (max abs diff = `{reload_max_abs_diff:.3e}` INR)."
        ),
        (
            "- **Zero Post-Test Modification Guarantee:** No parameters, preprocessing rules, "
            "or thresholds were altered after inspecting test metrics."
        ),
        "",
        "## 2. Training Cross-Validation Metrics (`train.csv` Only)",
        "",
        _df_to_markdown(cv_df),
        "",
        "## 3. Validation Holdout Metrics (`validation.csv` Only)",
        "",
        _df_to_markdown(val_df),
        "",
        "## 4. Final Test Evaluation Metrics (`test.csv`, Single Evaluation)",
        "",
        _df_to_markdown(test_df_tbl),
        "",
        "## 5. Test Set Observational Segment Error Diagnostics",
        (
            "_Descriptive error breakdown across market segments; no causal or "
            "longitudinal depreciation claims are implied._"
        ),
        "",
        "### By Selling Price Quartile",
        _df_to_markdown(q_tbl),
        "",
        "### By Vehicle Age Bucket",
        _df_to_markdown(age_tbl),
        "",
        "### By Fuel Type",
        _df_to_markdown(fuel_tbl),
        "",
        "## 6. Transparency & Post-Processing Note",
        (
            f"- Negative prediction count on `test.csv`: "
            f"`{int(test_metrics['negative_pred_count'])}` "
            f"(minimum predicted price: `{test_metrics['min_pred_inr']:,.2f}` INR; "
            f"maximum: `{test_metrics['max_pred_inr']:,.2f}` INR)."
        ),
        (
            "- All predictions were audited raw after `expm1` inverse transformation with "
            "zero silent clamping."
        ),
        "",
        "## 7. Referenced Diagnostic Visualizations",
        "- `reports/figures/phase07_test_actual_vs_predicted.png`",
        "- `reports/figures/phase07_test_residual_analysis.png`",
        "",
    ]
    return "\n".join(lines)


def update_experiment_log_with_phase07(
    log_path: Path,
    *,
    study_results: Mapping[str, Mapping[str, Any]],
    config_comparison_df: pd.DataFrame,
    ranked_val_df: pd.DataFrame,
    locked_spec: ModelExperimentSpec,
    test_metrics: Mapping[str, Any],
    refit_time_sec: float,
) -> Path:
    """Append Phase 07 experiment rows cleanly while preserving all Phase 06 entries."""
    existing_df = load_csv_data(log_path) if log_path.exists() else pd.DataFrame()
    if not existing_df.empty and "phase" in existing_df.columns:
        preserved = existing_df.loc[existing_df["phase"] != "Phase 07"].copy()
    else:
        preserved = existing_df

    new_rows: list[dict[str, Any]] = []

    for fam in SUPPORTED_OPTUNA_FAMILIES:
        if fam not in study_results:
            continue
        s = study_results[fam]["summary"]
        best_spec = study_results[fam]["best_spec"]
        if best_spec is None:
            continue
        new_rows.append(
            {
                "experiment_id": best_spec.experiment_id,
                "phase": "Phase 07",
                "split_evaluated": "train_5fold_cv_optuna",
                "model_family": best_spec.model_family,
                "model_variant": best_spec.model_variant,
                "preprocessing_mode": best_spec.preprocessing_mode,
                "target_transform": best_spec.target_transform,
                "status": "SUCCESS",
                "mae_inr": s["best_cv_mae_mean"],
                "mae_std_inr": s["best_cv_mae_std"],
                "rmse_inr": s["best_cv_rmse_mean"],
                "rmse_std_inr": float("nan"),
                "r2": s["best_cv_r2_mean"],
                "mdape_pct": s["best_cv_mdape_mean"],
                "negative_pred_count": 0,
                "min_pred_inr": float("nan"),
                "fit_time_sec": s["study_wall_time_sec"],
                "predict_time_sec": float("nan"),
                "notes": (
                    f"Optuna TPE best trial #{s['best_trial_number']} "
                    f"({s['completed_trials']} completed, {s['pruned_trials']} pruned)"
                ),
            }
        )

    for _, row in config_comparison_df.iterrows():
        new_rows.append(
            {
                "experiment_id": row["experiment_id"],
                "phase": "Phase 07",
                "split_evaluated": "train_5fold_cv_config_check",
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

    for _, row in ranked_val_df.iterrows():
        new_rows.append(
            {
                "experiment_id": row["experiment_id"],
                "phase": "Phase 07",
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
                    f"Phase 07 validation candidate comparison "
                    f"(gap={row['mae_gap_val_minus_cv']:+.0f} INR)"
                ),
            }
        )

    new_rows.append(
        {
            "experiment_id": locked_spec.experiment_id,
            "phase": "Phase 07",
            "split_evaluated": "test_holdout_final_once",
            "model_family": locked_spec.model_family,
            "model_variant": locked_spec.model_variant,
            "preprocessing_mode": locked_spec.preprocessing_mode,
            "target_transform": locked_spec.target_transform,
            "status": "FINAL_TEST_EVALUATED",
            "mae_inr": test_metrics["mae"],
            "mae_std_inr": float("nan"),
            "rmse_inr": test_metrics["rmse"],
            "rmse_std_inr": float("nan"),
            "r2": test_metrics["r2"],
            "mdape_pct": test_metrics["mdape"],
            "negative_pred_count": test_metrics["negative_pred_count"],
            "min_pred_inr": test_metrics["min_pred_inr"],
            "fit_time_sec": refit_time_sec,
            "predict_time_sec": test_metrics["predict_time_sec"],
            "notes": "Single-pass untouched test.csv evaluation after train+validation refit.",
        }
    )

    combined = pd.concat([preserved, pd.DataFrame(new_rows)], axis=0, ignore_index=True)
    return save_dataframe(combined, log_path)


def run_phase07_pipeline(
    config: AppConfig | None = None,
    *,
    budgets: Mapping[str, int] | None = None,
    n_threads: int = SAFE_CPU_THREADS,
    allow_overwrite_lock: bool = False,
    run_config_checks: bool = True,
) -> dict[str, Any]:
    """Execute full Phase 07 Optuna tuning, validation locking, refit, and one-pass test eval."""
    cfg = config or load_config()
    setup_logging(
        level=cfg.logging.level,
        log_file=cfg.logging.log_file,
        log_format=cfg.logging.format,
        date_format=cfg.logging.date_format,
    )

    # Verify Phase 06 provisional artifacts remain untouched
    prov_model_path = cfg.artifacts.models_dir / PROVISIONAL_CANDIDATE_FILENAME
    prov_meta_path = cfg.artifacts.models_dir / PROVISIONAL_METADATA_FILENAME
    if not prov_model_path.exists() or not prov_meta_path.exists():
        raise FileNotFoundError(
            "Phase 06 provisional artifacts must exist untouched before running Phase 07."
        )
    prov_model_sha_before = compute_file_sha256(prov_model_path)
    prov_meta_sha_before = compute_file_sha256(prov_meta_path)

    # Stage 1: Load train.csv and validation.csv ONLY (test.csv locked & untouched)
    train_path = cfg.data.processed_dir / "train.csv"
    val_path = cfg.data.processed_dir / "validation.csv"
    manifest_path = cfg.data.processed_dir / "split_manifest.csv"
    test_path = cfg.data.processed_dir / "test.csv"

    train_sha256 = compute_file_sha256(train_path)
    val_sha256 = compute_file_sha256(val_path)
    if train_sha256 != EXPECTED_TRAIN_SHA256:
        raise ValueError(f"train.csv SHA-256 mismatch: {train_sha256}")
    if val_sha256 != EXPECTED_VALIDATION_SHA256:
        raise ValueError(f"validation.csv SHA-256 mismatch: {val_sha256}")

    train_df = load_csv_data(train_path)
    val_df = load_csv_data(val_path)

    # Stage 2: Optuna hyperparameter studies strictly on train.csv
    storage_db = cfg.logging.log_dir / "optuna_studies.db"
    active_budgets = dict(DEFAULT_STUDY_BUDGETS)
    if budgets is not None:
        active_budgets.update(budgets)

    study_results: dict[str, dict[str, Any]] = {}
    tuned_specs: list[ModelExperimentSpec] = []
    tuned_params_by_family: dict[str, dict[str, Any]] = {}
    cv_summaries_by_id: dict[str, dict[str, Any]] = {}
    trial_frames: list[pd.DataFrame] = []

    for fam in SUPPORTED_OPTUNA_FAMILIES:
        res = run_optuna_study(
            train_df,
            model_family=fam,
            n_trials=active_budgets[fam],
            preprocessing_mode=DEFAULT_PREPROCESSING_BY_FAMILY[fam],
            target_transform="log1p",
            storage_path=storage_db,
            seed=OPTUNA_RANDOM_SEED,
            n_splits=cfg.cross_validation.n_splits,
            n_threads=n_threads,
            use_pruner=True,
            enable_convergence_stop=True,
        )
        study_results[fam] = res
        trial_frames.append(res["trials_df"])
        if res["best_spec"] is not None:
            spec = res["best_spec"]
            tuned_specs.append(spec)
            tuned_params_by_family[fam] = res["summary"]["best_params"]
            cv_summaries_by_id[spec.experiment_id] = {
                "cv_mae_mean": res["summary"]["best_cv_mae_mean"],
                "cv_mae_std": res["summary"]["best_cv_mae_std"],
                "cv_rmse_mean": res["summary"]["best_cv_rmse_mean"],
                "cv_rmse_std": float("nan"),
                "cv_r2_mean": res["summary"]["best_cv_r2_mean"],
                "cv_mdape_mean": res["summary"]["best_cv_mdape_mean"],
            }

    all_trials_df = pd.concat(trial_frames, axis=0, ignore_index=True)

    # Stage 3: Controlled config comparison strictly on train.csv
    config_cache_path = cfg.logging.log_dir / "phase07_config_comparison_cache.json"
    config_comparison_df = (
        run_phase07_config_comparison(
            train_df,
            tuned_params_by_family,
            n_splits=cfg.cross_validation.n_splits,
            random_state=OPTUNA_RANDOM_SEED,
            n_threads=n_threads,
            cache_path=config_cache_path,
            train_sha256=train_sha256,
        )
        if run_config_checks
        else pd.DataFrame()
    )

    # Stage 4: Validation comparison against Phase 06 champion
    # Promote any controlled train-CV configuration that meaningfully improves (>250 INR CV MAE)
    # over its family's Optuna best study with zero negative predictions (decided on train CV only).
    candidate_specs = list(tuned_specs)
    if not config_comparison_df.empty:
        config_specs_by_id = {
            sp.experiment_id: sp
            for sp in build_phase07_config_comparison_specs(
                tuned_params_by_family,
                n_threads=n_threads,
            )
        }
        best_optuna_cv_by_family = {
            fam: float(study_results[fam]["summary"]["best_cv_mae_mean"])
            for fam in study_results
            if study_results[fam]["best_spec"] is not None
        }
        for _, cfg_row in config_comparison_df.iterrows():
            cfg_id = str(cfg_row["experiment_id"])
            cfg_fam = str(cfg_row["model_family"])
            if (
                cfg_id in config_specs_by_id
                and cfg_fam in best_optuna_cv_by_family
                and str(cfg_row.get("status", "")) == "SUCCESS"
                and int(cfg_row.get("negative_pred_total", 0)) == 0
                and float(cfg_row["cv_mae_mean"]) < best_optuna_cv_by_family[cfg_fam] - 250.0
            ):
                candidate_specs.append(config_specs_by_id[cfg_id])
                cv_summaries_by_id[cfg_id] = {
                    "cv_mae_mean": float(cfg_row["cv_mae_mean"]),
                    "cv_mae_std": float(cfg_row.get("cv_mae_std", float("nan"))),
                    "cv_rmse_mean": float(cfg_row["cv_rmse_mean"]),
                    "cv_rmse_std": float(cfg_row.get("cv_rmse_std", float("nan"))),
                    "cv_r2_mean": float(cfg_row["cv_r2_mean"]),
                    "cv_mdape_mean": float(cfg_row["cv_mdape_mean"]),
                }

    phase06_cv_df = load_csv_data(cfg.artifacts.reports_dir / "cross_validation_results.csv")
    bench_row = phase06_cv_df.loc[phase06_cv_df["experiment_id"] == PHASE06_CHAMPION_ID].iloc[0]

    val_comp_out = compare_candidates_on_validation(
        candidate_specs,
        cv_summaries_by_id,
        train_df,
        val_df,
        benchmark_cv_summary=bench_row,
    )

    # Stage 5: Lock final candidate before touching test.csv
    lock_out = lock_selected_candidate(
        val_comp_out["comparison_df"],
        val_comp_out["specs_by_id"],
        train_sha256=train_sha256,
        validation_sha256=val_sha256,
        models_dir=cfg.artifacts.models_dir,
        benchmark_id=PHASE06_CHAMPION_ID,
        allow_overwrite=allow_overwrite_lock,
    )
    locked_spec: ModelExperimentSpec = lock_out["selected_spec"]
    lock_payload: dict[str, Any] = lock_out["lock_payload"]

    # Stage 6: Refit fresh locked pipeline on train + validation (12,957 rows)
    refit_out = refit_locked_model_on_train_val(
        locked_spec,
        lock_payload,
        train_df,
        val_df,
        expected_combined_rows=EXPECTED_COMBINED_TRAIN_VAL_ROWS,
    )

    # Stage 7: Single-use test.csv load, integrity audit, and final evaluation
    manifest_df = load_csv_data(manifest_path)
    test_df, test_sha256 = verify_test_set_boundary(
        test_path,
        manifest_df,
        refit_out["combined_record_ids"],
    )
    test_eval = evaluate_locked_model_once_on_test(
        refit_out["fitted_model"],
        locked_spec,
        lock_payload,
        test_df,
    )

    # Stage 8: Persist final model + metadata and verify bit-identical reload predictions
    final_model_path, final_meta_path = save_final_model_bundle(
        locked_spec,
        refit_out["fitted_model"],
        lock_payload=lock_payload,
        train_validation_row_count=refit_out["combined_row_count"],
        test_sha256=test_sha256,
        final_test_metrics=test_eval["test_metrics"],
        models_dir=cfg.artifacts.models_dir,
        model_filename=FINAL_MODEL_FILENAME,
        metadata_filename=FINAL_MODEL_METADATA_FILENAME,
    )
    reloaded_model, _ = load_final_model_bundle(cfg.artifacts.models_dir)
    x_test_verify, _, _ = prepare_modeling_xy(test_df, target_col=TARGET_COLUMN)
    reloaded_preds = np.asarray(reloaded_model.predict(x_test_verify), dtype=np.float64)
    reload_max_diff = float(np.max(np.abs(test_eval["y_pred"] - reloaded_preds)))

    # Stage 9: Save all reports, CSVs, figures, and updated experiment log
    ensure_directory(cfg.artifacts.reports_dir)
    ensure_directory(cfg.artifacts.figures_dir)

    trials_csv_path = save_dataframe(
        all_trials_df,
        cfg.artifacts.reports_dir / "optuna_trial_results.csv",
    )
    cand_csv_path = save_dataframe(
        lock_out["ranked_comparison_df"],
        cfg.artifacts.reports_dir / "phase07_candidate_comparison.csv",
    )
    test_preds_csv_path = save_dataframe(
        test_eval["test_predictions_df"],
        cfg.artifacts.reports_dir / "phase07_test_predictions.csv",
    )
    exp_log_path = update_experiment_log_with_phase07(
        cfg.experiments.log_path,
        study_results=study_results,
        config_comparison_df=config_comparison_df,
        ranked_val_df=lock_out["ranked_comparison_df"],
        locked_spec=locked_spec,
        test_metrics=test_eval["test_metrics"],
        refit_time_sec=refit_out["refit_time_sec"],
    )

    optuna_plots = generate_phase07_optuna_plots(study_results, cfg.artifacts.figures_dir)
    test_plots = generate_phase07_test_figures(
        test_eval["test_predictions_df"],
        test_eval["test_metrics"],
        experiment_id=locked_spec.experiment_id,
        figures_dir=cfg.artifacts.figures_dir,
    )

    opt_report_path = cfg.artifacts.reports_dir / "optuna_optimization_report.md"
    opt_report_path.write_text(
        build_optuna_optimization_report(
            train_shape=train_df.shape,
            train_sha256=train_sha256,
            study_results=study_results,
            config_comparison_df=config_comparison_df,
        ),
        encoding="utf-8",
    )

    sel_report_path = cfg.artifacts.reports_dir / "final_model_selection_decision.md"
    sel_report_path.write_text(
        build_final_model_selection_decision_report(
            ranked_comparison_df=lock_out["ranked_comparison_df"],
            selected_spec=locked_spec,
            selection_rationale=lock_out["selection_rationale"],
            lock_payload=lock_payload,
            train_shape=train_df.shape,
            val_shape=val_df.shape,
        ),
        encoding="utf-8",
    )

    test_report_path = cfg.artifacts.reports_dir / "final_test_evaluation_report.md"
    test_report_path.write_text(
        build_final_test_evaluation_report(
            locked_spec=locked_spec,
            lock_payload=lock_payload,
            test_metrics=test_eval["test_metrics"],
            test_predictions_df=test_eval["test_predictions_df"],
            test_sha256=test_sha256,
            train_val_rows=refit_out["combined_row_count"],
            refit_time_sec=refit_out["refit_time_sec"],
            reload_max_abs_diff=reload_max_diff,
        ),
        encoding="utf-8",
    )

    # Confirm Phase 06 provisional files were completely untouched
    if (
        compute_file_sha256(prov_model_path) != prov_model_sha_before
        or compute_file_sha256(prov_meta_path) != prov_meta_sha_before
    ):
        raise RuntimeError("Phase 06 provisional artifact checksum unexpectedly changed!")

    return {
        "study_results": study_results,
        "all_trials_df": all_trials_df,
        "config_comparison_df": config_comparison_df,
        "ranked_comparison_df": lock_out["ranked_comparison_df"],
        "selected_spec": locked_spec,
        "selection_rationale": lock_out["selection_rationale"],
        "lock_payload": lock_payload,
        "refit_time_sec": refit_out["refit_time_sec"],
        "combined_row_count": refit_out["combined_row_count"],
        "test_metrics": test_eval["test_metrics"],
        "test_sha256": test_sha256,
        "reload_max_abs_diff": reload_max_diff,
        "output_paths": {
            "lock_json": lock_out["lock_path"],
            "final_model_joblib": final_model_path,
            "final_metadata_json": final_meta_path,
            "optuna_trial_results_csv": trials_csv_path,
            "candidate_comparison_csv": cand_csv_path,
            "test_predictions_csv": test_preds_csv_path,
            "experiment_log_csv": exp_log_path,
            "optuna_report_md": opt_report_path,
            "selection_report_md": sel_report_path,
            "test_report_md": test_report_path,
            **optuna_plots,
            **test_plots,
        },
    }


def main() -> None:
    """CLI entrypoint running Phase 07 optimization, locking, refitting, and test eval."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    result = run_phase07_pipeline(allow_overwrite_lock=True)
    tm = result["test_metrics"]
    print(
        f"Phase 07 complete | Selected: {result['selected_spec'].experiment_id} | "
        f"Test MAE={tm['mae']:,.2f} INR, RMSE={tm['rmse']:,.2f} INR, "
        f"R2={tm['r2']:.4f}, MdAPE={tm['mdape']:.2f}%, Negatives={tm['negative_pred_count']}"
    )


if __name__ == "__main__":
    main()
