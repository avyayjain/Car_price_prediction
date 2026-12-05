"""Leakage-safe regression metrics, prediction validation, and CV/validation evaluators."""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    extract_model_predictors,
    get_model_predictor_columns,
)
from cardekho.logging_config import get_logger
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec
from cardekho.modeling import build_model_pipeline
from cardekho.splitting import create_training_cv_splitter
from cardekho.validation import validate_dataframe_non_empty, validate_target_series

logger = get_logger(__name__)

EXPECTED_TRAIN_SHA256 = "ee2d325679c0b4bb7ac2066f906010dcaef0022643bd5bc40af6d19ab8dd4f4b"
EXPECTED_VALIDATION_SHA256 = "38fd7262ef46d0e7bdf4100245cf41d71fc9b840aa1093986127b44649a189f3"
CV_METRIC_NAMES: tuple[str, ...] = ("mae", "rmse", "r2", "mdape")


def validate_prediction_array(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    *,
    context: str = "prediction",
    allow_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Validate aligned target and predicted INR arrays without silently clamping negatives.

    Args:
        y_true: Ground-truth INR target values.
        y_pred: Predicted INR values.
        context: Label used in error messages.
        allow_negative: If ``False``, raises ``ValueError`` when any prediction is ``< 0``.
            When ``True`` (default), negative predictions are preserved for transparent metric
            computation and explicitly counted via ``negative_pred_count`` and ``min_pred_inr``.

    Returns:
        Tuple of ``(true_arr, pred_arr, negative_pred_count, min_pred_inr)``.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if true_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError(
            f"{context}: expected 1-D target and prediction arrays, got "
            f"shapes {true_arr.shape} and {pred_arr.shape}."
        )
    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError(f"{context}: cannot evaluate empty target or prediction arrays.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"{context}: target/prediction shape mismatch {true_arr.shape} != {pred_arr.shape}."
        )
    if not np.isfinite(true_arr).all():
        bad = int(np.sum(~np.isfinite(true_arr)))
        raise ValueError(f"{context}: ground-truth target contains {bad} non-finite value(s).")
    if np.any(true_arr <= 0.0):
        non_pos = int(np.sum(true_arr <= 0.0))
        raise ValueError(
            f"{context}: ground-truth selling_price must be strictly positive INR; "
            f"found {non_pos} non-positive value(s)."
        )
    if not np.isfinite(pred_arr).all():
        bad = int(np.sum(~np.isfinite(pred_arr)))
        raise ValueError(f"{context}: predictions contain {bad} NaN or infinite value(s).")

    negative_pred_count = int(np.sum(pred_arr < 0.0))
    min_pred_inr = float(np.min(pred_arr))
    if not allow_negative and negative_pred_count > 0:
        raise ValueError(
            f"{context}: found {negative_pred_count} negative prediction(s) "
            f"(min_pred_inr={min_pred_inr:,.2f})."
        )
    return true_arr, pred_arr, negative_pred_count, min_pred_inr


def compute_mae(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Mean Absolute Error (INR)."""
    true_arr, pred_arr, _, _ = validate_prediction_array(y_true, y_pred, context="compute_mae")
    return float(mean_absolute_error(true_arr, pred_arr))


def compute_rmse(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Root Mean Squared Error (INR)."""
    true_arr, pred_arr, _, _ = validate_prediction_array(y_true, y_pred, context="compute_rmse")
    return float(root_mean_squared_error(true_arr, pred_arr))


def compute_r2(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute coefficient of determination (R^2) on original INR scale."""
    true_arr, pred_arr, _, _ = validate_prediction_array(y_true, y_pred, context="compute_r2")
    if true_arr.size < 2:
        raise ValueError("compute_r2 requires at least 2 observations.")
    return float(r2_score(true_arr, pred_arr))


def compute_mdape(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Median Absolute Percentage Error (MdAPE in percentage points, 0–100+)."""
    true_arr, pred_arr, _, _ = validate_prediction_array(y_true, y_pred, context="compute_mdape")
    ape_pct = np.abs(true_arr - pred_arr) / true_arr * 100.0
    return float(np.median(ape_pct))


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    *,
    context: str = "regression_metrics",
    allow_negative: bool = True,
) -> dict[str, Any]:
    """Compute all required INR regression metrics and negative-prediction diagnostics."""
    true_arr, pred_arr, negative_pred_count, min_pred_inr = validate_prediction_array(
        y_true,
        y_pred,
        context=context,
        allow_negative=allow_negative,
    )
    return {
        "n_samples": int(true_arr.size),
        "mae": float(mean_absolute_error(true_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(true_arr, pred_arr)),
        "r2": float(r2_score(true_arr, pred_arr)) if true_arr.size >= 2 else float("nan"),
        "mdape": float(np.median(np.abs(true_arr - pred_arr) / true_arr * 100.0)),
        "negative_pred_count": negative_pred_count,
        "min_pred_inr": min_pred_inr,
    }


def prepare_modeling_xy(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Extract strictly validated 11-feature predictors, positive target, and optional record_ids.

    Rejects any missing required predictors, diagnostic ``dq_flag_*`` columns, raw index/name
    columns, or non-positive/non-finite target values.
    """
    validate_dataframe_non_empty(df, name="modeling_dataframe")
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}' in modeling DataFrame.")

    # Verify the DataFrame carries no stray unexpected feature columns and respects Phase 03 guards
    safe_predictors = get_model_predictor_columns(df, target_col=target_col)
    if safe_predictors != list(DOMAIN_FEATURE_COLUMNS):
        raise ValueError(
            f"Expected exact 11 predictors {list(DOMAIN_FEATURE_COLUMNS)}, got {safe_predictors}."
        )
    assert_no_diagnostic_or_target_leakage(safe_predictors, target_col=target_col)

    x_df = extract_model_predictors(
        df,
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=target_col,
    )
    y_series = df[target_col].copy(deep=True)
    validate_target_series(y_series, name=target_col)
    if (y_series <= 0).any():
        raise ValueError(f"Target column '{target_col}' must be strictly positive INR.")

    record_ids: pd.Series | None = None
    if RECORD_ID_COLUMN in df.columns:
        record_ids = df[RECORD_ID_COLUMN].astype(str).copy(deep=True)
        if record_ids.isna().any() or record_ids.nunique() != len(df):
            raise ValueError(f"Column '{RECORD_ID_COLUMN}' must have unique non-null values.")

    return (
        x_df.reset_index(drop=True),
        y_series.reset_index(drop=True),
        (record_ids.reset_index(drop=True) if record_ids is not None else None),
    )


def verify_train_validation_disjoint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> None:
    """Assert zero ``record_id`` overlap between training and validation DataFrames."""
    validate_dataframe_non_empty(train_df, name="train_df")
    validate_dataframe_non_empty(val_df, name="val_df")
    if RECORD_ID_COLUMN not in train_df.columns or RECORD_ID_COLUMN not in val_df.columns:
        raise ValueError(
            f"Both train_df and val_df must contain '{RECORD_ID_COLUMN}' for boundary checks."
        )

    train_ids = train_df[RECORD_ID_COLUMN].astype(str)
    val_ids = val_df[RECORD_ID_COLUMN].astype(str)
    if train_ids.isna().any() or train_ids.nunique() != len(train_df):
        raise ValueError("train_df contains missing or duplicate record_id values.")
    if val_ids.isna().any() or val_ids.nunique() != len(val_df):
        raise ValueError("val_df contains missing or duplicate record_id values.")

    overlap = set(train_ids).intersection(set(val_ids))
    if overlap:
        raise ValueError(
            f"Train/validation split leakage detected: {len(overlap)} overlapping record_id(s): "
            f"{sorted(overlap)[:5]}."
        )


def _format_warning_summary(captured_warnings: Sequence[warnings.WarningMessage]) -> str:
    """Create a concise deduplicated summary of runtime warnings."""
    if not captured_warnings:
        return "none"
    seen: list[str] = []
    for item in captured_warnings:
        entry = f"{item.category.__name__}: {item.message}"
        if entry not in seen:
            seen.append(entry)
    joined = " | ".join(seen[:3])
    if len(seen) > 3:
        joined += f" (+{len(seen) - 3} more)"
    return joined


def evaluate_experiment_cv(
    spec: ModelExperimentSpec,
    train_df: pd.DataFrame,
    *,
    cv_splitter: KFold | None = None,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Run deterministic 5-fold CV for one ``ModelExperimentSpec`` strictly inside ``train_df``.

    Fits a freshly cloned pipeline per fold (no global preprocessing leakage), evaluates
    INR-scale metrics per fold, verifies full OOF coverage, and records warnings or exceptions.
    """
    splitter = cv_splitter or create_training_cv_splitter(
        train_df,
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    x_train, y_train, record_ids = prepare_modeling_xy(train_df, target_col=target_col)
    n_train = len(x_train)

    base_pipeline = build_model_pipeline(spec)
    fold_records: list[dict[str, Any]] = []
    oof_chunks: list[pd.DataFrame] = []
    warning_messages: list[str] = []
    total_warning_count = 0
    failure_reasons: list[str] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x_train, y_train), start=1):
        x_tr = x_train.iloc[tr_idx]
        y_tr = y_train.iloc[tr_idx]
        x_va = x_train.iloc[va_idx]
        y_va = y_train.iloc[va_idx]

        fold_row: dict[str, Any] = {
            "experiment_id": spec.experiment_id,
            "model_family": spec.model_family,
            "model_variant": spec.model_variant,
            "preprocessing_mode": spec.preprocessing_mode,
            "target_transform": spec.target_transform,
            "is_baseline": spec.is_baseline,
            "fold": fold_idx,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
        }

        try:
            fold_model = clone(base_pipeline)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit_start = time.perf_counter()
                fold_model.fit(x_tr, y_tr)
                fit_time_sec = float(time.perf_counter() - fit_start)

                pred_start = time.perf_counter()
                y_pred = np.asarray(fold_model.predict(x_va), dtype=np.float64)
                predict_time_sec = float(time.perf_counter() - pred_start)

            total_warning_count += len(caught)
            warn_summary = _format_warning_summary(caught)
            if warn_summary != "none":
                warning_messages.append(f"fold {fold_idx}: {warn_summary}")

            metrics = compute_regression_metrics(
                y_va,
                y_pred,
                context=f"{spec.experiment_id} fold {fold_idx}",
                allow_negative=True,
            )
            fold_row.update(
                {
                    "status": "SUCCESS",
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "r2": metrics["r2"],
                    "mdape": metrics["mdape"],
                    "negative_pred_count": metrics["negative_pred_count"],
                    "min_pred_inr": metrics["min_pred_inr"],
                    "fit_time_sec": fit_time_sec,
                    "predict_time_sec": predict_time_sec,
                    "warning_count": int(len(caught)),
                    "warning_summary": warn_summary,
                    "error_message": "",
                }
            )

            true_vals = y_va.to_numpy(dtype=np.float64)
            oof_chunk = pd.DataFrame(
                {
                    "row_position": va_idx.astype("int64"),
                    "fold": np.full(len(va_idx), fold_idx, dtype="int64"),
                    "actual_inr": true_vals,
                    "predicted_inr": y_pred,
                    "residual_inr": true_vals - y_pred,
                    "abs_error_inr": np.abs(true_vals - y_pred),
                    "ape_pct": np.abs(true_vals - y_pred) / true_vals * 100.0,
                }
            )
            if record_ids is not None:
                oof_chunk[RECORD_ID_COLUMN] = record_ids.iloc[va_idx].to_numpy()
            oof_chunks.append(oof_chunk)

        except Exception as exc:
            msg = f"fold {fold_idx}: {type(exc).__name__}: {exc}"
            failure_reasons.append(msg)
            logger.exception("Experiment %s failed on fold %d.", spec.experiment_id, fold_idx)
            fold_row.update(
                {
                    "status": "FAILED",
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "r2": float("nan"),
                    "mdape": float("nan"),
                    "negative_pred_count": -1,
                    "min_pred_inr": float("nan"),
                    "fit_time_sec": float("nan"),
                    "predict_time_sec": float("nan"),
                    "warning_count": 0,
                    "warning_summary": "none",
                    "error_message": msg,
                }
            )
        fold_records.append(fold_row)

    folds_df = pd.DataFrame(fold_records)
    if failure_reasons:
        return {
            "summary": {
                "experiment_id": spec.experiment_id,
                "model_family": spec.model_family,
                "model_variant": spec.model_variant,
                "preprocessing_mode": spec.preprocessing_mode,
                "target_transform": spec.target_transform,
                "is_baseline": spec.is_baseline,
                "rationale": spec.rationale,
                "status": "FAILED",
                "n_folds": int(len(folds_df)),
                "cv_mae_mean": float("nan"),
                "cv_mae_std": float("nan"),
                "cv_rmse_mean": float("nan"),
                "cv_rmse_std": float("nan"),
                "cv_r2_mean": float("nan"),
                "cv_r2_std": float("nan"),
                "cv_mdape_mean": float("nan"),
                "cv_mdape_std": float("nan"),
                "oof_mae": float("nan"),
                "oof_rmse": float("nan"),
                "oof_r2": float("nan"),
                "oof_mdape": float("nan"),
                "negative_pred_total": -1,
                "min_pred_inr": float("nan"),
                "fit_time_total_sec": float("nan"),
                "predict_time_total_sec": float("nan"),
                "fit_time_mean_sec": float("nan"),
                "predict_time_mean_sec": float("nan"),
                "warning_count": total_warning_count,
                "warning_summary": " | ".join(warning_messages) if warning_messages else "none",
                "error_message": " | ".join(failure_reasons),
            },
            "folds_df": folds_df,
            "oof_df": pd.DataFrame(),
        }

    oof_df = pd.concat(oof_chunks, axis=0, ignore_index=True).sort_values("row_position")
    oof_df = oof_df.reset_index(drop=True)
    if len(oof_df) != n_train or oof_df["row_position"].nunique() != n_train:
        raise RuntimeError(
            f"{spec.experiment_id}: OOF prediction coverage mismatch "
            f"({len(oof_df)} rows, {oof_df['row_position'].nunique()} unique vs {n_train})."
        )
    if RECORD_ID_COLUMN in oof_df.columns and oof_df[RECORD_ID_COLUMN].nunique() != n_train:
        raise RuntimeError(f"{spec.experiment_id}: duplicate record_id in OOF predictions.")

    oof_metrics = compute_regression_metrics(
        oof_df["actual_inr"].to_numpy(),
        oof_df["predicted_inr"].to_numpy(),
        context=f"{spec.experiment_id} OOF",
        allow_negative=True,
    )

    summary = {
        "experiment_id": spec.experiment_id,
        "model_family": spec.model_family,
        "model_variant": spec.model_variant,
        "preprocessing_mode": spec.preprocessing_mode,
        "target_transform": spec.target_transform,
        "is_baseline": spec.is_baseline,
        "rationale": spec.rationale,
        "status": "SUCCESS",
        "n_folds": int(len(folds_df)),
        "cv_mae_mean": float(folds_df["mae"].mean()),
        "cv_mae_std": float(folds_df["mae"].std(ddof=1)),
        "cv_rmse_mean": float(folds_df["rmse"].mean()),
        "cv_rmse_std": float(folds_df["rmse"].std(ddof=1)),
        "cv_r2_mean": float(folds_df["r2"].mean()),
        "cv_r2_std": float(folds_df["r2"].std(ddof=1)),
        "cv_mdape_mean": float(folds_df["mdape"].mean()),
        "cv_mdape_std": float(folds_df["mdape"].std(ddof=1)),
        "oof_mae": oof_metrics["mae"],
        "oof_rmse": oof_metrics["rmse"],
        "oof_r2": oof_metrics["r2"],
        "oof_mdape": oof_metrics["mdape"],
        "negative_pred_total": int(folds_df["negative_pred_count"].sum()),
        "min_pred_inr": float(folds_df["min_pred_inr"].min()),
        "fit_time_total_sec": float(folds_df["fit_time_sec"].sum()),
        "predict_time_total_sec": float(folds_df["predict_time_sec"].sum()),
        "fit_time_mean_sec": float(folds_df["fit_time_sec"].mean()),
        "predict_time_mean_sec": float(folds_df["predict_time_sec"].mean()),
        "warning_count": total_warning_count,
        "warning_summary": " | ".join(warning_messages) if warning_messages else "none",
        "error_message": "",
    }
    return {
        "summary": summary,
        "folds_df": folds_df,
        "oof_df": oof_df,
    }


def evaluate_candidate_on_validation(
    spec: ModelExperimentSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_summary_row: Mapping[str, Any] | pd.Series,
    *,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Fit ``spec`` strictly on full ``train_df`` and evaluate once on ``val_df``.

    Never fits preprocessing or target transformations on ``val_df``, and never accesses
    ``test.csv``.
    """
    if RECORD_ID_COLUMN in train_df.columns and RECORD_ID_COLUMN in val_df.columns:
        verify_train_validation_disjoint(train_df, val_df)

    x_train, y_train, _ = prepare_modeling_xy(train_df, target_col=target_col)
    x_val, y_val, val_record_ids = prepare_modeling_xy(val_df, target_col=target_col)

    model = clone(build_model_pipeline(spec))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_start = time.perf_counter()
        model.fit(x_train, y_train)
        train_fit_time_sec = float(time.perf_counter() - fit_start)

        pred_start = time.perf_counter()
        y_pred = np.asarray(model.predict(x_val), dtype=np.float64)
        val_predict_time_sec = float(time.perf_counter() - pred_start)

    val_metrics = compute_regression_metrics(
        y_val,
        y_pred,
        context=f"{spec.experiment_id} validation",
        allow_negative=True,
    )

    cv_mae = float(cv_summary_row["cv_mae_mean"])
    cv_rmse = float(cv_summary_row["cv_rmse_mean"])
    cv_r2 = float(cv_summary_row["cv_r2_mean"])
    cv_mdape = float(cv_summary_row["cv_mdape_mean"])

    val_true = y_val.to_numpy(dtype=np.float64)
    val_pred_df = pd.DataFrame(
        {
            "brand": x_val["brand"].to_numpy(),
            "model": x_val["model"].to_numpy(),
            "vehicle_age": x_val["vehicle_age"].to_numpy(),
            "km_driven": x_val["km_driven"].to_numpy(),
            "fuel_type": x_val["fuel_type"].to_numpy(),
            "transmission_type": x_val["transmission_type"].to_numpy(),
            "actual_inr": val_true,
            "predicted_inr": y_pred,
            "residual_inr": val_true - y_pred,
            "abs_error_inr": np.abs(val_true - y_pred),
            "ape_pct": np.abs(val_true - y_pred) / val_true * 100.0,
        }
    )
    if val_record_ids is not None:
        val_pred_df.insert(0, RECORD_ID_COLUMN, val_record_ids.to_numpy())

    comparison_row: dict[str, Any] = {
        "experiment_id": spec.experiment_id,
        "model_family": spec.model_family,
        "model_variant": spec.model_variant,
        "preprocessing_mode": spec.preprocessing_mode,
        "target_transform": spec.target_transform,
        "is_baseline": spec.is_baseline,
        "cv_mae_mean": cv_mae,
        "cv_mae_std": float(cv_summary_row.get("cv_mae_std", 0.0)),
        "cv_rmse_mean": cv_rmse,
        "cv_rmse_std": float(cv_summary_row.get("cv_rmse_std", 0.0)),
        "cv_r2_mean": cv_r2,
        "cv_r2_std": float(cv_summary_row.get("cv_r2_std", 0.0)),
        "cv_mdape_mean": cv_mdape,
        "cv_mdape_std": float(cv_summary_row.get("cv_mdape_std", 0.0)),
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_r2": val_metrics["r2"],
        "val_mdape": val_metrics["mdape"],
        "mae_gap_val_minus_cv": val_metrics["mae"] - cv_mae,
        "mae_rel_gap_pct": ((val_metrics["mae"] - cv_mae) / cv_mae * 100.0) if cv_mae else 0.0,
        "rmse_gap_val_minus_cv": val_metrics["rmse"] - cv_rmse,
        "r2_gap_val_minus_cv": val_metrics["r2"] - cv_r2,
        "mdape_gap_val_minus_cv": val_metrics["mdape"] - cv_mdape,
        "val_negative_pred_count": val_metrics["negative_pred_count"],
        "val_min_pred_inr": val_metrics["min_pred_inr"],
        "train_fit_time_sec": train_fit_time_sec,
        "val_predict_time_sec": val_predict_time_sec,
        "warning_count": int(len(caught)),
        "warning_summary": _format_warning_summary(caught),
    }

    return {
        "comparison_row": comparison_row,
        "fitted_model": model,
        "predictions_df": val_pred_df,
    }
