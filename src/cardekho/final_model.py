"""Phase 07 validation candidate comparison, selection locking, and train+val refitting."""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import RECORD_ID_COLUMN, TARGET_COLUMN
from cardekho.logging_config import get_logger
from cardekho.model_artifacts import (
    build_selection_lock,
    save_selection_lock,
    verify_selection_lock,
)
from cardekho.model_evaluation import (
    evaluate_candidate_on_validation,
    prepare_modeling_xy,
    verify_train_validation_disjoint,
)
from cardekho.model_registry import ModelExperimentSpec, get_phase06_experiment_registry
from cardekho.modeling import build_model_pipeline

logger = get_logger(__name__)

PHASE06_CHAMPION_ID = "P06-25-XGB-BASE-LOG1P"
EXPECTED_COMBINED_TRAIN_VAL_ROWS = 12_957


def get_phase06_benchmark_spec(
    benchmark_id: str = PHASE06_CHAMPION_ID,
) -> ModelExperimentSpec:
    """Retrieve the immutable Phase 06 provisional champion ``ModelExperimentSpec``."""
    for spec in get_phase06_experiment_registry():
        if spec.experiment_id == benchmark_id:
            return spec
    raise ValueError(f"Phase 06 benchmark spec '{benchmark_id}' not found in registry.")


def compare_candidates_on_validation(
    tuned_specs: Sequence[ModelExperimentSpec],
    cv_summaries_by_id: Mapping[str, Mapping[str, Any]],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    benchmark_spec: ModelExperimentSpec | None = None,
    benchmark_cv_summary: Mapping[str, Any] | None = None,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Fit all Phase 07 tuned models + Phase 06 champion on ``train_df`` and score ``val_df``.

    Reuses Phase 06 ``evaluate_candidate_on_validation`` without accessing ``test.csv`` or
    modifying any Phase 06 provisional artifact.
    """
    verify_train_validation_disjoint(train_df, val_df)
    bench_spec = benchmark_spec or get_phase06_benchmark_spec()

    all_specs: list[ModelExperimentSpec] = [*tuned_specs]
    if all(s.experiment_id != bench_spec.experiment_id for s in all_specs):
        all_specs.append(bench_spec)

    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline | TransformedTargetRegressor] = {}
    val_predictions: dict[str, pd.DataFrame] = {}
    specs_by_id: dict[str, ModelExperimentSpec] = {}

    for spec in all_specs:
        specs_by_id[spec.experiment_id] = spec
        if spec.experiment_id == bench_spec.experiment_id and benchmark_cv_summary is not None:
            cv_row = benchmark_cv_summary
        elif spec.experiment_id in cv_summaries_by_id:
            cv_row = cv_summaries_by_id[spec.experiment_id]
        else:
            raise ValueError(f"Missing CV summary metrics for candidate '{spec.experiment_id}'.")

        logger.info("Evaluating Phase 07 candidate on validation.csv: %s", spec.experiment_id)
        res = evaluate_candidate_on_validation(
            spec,
            train_df,
            val_df,
            cv_row,
            target_col=target_col,
        )
        row = dict(res["comparison_row"])
        row["is_phase06_benchmark"] = spec.experiment_id == bench_spec.experiment_id
        rows.append(row)
        fitted_models[spec.experiment_id] = res["fitted_model"]
        val_predictions[spec.experiment_id] = res["predictions_df"]

    comp_df = pd.DataFrame(rows)
    return {
        "comparison_df": comp_df,
        "fitted_models": fitted_models,
        "val_predictions": val_predictions,
        "specs_by_id": specs_by_id,
    }


def select_final_candidate(
    comparison_df: pd.DataFrame,
    *,
    benchmark_id: str = PHASE06_CHAMPION_ID,
    min_meaningful_mae_gain_inr: float = 250.0,
) -> tuple[pd.DataFrame, str, str]:
    """Select the final model candidate from validation comparison with parsimony guard.

    Primary metric: ``val_mae`` (INR). Guards against replacing the simpler Phase 06
    benchmark if a challenger wins MAE by less than ``min_meaningful_mae_gain_inr``
    without outperforming on at least two secondary criteria (RMSE, R², MdAPE, CV gap).
    """
    if comparison_df.empty:
        raise ValueError("Cannot select final candidate from an empty comparison table.")

    df = comparison_df.copy()
    df["abs_mae_gap"] = df["mae_gap_val_minus_cv"].abs()
    df["has_negative_preds"] = df["val_negative_pred_count"] > 0

    ranked = df.sort_values(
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
    ).reset_index(drop=True)

    top_row = ranked.iloc[0]
    chosen_id = str(top_row["experiment_id"])
    bench_rows = ranked.loc[ranked["experiment_id"] == benchmark_id]

    if bench_rows.empty or chosen_id == benchmark_id:
        rationale = (
            f"Selected `{chosen_id}` with lowest validation MAE ({top_row['val_mae']:,.2f} INR), "
            f"RMSE ({top_row['val_rmse']:,.2f} INR), R² ({top_row['val_r2']:.4f}), "
            f"MdAPE ({top_row['val_mdape']:.2f}%), and {int(top_row['val_negative_pred_count'])} "
            "negative predictions."
        )
    else:
        b_row = bench_rows.iloc[0]
        mae_gain = float(b_row["val_mae"]) - float(top_row["val_mae"])
        secondary_wins = int(
            (float(top_row["val_rmse"]) < float(b_row["val_rmse"]))
            + (float(top_row["val_r2"]) > float(b_row["val_r2"]))
            + (float(top_row["val_mdape"]) < float(b_row["val_mdape"]))
            + (float(top_row["abs_mae_gap"]) < float(b_row["abs_mae_gap"]))
        )
        if mae_gain < min_meaningful_mae_gain_inr and secondary_wins < 2:
            chosen_id = benchmark_id
            rationale = (
                f"Retained Phase 06 benchmark `{benchmark_id}` "
                f"(`val_mae={b_row['val_mae']:,.2f}` INR) over `{top_row['experiment_id']}` "
                f"(`val_mae={top_row['val_mae']:,.2f}` INR) because the {mae_gain:,.2f} INR "
                f"MAE difference falls below the {min_meaningful_mae_gain_inr:,.0f} INR "
                f"meaningfulness threshold with {secondary_wins}/4 secondary wins."
            )
        else:
            rationale = (
                f"Replaced Phase 06 benchmark `{benchmark_id}` "
                f"(`val_mae={b_row['val_mae']:,.2f}` INR) with Optuna-tuned `{chosen_id}` "
                f"(`val_mae={top_row['val_mae']:,.2f}` INR, gain={mae_gain:+,.2f} INR; "
                f"RMSE={top_row['val_rmse']:,.2f} vs {b_row['val_rmse']:,.2f} INR; "
                f"R²={top_row['val_r2']:.4f} vs {b_row['val_r2']:.4f}; "
                f"MdAPE={top_row['val_mdape']:.2f}% vs {b_row['val_mdape']:.2f}%; "
                f"secondary wins={secondary_wins}/4; zero negative predictions)."
            )

    ranked["is_final_selected"] = ranked["experiment_id"] == chosen_id
    ranked["selection_status"] = np.where(
        ranked["is_final_selected"],
        "selected_final_model",
        np.where(
            ranked["experiment_id"] == benchmark_id, "phase06_benchmark", "candidate_runner_up"
        ),
    )
    ranked = ranked.sort_values(
        by=["is_final_selected", "has_negative_preds", "val_mae", "val_rmse"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    return ranked.drop(columns=["abs_mae_gap", "has_negative_preds"]), chosen_id, rationale


def lock_selected_candidate(
    comparison_df: pd.DataFrame,
    specs_by_id: Mapping[str, ModelExperimentSpec],
    *,
    train_sha256: str,
    validation_sha256: str,
    models_dir: Path,
    benchmark_id: str = PHASE06_CHAMPION_ID,
    min_meaningful_mae_gain_inr: float = 250.0,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Select final model on validation data and persist immutable ``model_selection_lock.json``."""
    ranked_df, chosen_id, rationale = select_final_candidate(
        comparison_df,
        benchmark_id=benchmark_id,
        min_meaningful_mae_gain_inr=min_meaningful_mae_gain_inr,
    )
    chosen_row = ranked_df.loc[ranked_df["experiment_id"] == chosen_id].iloc[0]
    chosen_spec = specs_by_id[chosen_id]

    cv_metrics = {
        "cv_mae_mean": float(chosen_row["cv_mae_mean"]),
        "cv_mae_std": float(chosen_row["cv_mae_std"]),
        "cv_rmse_mean": float(chosen_row["cv_rmse_mean"]),
        "cv_rmse_std": float(chosen_row["cv_rmse_std"]),
        "cv_r2_mean": float(chosen_row["cv_r2_mean"]),
        "cv_mdape_mean": float(chosen_row["cv_mdape_mean"]),
    }
    validation_metrics = {
        "val_mae": float(chosen_row["val_mae"]),
        "val_rmse": float(chosen_row["val_rmse"]),
        "val_r2": float(chosen_row["val_r2"]),
        "val_mdape": float(chosen_row["val_mdape"]),
        "val_negative_pred_count": int(chosen_row["val_negative_pred_count"]),
        "val_min_pred_inr": float(chosen_row["val_min_pred_inr"]),
        "mae_gap_val_minus_cv": float(chosen_row["mae_gap_val_minus_cv"]),
        "mae_rel_gap_pct": float(chosen_row["mae_rel_gap_pct"]),
    }

    lock_payload = build_selection_lock(
        chosen_spec,
        validation_metrics=validation_metrics,
        cv_metrics=cv_metrics,
        train_sha256=train_sha256,
        validation_sha256=validation_sha256,
        selection_rationale=rationale,
        benchmark_reference_id=benchmark_id,
    )
    lock_path = save_selection_lock(
        lock_payload,
        models_dir,
        allow_overwrite=allow_overwrite,
    )
    return {
        "ranked_comparison_df": ranked_df,
        "selected_id": chosen_id,
        "selected_spec": chosen_spec,
        "selection_rationale": rationale,
        "lock_payload": lock_payload,
        "lock_path": lock_path,
    }


def combine_train_validation_strictly(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    expected_combined_rows: int | None = EXPECTED_COMBINED_TRAIN_VAL_ROWS,
) -> pd.DataFrame:
    """Concatenate ``train_df`` and ``val_df`` after verifying disjointness and unique IDs."""
    verify_train_validation_disjoint(train_df, val_df)
    combined = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    if expected_combined_rows is not None and len(combined) != expected_combined_rows:
        raise ValueError(
            f"Combined train + validation row count mismatch: expected {expected_combined_rows}, "
            f"got {len(combined)}."
        )
    if RECORD_ID_COLUMN in combined.columns:
        ids = combined[RECORD_ID_COLUMN].astype(str)
        if ids.isna().any() or ids.nunique() != len(combined):
            raise ValueError(
                "Combined train + validation dataset has missing/duplicate record_ids."
            )

    return combined


def refit_locked_model_on_train_val(
    locked_spec: ModelExperimentSpec,
    lock_payload: Mapping[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    expected_combined_rows: int | None = EXPECTED_COMBINED_TRAIN_VAL_ROWS,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Fit a fresh clone of the locked pipeline on ``train + validation`` before any test access."""
    verify_selection_lock(lock_payload)
    if str(lock_payload["selected_experiment_id"]) != locked_spec.experiment_id:
        raise ValueError(
            f"Spec '{locked_spec.experiment_id}' does not match selection lock "
            f"'{lock_payload['selected_experiment_id']}'."
        )

    combined_df = combine_train_validation_strictly(
        train_df,
        val_df,
        expected_combined_rows=expected_combined_rows,
    )
    x_comb, y_comb, comb_ids = prepare_modeling_xy(combined_df, target_col=target_col)

    fresh_model = clone(build_model_pipeline(locked_spec))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        fresh_model.fit(x_comb, y_comb)
        refit_time_sec = float(time.perf_counter() - t0)

    logger.info(
        "Refitted locked model '%s' on %d combined train+validation rows in %.2fs.",
        locked_spec.experiment_id,
        len(combined_df),
        refit_time_sec,
    )
    return {
        "fitted_model": fresh_model,
        "combined_row_count": int(len(combined_df)),
        "combined_record_ids": set(comb_ids.astype(str)) if comb_ids is not None else set(),
        "refit_time_sec": refit_time_sec,
        "warning_count": int(len(caught)),
    }
