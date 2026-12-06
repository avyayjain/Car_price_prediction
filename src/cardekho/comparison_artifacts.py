"""Option A refit & metadata builder for Top 4 comparison benchmark artifacts.

Refits ONLY the three benchmark comparison families (SVR RBF, Random Forest, CatBoost)
using concatenated ``data/processed/train.csv`` and ``data/processed/validation.csv``
(12,957 rows) with their exact Phase 06/07 configurations and hyperparameters.

Governance boundaries:
- The test dataset (``data/processed/test.csv``) is not parsed, loaded into a DataFrame,
  analysed, or used for fitting, tuning or inference. Raw file bytes are never modified
  and are read elsewhere solely for SHA-256 integrity verification.
- Never modifies ``models/final_model.joblib``, ``models/final_model_metadata.json``,
  ``models/model_selection_lock.json``, ``models/provisional_phase06_candidate*``,
  or any historical ``reports/`` or ``logs/optuna_studies.db`` file.
- Labels all generated comparison artifacts clearly as newly refitted comparison
  artifacts, not recovered original Phase 06/07 fitted objects.
"""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone

from cardekho.app_data import compute_file_sha256
from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS, TARGET_COLUMN
from cardekho.config import AppConfig, load_config
from cardekho.data_loader import load_csv_data
from cardekho.final_model import (
    EXPECTED_COMBINED_TRAIN_VAL_ROWS,
    combine_train_validation_strictly,
)
from cardekho.logging_config import get_logger, setup_logging
from cardekho.model_artifacts import get_software_versions
from cardekho.model_evaluation import (
    EXPECTED_TRAIN_SHA256,
    EXPECTED_VALIDATION_SHA256,
    prepare_modeling_xy,
)
from cardekho.model_registry import (
    RANDOM_STATE,
    ModelExperimentSpec,
    get_phase06_experiment_registry,
)
from cardekho.modeling import build_model_pipeline, extract_fitted_feature_names
from cardekho.optuna_objectives import build_tuned_experiment_spec
from cardekho.utils import ensure_directory, save_json

logger = get_logger(__name__)

ARTIFACT_ORIGIN_LABEL = "newly_refitted_comparison_artifact_not_recovered_original"
TRAINING_SCOPE_LABEL = "train.csv + validation.csv (12,957 rows)"
TEST_DATA_INTEGRITY_STATEMENT = (
    "The test dataset was not parsed, loaded into a DataFrame, analysed, or used for "
    "fitting, tuning or inference. Raw file bytes were read solely for SHA-256 integrity "
    "verification."
)

# Exact frozen best Phase 07 Trial #23 parameters recorded in logs/optuna_studies.db
# (study: phase07_randomforestregressor_config_a_baseline_log1p).
RF_T023_PARAMS: dict[str, Any] = {
    "n_estimators": 665,
    "max_depth": 30,
    "min_samples_split": 4,
    "min_samples_leaf": 1,
    "max_features": 0.5028409095838077,
    "bootstrap": True,
}

# Exact frozen best Phase 07 Trial #22 parameters recorded in logs/optuna_studies.db
# (study: phase07_catboostregressor_native_catboost_base_log1p).
CAT_T022_PARAMS: dict[str, Any] = {
    "iterations": 611,
    "depth": 6,
    "learning_rate": 0.14185216275966306,
    "l2_leaf_reg": 3.7564066703742762,
    "random_strength": 2.275557240924824,
    "bagging_temperature": 3.149634448565313,
    "loss_function": "RMSE",
}


@dataclass(frozen=True)
class ComparisonBuildSpec:
    """Target filename and frozen Phase 06/07 experiment spec for one comparison model."""

    model_key: str
    artifact_filename: str
    spec: ModelExperimentSpec


def _to_json_safe(value: Any) -> Any:
    """Recursively convert tuples/numpy scalars into JSON-safe primitives."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_to_json_safe(v) for v in value.tolist()]
    return value


def get_benchmark_comparison_build_specs() -> tuple[ComparisonBuildSpec, ...]:
    """Return exact immutable build specs for SVR (RBF), Random Forest, and CatBoost."""
    phase06_by_id = {sp.experiment_id: sp for sp in get_phase06_experiment_registry()}
    svr_spec = phase06_by_id["P06-14-SVR-ROBUST-LOG1P"]

    rf_spec = build_tuned_experiment_spec(
        experiment_id="P07-TUNED-RF-T023",
        model_family="RandomForestRegressor",
        sampled_params=RF_T023_PARAMS,
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        rationale=(
            "Phase 07 Optuna Trial #23 RandomForestRegressor comparison artifact refitted "
            "under Option A (train.csv + validation.csv, 12,957 rows)."
        ),
    )

    cat_spec = build_tuned_experiment_spec(
        experiment_id="P07-TUNED-CAT-T022",
        model_family="CatBoostRegressor",
        sampled_params=CAT_T022_PARAMS,
        preprocessing_mode="native_catboost_base",
        target_transform="log1p",
        rationale=(
            "Phase 07 Optuna Trial #22 CatBoostRegressor comparison artifact refitted "
            "under Option A (train.csv + validation.csv, 12,957 rows)."
        ),
    )

    return (
        ComparisonBuildSpec(
            model_key="svr",
            artifact_filename="svr_rbf.joblib",
            spec=svr_spec,
        ),
        ComparisonBuildSpec(
            model_key="random_forest",
            artifact_filename="random_forest.joblib",
            spec=rf_spec,
        ),
        ComparisonBuildSpec(
            model_key="catboost",
            artifact_filename="catboost.joblib",
            spec=cat_spec,
        ),
    )


def refit_and_save_comparison_artifacts(
    config: AppConfig | None = None,
    *,
    output_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Refit SVR, Random Forest, and CatBoost on train+validation (12,957 rows) only."""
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
    combined_df = combine_train_validation_strictly(
        train_df,
        val_df,
        expected_combined_rows=EXPECTED_COMBINED_TRAIN_VAL_ROWS,
    )
    x_comb, y_comb, _ = prepare_modeling_xy(combined_df, target_col=TARGET_COLUMN)

    comp_dir = ensure_directory(output_dir or (cfg.artifacts.models_dir / "comparison"))
    versions = get_software_versions()
    sample_row = x_comb.iloc[[0]].copy()

    results: dict[str, dict[str, Any]] = {}
    for build in get_benchmark_comparison_build_specs():
        spec = build.spec
        logger.info(
            "Refitting comparison artifact '%s' (%s | %s | %s) on %d non-test rows.",
            build.model_key,
            spec.experiment_id,
            spec.preprocessing_mode,
            spec.target_transform,
            len(combined_df),
        )
        pipeline = clone(build_model_pipeline(spec))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            pipeline.fit(x_comb, y_comb)
            fit_time_sec = time.perf_counter() - t0

        orig_sample_pred = float(np.asarray(pipeline.predict(sample_row), dtype=np.float64)[0])
        if not np.isfinite(orig_sample_pred) or orig_sample_pred <= 0.0:
            raise RuntimeError(
                f"Refitted comparison model '{build.model_key}' produced invalid prediction: "
                f"{orig_sample_pred!r}"
            )

        artifact_path = comp_dir / build.artifact_filename
        metadata_path = artifact_path.with_name(f"{artifact_path.stem}_metadata.json")

        compress_level = 3 if build.model_key == "random_forest" else 0
        joblib.dump(pipeline, artifact_path, compress=compress_level)
        artifact_sha256 = compute_file_sha256(artifact_path)

        reloaded = joblib.load(artifact_path)
        reloaded_sample_pred = float(np.asarray(reloaded.predict(sample_row), dtype=np.float64)[0])
        if abs(orig_sample_pred - reloaded_sample_pred) > 1e-6:
            raise RuntimeError(
                f"Reload parity check failed for {artifact_path}: "
                f"{orig_sample_pred} vs {reloaded_sample_pred}"
            )

        fitted_feature_names = extract_fitted_feature_names(pipeline)
        metadata_payload: dict[str, Any] = {
            "artifact_origin": ARTIFACT_ORIGIN_LABEL,
            "is_original_phase06_07_object": False,
            "recovery_option": "Option A: refit on train + validation (12,957 rows)",
            "recovery_note": (
                "Newly refitted comparison artifact created on concatenated train.csv + "
                "validation.csv (12,957 rows) using exact Phase 06/07 specifications and "
                "hyperparameters. Not a recovered original Phase 06/07 in-memory object."
            ),
            "historical_benchmark_note": (
                "Original Phase 06/07 validation.csv benchmark metrics recorded in reports/ "
                "came from train.csv-only (10,670 rows) fits and remain historical references; "
                "this artifact includes validation.csv in its 12,957-row refit."
            ),
            "experiment_id": spec.experiment_id,
            "model_key": build.model_key,
            "model_family": spec.model_family,
            "model_variant": spec.model_variant,
            "hyperparameters": _to_json_safe(spec.params_dict()),
            "preprocessing_mode": spec.preprocessing_mode,
            "target_transform": spec.target_transform,
            "training_scope": TRAINING_SCOPE_LABEL,
            "train_validation_row_count": int(len(combined_df)),
            "train_sha256": train_sha256,
            "validation_sha256": val_sha256,
            "test_set_accessed": False,
            "test_data_usage_statement": TEST_DATA_INTEGRITY_STATEMENT,
            "feature_schema": {
                "approved_predictor_names": list(DOMAIN_FEATURE_COLUMNS),
                "n_approved_predictors": len(DOMAIN_FEATURE_COLUMNS),
                "fitted_feature_names": fitted_feature_names,
                "n_fitted_features": len(fitted_feature_names),
            },
            "approved_predictor_names": list(DOMAIN_FEATURE_COLUMNS),
            "fitted_feature_names": fitted_feature_names,
            "random_seed": RANDOM_STATE,
            "package_versions": versions,
            "artifact_filename": artifact_path.name,
            "metadata_filename": metadata_path.name,
            "artifact_sha256": artifact_sha256,
            "serialization_compression": (
                "zlib (compress=3)" if compress_level == 3 else f"none (compress={compress_level})"
            ),
            "fit_time_sec": round(float(fit_time_sec), 4),
            "artifact_created_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(metadata_payload, metadata_path, indent=2)

        results[build.model_key] = {
            "experiment_id": spec.experiment_id,
            "artifact_path": artifact_path,
            "metadata_path": metadata_path,
            "artifact_sha256": artifact_sha256,
            "fit_time_sec": float(fit_time_sec),
            "n_fitted_features": len(fitted_feature_names),
        }

    return results


def main() -> None:
    """CLI entrypoint generating Option A Top 4 comparison benchmark artifacts."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    summary = refit_and_save_comparison_artifacts()
    for key, info in summary.items():
        print(
            f"Saved {key} ({info['experiment_id']}) -> {info['artifact_path']} "
            f"| SHA-256={info['artifact_sha256']} | fit={info['fit_time_sec']:.2f}s"
        )


if __name__ == "__main__":
    main()
