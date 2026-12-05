"""Phase 07 model-selection lock, final artifact persistence, and metadata verification."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import catboost
import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost
from sklearn import __version__ as sklearn_version
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.logging_config import get_logger
from cardekho.model_experiments import (
    PROVISIONAL_CANDIDATE_FILENAME,
    PROVISIONAL_METADATA_FILENAME,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec
from cardekho.modeling import extract_fitted_feature_names
from cardekho.utils import ensure_directory, load_json, save_json

logger = get_logger(__name__)

MODEL_SELECTION_LOCK_FILENAME = "model_selection_lock.json"
FINAL_MODEL_FILENAME = "final_model.joblib"
FINAL_MODEL_METADATA_FILENAME = "final_model_metadata.json"

PROTECTED_PHASE06_FILES: frozenset[str] = frozenset(
    {
        PROVISIONAL_CANDIDATE_FILENAME,
        PROVISIONAL_METADATA_FILENAME,
    }
)

REQUIRED_LOCK_FIELDS: tuple[str, ...] = (
    "selected_experiment_id",
    "model_family",
    "hyperparameters",
    "preprocessing_configuration",
    "target_transformation",
    "validation_metrics",
    "train_sha256",
    "validation_sha256",
    "selection_date_utc",
    "software_versions",
    "test_set_accessed",
    "lock_immutable",
)

REQUIRED_FINAL_METADATA_FIELDS: tuple[str, ...] = (
    "phase",
    "model_family",
    "experiment_id",
    "hyperparameters",
    "preprocessing_configuration",
    "target_transformation",
    "approved_predictor_names",
    "fitted_feature_names",
    "random_seeds",
    "library_versions",
    "train_validation_row_count",
    "train_sha256",
    "validation_sha256",
    "test_sha256",
    "cv_metrics",
    "validation_metrics",
    "final_test_metrics",
    "artifact_created_utc",
    "test_evaluation_statement",
    "artifact_filename",
)


def get_software_versions() -> dict[str, str]:
    """Return pinned Python and core ML library versions for reproducibility metadata."""
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn_version,
        "xgboost": xgboost.__version__,
        "catboost": catboost.__version__,
        "optuna": optuna.__version__,
        "joblib": joblib.__version__,
    }


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/tuple/Path objects into JSON-serializable primitives."""
    if isinstance(value, Mapping):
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


def build_selection_lock(
    selected_spec: ModelExperimentSpec,
    *,
    validation_metrics: Mapping[str, Any],
    cv_metrics: Mapping[str, Any],
    train_sha256: str,
    validation_sha256: str,
    selection_rationale: str,
    benchmark_reference_id: str = "P06-25-XGB-BASE-LOG1P",
) -> dict[str, Any]:
    """Construct the immutable Phase 07 model-selection lock payload prior to test access."""
    if not train_sha256 or not validation_sha256:
        raise ValueError("Both train_sha256 and validation_sha256 must be non-empty.")

    return {
        "phase": "Phase 07",
        "selected_experiment_id": selected_spec.experiment_id,
        "model_family": selected_spec.model_family,
        "model_variant": selected_spec.model_variant,
        "hyperparameters": _to_json_safe(selected_spec.params_dict()),
        "preprocessing_configuration": {
            "preprocessing_mode": selected_spec.preprocessing_mode,
            "approved_predictor_names": list(DOMAIN_FEATURE_COLUMNS),
        },
        "target_transformation": selected_spec.target_transform,
        "cv_metrics": _to_json_safe(dict(cv_metrics)),
        "validation_metrics": _to_json_safe(dict(validation_metrics)),
        "train_sha256": str(train_sha256),
        "validation_sha256": str(validation_sha256),
        "selection_date_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": get_software_versions(),
        "benchmark_reference_id": benchmark_reference_id,
        "selection_rationale": selection_rationale,
        "test_set_accessed": False,
        "lock_immutable": True,
    }


def verify_selection_lock(lock_payload: Mapping[str, Any]) -> None:
    """Verify that a selection lock mapping has all required fields and valid pre-test state."""
    missing = [field for field in REQUIRED_LOCK_FIELDS if field not in lock_payload]
    if missing:
        raise ValueError(f"Model selection lock missing required fields: {missing}")
    if lock_payload["test_set_accessed"] is not False:
        raise ValueError(
            "Invalid selection lock: test_set_accessed must be False at selection lock time."
        )
    if lock_payload["lock_immutable"] is not True:
        raise ValueError("Invalid selection lock: lock_immutable must be True.")
    if not lock_payload["selected_experiment_id"]:
        raise ValueError("Invalid selection lock: selected_experiment_id cannot be empty.")


def save_selection_lock(
    lock_payload: Mapping[str, Any],
    models_dir: Path,
    *,
    filename: str = MODEL_SELECTION_LOCK_FILENAME,
    allow_overwrite: bool = False,
) -> Path:
    """Persist the immutable model-selection lock JSON under ``models_dir``.

    Raises ``FileExistsError`` if the lock already exists and ``allow_overwrite`` is False.
    Never overwrites protected Phase 06 provisional artifacts.
    """
    if filename in PROTECTED_PHASE06_FILES:
        raise RuntimeError(f"Cannot overwrite protected Phase 06 artifact '{filename}'.")
    verify_selection_lock(lock_payload)
    ensure_directory(models_dir)
    lock_path = models_dir / filename
    if lock_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Immutable model selection lock already exists at {lock_path}; "
            "refusing to modify selection after locking."
        )
    save_json(dict(lock_payload), lock_path, indent=2)
    logger.info("Saved immutable Phase 07 model selection lock to %s", lock_path)
    return lock_path


def load_selection_lock(lock_path: Path) -> dict[str, Any]:
    """Load and validate an existing model-selection lock JSON file."""
    payload = load_json(lock_path)
    verify_selection_lock(payload)
    return payload


def verify_final_metadata(metadata: Mapping[str, Any]) -> None:
    """Validate completeness of ``models/final_model_metadata.json``."""
    missing = [field for field in REQUIRED_FINAL_METADATA_FIELDS if field not in metadata]
    if missing:
        raise ValueError(f"Final model metadata missing required fields: {missing}")
    if list(metadata["approved_predictor_names"]) != list(DOMAIN_FEATURE_COLUMNS):
        raise ValueError("Final model metadata approved_predictor_names mismatch.")
    if int(metadata["train_validation_row_count"]) <= 0:
        raise ValueError("train_validation_row_count must be positive.")


def save_final_model_bundle(
    selected_spec: ModelExperimentSpec,
    fitted_model: Pipeline | TransformedTargetRegressor | BaseEstimator,
    *,
    lock_payload: Mapping[str, Any],
    train_validation_row_count: int,
    test_sha256: str,
    final_test_metrics: Mapping[str, Any],
    models_dir: Path,
    model_filename: str = FINAL_MODEL_FILENAME,
    metadata_filename: str = FINAL_MODEL_METADATA_FILENAME,
) -> tuple[Path, Path]:
    """Persist the final train+validation fitted pipeline and complete metadata JSON.

    Protected Phase 06 provisional artifacts can never be overwritten by this helper.
    """
    if model_filename in PROTECTED_PHASE06_FILES or metadata_filename in PROTECTED_PHASE06_FILES:
        raise RuntimeError("Phase 07 persistence must never overwrite Phase 06 provisional files.")

    verify_selection_lock(lock_payload)
    if str(lock_payload["selected_experiment_id"]) != selected_spec.experiment_id:
        raise ValueError(
            f"Locked experiment '{lock_payload['selected_experiment_id']}' does not match "
            f"fitted spec '{selected_spec.experiment_id}'."
        )

    ensure_directory(models_dir)
    model_path = models_dir / model_filename
    metadata_path = models_dir / metadata_filename

    joblib.dump(fitted_model, model_path)
    feature_names = extract_fitted_feature_names(fitted_model)  # type: ignore[arg-type]

    metadata: dict[str, Any] = {
        "phase": "Phase 07",
        "status": "final_locked_test_evaluated_model",
        "model_family": selected_spec.model_family,
        "model_variant": selected_spec.model_variant,
        "experiment_id": selected_spec.experiment_id,
        "hyperparameters": _to_json_safe(selected_spec.params_dict()),
        "preprocessing_configuration": {
            "preprocessing_mode": selected_spec.preprocessing_mode,
            "approved_predictor_names": list(DOMAIN_FEATURE_COLUMNS),
        },
        "target_transformation": selected_spec.target_transform,
        "approved_predictor_names": list(DOMAIN_FEATURE_COLUMNS),
        "n_approved_predictors": len(DOMAIN_FEATURE_COLUMNS),
        "fitted_feature_names": feature_names,
        "n_fitted_features": len(feature_names),
        "random_seeds": {
            "global_random_seed": RANDOM_STATE,
            "optuna_sampler_seed": RANDOM_STATE,
            "cv_kfold_random_state": RANDOM_STATE,
            "split_random_state": RANDOM_STATE,
        },
        "library_versions": get_software_versions(),
        "train_validation_row_count": int(train_validation_row_count),
        "train_sha256": str(lock_payload["train_sha256"]),
        "validation_sha256": str(lock_payload["validation_sha256"]),
        "test_sha256": str(test_sha256),
        "selection_lock_date_utc": str(lock_payload["selection_date_utc"]),
        "cv_metrics": _to_json_safe(dict(lock_payload["cv_metrics"])),
        "validation_metrics": _to_json_safe(dict(lock_payload["validation_metrics"])),
        "final_test_metrics": _to_json_safe(dict(final_test_metrics)),
        "artifact_created_utc": datetime.now(timezone.utc).isoformat(),
        "test_evaluation_statement": (
            "data/processed/test.csv was never used for Optuna hyperparameter tuning, "
            "preprocessing fitting, feature selection, or model selection; it was loaded "
            "and evaluated strictly once after model selection was locked and the fixed "
            "pipeline was refitted on train + validation."
        ),
        "artifact_filename": model_path.name,
        "metadata_filename": metadata_path.name,
    }
    verify_final_metadata(metadata)
    save_json(metadata, metadata_path, indent=2)
    logger.info("Saved final Phase 07 model bundle to %s and %s", model_path, metadata_path)
    return model_path, metadata_path


def load_final_model_bundle(
    models_dir: Path,
    *,
    model_filename: str = FINAL_MODEL_FILENAME,
    metadata_filename: str = FINAL_MODEL_METADATA_FILENAME,
) -> tuple[Any, dict[str, Any]]:
    """Reload the final fitted pipeline and verify its metadata JSON."""
    model_path = models_dir / model_filename
    metadata_path = models_dir / metadata_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Final model artifact not found: {model_path}")
    fitted_model = joblib.load(model_path)
    metadata = load_json(metadata_path)
    verify_final_metadata(metadata)
    return fitted_model, metadata
