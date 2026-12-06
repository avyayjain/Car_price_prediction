"""Centralized artifact verification, report loading, and read-only schema loader for Phase 09."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.logging_config import get_logger
from cardekho.model_artifacts import (
    FINAL_MODEL_FILENAME,
    FINAL_MODEL_METADATA_FILENAME,
    MODEL_SELECTION_LOCK_FILENAME,
    load_selection_lock,
    verify_final_metadata,
)
from cardekho.modeling import NativeCategoricalPreprocessor
from cardekho.utils import get_project_root, load_json, save_json

logger = get_logger(__name__)

EXPECTED_EXPERIMENT_ID = "P07-TUNED-XGB-T012"
EXPECTED_FINAL_MODEL_SHA256 = "9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39"
EXPECTED_FINAL_METADATA_SHA256 = "4d10be0bda852967cc8398c31e55c7bc32fb6c30fb6af7eb8ec2a113bec98611"
EXPECTED_SELECTION_LOCK_SHA256 = "7f7c580801d1055d9b811c40f09115797e935b0df7295d5590cb7a7b82b40d61"
EXPECTED_COMPARISON_MODEL_SHA256S: dict[str, str] = {
    "svr": "3d03315129d0db37e73c1b2c83033c81e47523b73073ebe1efe63e549c256df5",
    "random_forest": "cca916621391c79f4b2f528ab0d6ccda46b6369300920ed22b25bff981bc3fc7",
    "catboost": "bbc0c5839aa4a93dbe4641f3442d72ea70d83b2c187662e476a72cfbd27107b0",
}
EXPECTED_TRAIN_SHA256 = "ee2d325679c0b4bb7ac2066f906010dcaef0022643bd5bc40af6d19ab8dd4f4b"
EXPECTED_VALIDATION_SHA256 = "38fd7262ef46d0e7bdf4100245cf41d71fc9b840aa1093986127b44649a189f3"

REFERENCE_SCHEMA_REL_PATH = Path("configs") / "app_reference_schema.json"

APPROVED_REPORT_SCHEMAS: dict[str, tuple[str, ...]] = {
    "tables/eda_univariate_numerical_summary.csv": (
        "column",
        "count",
        "missing",
        "min",
        "median",
        "mean",
        "max",
        "skewness",
    ),
    "tables/eda_categorical_summary_brand.csv": ("category", "count", "percentage"),
    "tables/eda_categorical_summary_fuel_type.csv": ("category", "count", "percentage"),
    "tables/eda_categorical_summary_transmission_type.csv": ("category", "count", "percentage"),
    "tables/eda_data_quality_summary.csv": (
        "issue_id",
        "topic",
        "affected_rows",
        "classification",
        "phase03_action",
    ),
    "tables/eda_bivariate_grouped_fuel_type.csv": (
        "fuel_type",
        "count",
        "median",
        "q25",
        "q75",
    ),
    "tables/eda_bivariate_grouped_transmission_type.csv": (
        "transmission_type",
        "count",
        "median",
        "q25",
        "q75",
    ),
    "tables/eda_bivariate_grouped_seller_type.csv": (
        "seller_type",
        "count",
        "median",
        "q25",
        "q75",
    ),
    "odometer_anomaly_audit.csv": (
        "brand",
        "model",
        "vehicle_age",
        "km_driven",
        "selling_price",
        "anomaly_reasons",
    ),
    "cross_validation_results.csv": (
        "experiment_id",
        "model_family",
        "preprocessing_mode",
        "target_transform",
        "cv_mae_mean",
        "cv_rmse_mean",
        "cv_r2_mean",
        "cv_mdape_mean",
        "negative_pred_total",
    ),
    "validation_model_comparison.csv": (
        "experiment_id",
        "model_family",
        "val_mae",
        "val_rmse",
        "val_r2",
        "val_mdape",
        "is_provisional_champion",
    ),
    "phase07_candidate_comparison.csv": (
        "experiment_id",
        "model_family",
        "preprocessing_mode",
        "target_transform",
        "cv_mae_mean",
        "val_mae",
        "val_rmse",
        "val_r2",
        "val_mdape",
        "is_final_selected",
        "selection_status",
    ),
    "phase07_test_predictions.csv": (
        "record_id",
        "brand",
        "model",
        "actual_inr",
        "predicted_inr",
        "residual_inr",
        "abs_error_inr",
        "ape_pct",
    ),
    "optuna_trial_results.csv": (
        "study_name",
        "model_family",
        "trial_number",
        "state",
        "objective_cv_mae_inr",
    ),
    "shap_global_importance.csv": (
        "feature",
        "raw_predictor",
        "mean_abs_shap_log1p",
        "output_scale",
        "rank",
    ),
    "shap_sample_values.csv": (
        "record_id",
        "brand",
        "model",
        "vehicle_age",
        "actual_selling_price_inr",
        "predicted_selling_price_inr",
        "log1p_base_value",
        "log1p_prediction",
    ),
    "permutation_importance.csv": (
        "feature",
        "original_val_mae_inr",
        "mae_increase_mean_inr",
        "mae_increase_pct",
        "rank",
    ),
    "feature_ablation_results.csv": (
        "experiment_id",
        "label",
        "removed_group",
        "val_mae",
        "delta_val_mae_inr",
        "delta_val_mae_pct",
    ),
    "cluster_profiles.csv": (
        "cluster_id",
        "n_vehicles",
        "share_pct",
        "median_vehicle_age",
        "median_max_power",
        "post_hoc_median_selling_price_inr",
        "descriptive_segment_label",
    ),
    "clustering_model_comparison.csv": (
        "representation",
        "algorithm",
        "k",
        "silhouette_score",
        "davies_bouldin_index",
        "stability_ari_mean",
        "is_selected",
    ),
    "age_price_analysis.csv": (
        "analysis_level",
        "age_or_group",
        "n_cars",
        "median_price_inr",
        "median_ci95_low_inr",
        "median_ci95_high_inr",
        "mean_price_inr",
    ),
    "brand_resale_intelligence.csv": (
        "brand",
        "n_cars",
        "comparison_mode",
        "observed_median_price_inr",
        "adjusted_counterfactual_median_inr",
    ),
    "market_pricing_signals.csv": (
        "record_id",
        "partition",
        "brand",
        "vehicle_age",
        "actual_price_inr",
        "predicted_price_inr",
        "pct_deviation",
        "pricing_signal_label",
    ),
}


class ArtifactIntegrityError(RuntimeError):
    """Raised when a locked model or audit metadata file is missing, malformed, or tampered."""


@dataclass(frozen=True)
class ArtifactIntegrityReport:
    """Read-only integrity status for all locked model and schema artifacts."""

    model_path: Path
    metadata_path: Path
    lock_path: Path
    reference_schema_path: Path
    model_exists: bool
    model_sha256: str | None
    model_hash_verified: bool
    metadata_verified: bool
    metadata_sha256: str | None
    lock_verified: bool
    lock_sha256: str | None
    reference_schema_exists: bool
    experiment_id: str | None
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_ready_for_inference(self) -> bool:
        """Return True iff the frozen model, lock, metadata, and reference schema all verify."""
        return (
            self.model_exists
            and self.model_hash_verified
            and self.metadata_verified
            and self.lock_verified
            and self.reference_schema_exists
            and not self.errors
        )


def assert_non_test_path(path: Path | str) -> Path:
    """Strictly refuse any file path targeting the locked ``test.csv`` dataset."""
    candidate = Path(path)
    normalized = str(candidate).replace("\\", "/").lower()
    if candidate.name.lower() == "test.csv" or normalized.endswith("/test.csv"):
        raise PermissionError(
            "Phase 09 governance forbids loading or inspecting data/processed/test.csv."
        )
    return candidate


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum of an existing file."""
    assert_non_test_path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_project_root(project_root: Path | None = None) -> Path:
    """Return resolved project root directory."""
    return (project_root or get_project_root()).resolve()


def resolve_final_model_path(
    project_root: Path | None = None,
    *,
    model_path_override: Path | None = None,
) -> Path:
    """Resolve ``models/final_model.joblib`` (or ``CARDEKHO_MODEL_PATH`` override if set)."""
    if model_path_override is not None:
        return assert_non_test_path(Path(model_path_override)).resolve()
    env_override = os.getenv("CARDEKHO_MODEL_PATH")
    if env_override and env_override.strip():
        return assert_non_test_path(Path(env_override.strip())).resolve()
    root = resolve_project_root(project_root)
    return (root / "models" / FINAL_MODEL_FILENAME).resolve()


def verify_artifact_integrity(
    project_root: Path | None = None,
    *,
    model_path_override: Path | None = None,
    expected_model_sha256: str = EXPECTED_FINAL_MODEL_SHA256,
    expected_metadata_sha256: str = EXPECTED_FINAL_METADATA_SHA256,
    expected_lock_sha256: str = EXPECTED_SELECTION_LOCK_SHA256,
    check_model_binary: bool = True,
) -> ArtifactIntegrityReport:
    """Inspect and cryptographically verify Phase 07 model, metadata, lock, and app schema."""
    root = resolve_project_root(project_root)
    model_path = resolve_final_model_path(root, model_path_override=model_path_override)
    metadata_path = (root / "models" / FINAL_MODEL_METADATA_FILENAME).resolve()
    lock_path = (root / "models" / MODEL_SELECTION_LOCK_FILENAME).resolve()
    ref_schema_path = (root / REFERENCE_SCHEMA_REL_PATH).resolve()

    errors: list[str] = []
    warnings: list[str] = []

    metadata_verified = False
    metadata_sha256: str | None = None
    experiment_id: str | None = None
    if not metadata_path.exists():
        errors.append(f"Missing final model metadata JSON: {metadata_path}")
    else:
        try:
            metadata_sha256 = compute_file_sha256(metadata_path)
            metadata = load_json(metadata_path)
            verify_final_metadata(metadata)
            experiment_id = str(metadata.get("experiment_id"))
            if experiment_id != EXPECTED_EXPERIMENT_ID:
                errors.append(
                    f"Unexpected final model experiment_id '{experiment_id}' "
                    f"(expected '{EXPECTED_EXPERIMENT_ID}')."
                )
            elif metadata_sha256 != expected_metadata_sha256:
                errors.append(
                    "final_model_metadata.json SHA-256 mismatch: "
                    f"got {metadata_sha256}, expected {expected_metadata_sha256}."
                )
            else:
                metadata_verified = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid final_model_metadata.json: {exc}")

    lock_verified = False
    lock_sha256: str | None = None
    if not lock_path.exists():
        errors.append(f"Missing model selection lock JSON: {lock_path}")
    else:
        try:
            lock_sha256 = compute_file_sha256(lock_path)
            lock_payload = load_selection_lock(lock_path)
            if str(lock_payload.get("selected_experiment_id")) != EXPECTED_EXPERIMENT_ID:
                errors.append(
                    "model_selection_lock.json selected_experiment_id mismatch: "
                    f"{lock_payload.get('selected_experiment_id')}."
                )
            elif lock_sha256 != expected_lock_sha256:
                errors.append(
                    "model_selection_lock.json SHA-256 mismatch: "
                    f"got {lock_sha256}, expected {expected_lock_sha256}."
                )
            else:
                lock_verified = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid model_selection_lock.json: {exc}")

    model_exists = False
    model_sha256: str | None = None
    model_hash_verified = False
    if check_model_binary:
        model_exists = model_path.exists()
        if not model_exists:
            errors.append(
                f"Final model binary not found at '{model_path}'. Because '.joblib' binaries are "
                "ignored in Git, ensure 'models/final_model.joblib' is present locally or set "
                "CARDEKHO_MODEL_PATH."
            )
        else:
            model_sha256 = compute_file_sha256(model_path)
            if model_sha256 != expected_model_sha256:
                errors.append(
                    "Final model binary SHA-256 verification failed: "
                    f"got {model_sha256}, expected {expected_model_sha256}."
                )
            else:
                model_hash_verified = True

    ref_exists = ref_schema_path.exists()
    if not ref_exists:
        warnings.append(f"Reference schema JSON missing at {ref_schema_path}.")

    return ArtifactIntegrityReport(
        model_path=model_path,
        metadata_path=metadata_path,
        lock_path=lock_path,
        reference_schema_path=ref_schema_path,
        model_exists=model_exists,
        model_sha256=model_sha256,
        model_hash_verified=model_hash_verified,
        metadata_verified=metadata_verified,
        metadata_sha256=metadata_sha256,
        lock_verified=lock_verified,
        lock_sha256=lock_sha256,
        reference_schema_exists=ref_exists,
        experiment_id=experiment_id,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def load_final_model_verified(
    project_root: Path | None = None,
    *,
    model_path_override: Path | None = None,
) -> tuple[Any, dict[str, Any], ArtifactIntegrityReport]:
    """Verify integrity checksums and load the read-only ``models/final_model.joblib`` bundle."""
    report = verify_artifact_integrity(
        project_root=project_root,
        model_path_override=model_path_override,
    )
    if not report.model_exists:
        raise FileNotFoundError(
            report.errors[0] if report.errors else f"Model missing: {report.model_path}"
        )
    if not (report.model_hash_verified and report.metadata_verified and report.lock_verified):
        raise ArtifactIntegrityError(" | ".join(report.errors))

    fitted_model = joblib.load(report.model_path)
    metadata = load_json(report.metadata_path)
    verify_final_metadata(metadata)

    expected_cols = list(DOMAIN_FEATURE_COLUMNS)
    model_cols = list(getattr(fitted_model, "feature_names_in_", []))
    if model_cols != expected_cols:
        raise ArtifactIntegrityError(
            f"Loaded model expected predictor schema mismatch: {model_cols} != {expected_cols}"
        )
    if not hasattr(fitted_model, "predict"):
        raise ArtifactIntegrityError(
            "Loaded artifact does not expose a callable .predict() method."
        )

    return fitted_model, metadata, report


def load_reference_schema(project_root: Path | None = None) -> dict[str, Any]:
    """Load the precomputed non-test UI reference schema JSON with basic validation."""
    root = resolve_project_root(project_root)
    schema_path = root / REFERENCE_SCHEMA_REL_PATH
    assert_non_test_path(schema_path)
    schema = load_json(schema_path)
    required_keys = (
        "approved_predictor_columns",
        "brands",
        "brand_to_models",
        "categorical_options",
        "numeric_bounds",
        "model_profiles",
    )
    missing = [k for k in required_keys if k not in schema]
    if missing:
        raise ValueError(f"Reference schema JSON missing required keys: {missing}")
    if list(schema["approved_predictor_columns"]) != list(DOMAIN_FEATURE_COLUMNS):
        raise ValueError("Reference schema approved_predictor_columns mismatch.")
    return schema


def build_reference_schema_from_non_test_splits(
    project_root: Path | None = None,
    *,
    write_path: Path | None = None,
) -> dict[str, Any]:
    """Build ``configs/app_reference_schema.json`` strictly from ``train.csv`` + ``validation.csv``.

    Explicitly verifies non-test SHA-256 hashes and refuses any path to ``test.csv``.
    """
    root = resolve_project_root(project_root)
    train_path = assert_non_test_path(root / "data" / "processed" / "train.csv")
    val_path = assert_non_test_path(root / "data" / "processed" / "validation.csv")
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Non-test splits train.csv / validation.csv are required to build schema."
        )

    if compute_file_sha256(train_path) != EXPECTED_TRAIN_SHA256:
        raise ArtifactIntegrityError("train.csv SHA-256 mismatch while building reference schema.")
    if compute_file_sha256(val_path) != EXPECTED_VALIDATION_SHA256:
        raise ArtifactIntegrityError(
            "validation.csv SHA-256 mismatch while building reference schema."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    combined = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    brands = sorted(combined["brand"].dropna().astype(str).unique().tolist())
    brand_to_models: dict[str, list[str]] = {}
    for b in brands:
        models = sorted(
            combined.loc[combined["brand"] == b, "model"].dropna().astype(str).unique().tolist()
        )
        brand_to_models[b] = models

    categorical_options = {
        "seller_type": sorted(combined["seller_type"].dropna().astype(str).unique().tolist()),
        "fuel_type": sorted(combined["fuel_type"].dropna().astype(str).unique().tolist()),
        "transmission_type": sorted(
            combined["transmission_type"].dropna().astype(str).unique().tolist()
        ),
        "seats": sorted(int(v) for v in combined["seats"].dropna().astype(int).unique().tolist()),
    }

    numeric_bounds: dict[str, dict[str, float]] = {}
    for col in ("vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"):
        series = combined[col].dropna().astype(float)
        numeric_bounds[col] = {
            "min": float(series.min()),
            "p01": float(series.quantile(0.01)),
            "p05": float(series.quantile(0.05)),
            "median": float(series.median()),
            "p95": float(series.quantile(0.95)),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
        }

    model_profiles: dict[str, dict[str, Any]] = {}
    for (b, m), grp in combined.groupby(["brand", "model"], sort=True):
        key = f"{b}||{m}"
        model_profiles[key] = {
            "brand": str(b),
            "model": str(m),
            "n_listings": int(len(grp)),
            "vehicle_age": int(round(float(grp["vehicle_age"].median()))),
            "km_driven": int(round(float(grp["km_driven"].median()))),
            "mileage": round(float(grp["mileage"].median()), 2),
            "engine": int(round(float(grp["engine"].median()))),
            "max_power": round(float(grp["max_power"].median()), 1),
            "seats": int(grp["seats"].dropna().mode().iloc[0])
            if not grp["seats"].dropna().empty
            else 5,
            "fuel_type": str(grp["fuel_type"].mode().iloc[0]),
            "transmission_type": str(grp["transmission_type"].mode().iloc[0]),
            "seller_type": str(grp["seller_type"].mode().iloc[0]),
        }

    presets: list[dict[str, Any]] = []
    for label, b, m in (
        ("Popular Budget Hatchback (Maruti Swift)", "Maruti", "Swift"),
        ("Mid-Size Family SUV (Hyundai Creta)", "Hyundai", "Creta"),
        ("Luxury Automatic Sedan (BMW 3 Series)", "BMW", "3"),
    ):
        prof = model_profiles.get(f"{b}||{m}")
        if prof is not None:
            presets.append(
                {
                    "label": label,
                    "inputs": {col: prof[col] for col in DOMAIN_FEATURE_COLUMNS},
                }
            )

    schema: dict[str, Any] = {
        "schema_version": "1.0.0",
        "source_partitions": ["data/processed/train.csv", "data/processed/validation.csv"],
        "source_row_count": int(len(combined)),
        "test_csv_accessed": False,
        "approved_predictor_columns": list(DOMAIN_FEATURE_COLUMNS),
        "brands": brands,
        "brand_to_models": brand_to_models,
        "categorical_options": categorical_options,
        "numeric_bounds": numeric_bounds,
        "model_profiles": model_profiles,
        "sample_presets": presets,
    }

    target_path = write_path or (root / REFERENCE_SCHEMA_REL_PATH)
    save_json(schema, target_path, indent=2)
    return schema


def load_approved_report_csv(
    relative_path: str | Path,
    *,
    project_root: Path | None = None,
    required_columns: Sequence[str] | None = None,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Load an approved Phase 02–08 report CSV after checking existence and required columns."""
    root = resolve_project_root(project_root)
    rel = Path(str(relative_path))
    assert_non_test_path(rel)
    full_path = (
        (root / "reports" / rel).resolve() if rel.parts[0] != "reports" else (root / rel).resolve()
    )
    assert_non_test_path(full_path)

    if not full_path.exists():
        raise FileNotFoundError(f"Approved report CSV not found: {full_path}")

    df = pd.read_csv(full_path)
    if not allow_empty and df.empty:
        raise ValueError(f"Approved report CSV is empty: {full_path}")

    norm_key = str(rel).replace("\\", "/")
    if norm_key.startswith("reports/"):
        norm_key = norm_key[len("reports/") :]
    expected_cols = (
        tuple(required_columns)
        if required_columns is not None
        else APPROVED_REPORT_SCHEMAS.get(norm_key, ())
    )
    if expected_cols:
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Report CSV '{norm_key}' is missing required column(s): {missing}")
    return df


def load_approved_report_md(
    relative_path: str | Path,
    *,
    project_root: Path | None = None,
) -> str:
    """Load an approved Phase 01–08 Markdown report with explicit existence guard."""
    root = resolve_project_root(project_root)
    rel = Path(str(relative_path))
    assert_non_test_path(rel)
    full_path = (
        (root / "reports" / rel).resolve() if rel.parts[0] != "reports" else (root / rel).resolve()
    )
    if not full_path.exists():
        raise FileNotFoundError(f"Approved report document not found: {full_path}")
    return full_path.read_text(encoding="utf-8")


def get_figure_path(
    filename: str,
    *,
    project_root: Path | None = None,
) -> Path:
    """Resolve and validate an approved PNG figure under ``reports/figures/``."""
    assert_non_test_path(filename)
    root = resolve_project_root(project_root)
    fig_path = (root / "reports" / "figures" / filename).resolve()
    if not fig_path.exists():
        raise FileNotFoundError(f"Approved report figure not found: {fig_path}")
    return fig_path


def verify_all_approved_reports_available(
    project_root: Path | None = None,
) -> dict[str, bool]:
    """Return availability status across all registered report CSVs without crashing."""
    status: dict[str, bool] = {}
    for rel_path in APPROVED_REPORT_SCHEMAS:
        try:
            load_approved_report_csv(rel_path, project_root=project_root)
            status[rel_path] = True
        except Exception:  # noqa: BLE001
            status[rel_path] = False
    return status


def get_metadata_metric_snapshot(metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract clean CV, Validation, and Test metric dictionaries from verified metadata."""
    return {
        "cv": dict(metadata.get("cv_metrics", {})),
        "validation": dict(metadata.get("validation_metrics", {})),
        "test": dict(metadata.get("final_test_metrics", {})),
    }


COMPARISON_MODELS_SUBDIR = Path("models") / "comparison"


@dataclass(frozen=True)
class ComparisonModelSpec:
    """Static governance specification for each of the Top 4 project model families."""

    model_key: str
    model_name: str
    display_name: str
    experiment_id: str
    model_family: str
    preprocessing_mode: str
    target_transform: str
    model_status: str
    explanation: str
    is_final_selected: bool
    default_rel_path: Path
    requirements_note: str


COMPARISON_MODEL_SPECS: tuple[ComparisonModelSpec, ...] = (
    ComparisonModelSpec(
        model_key="xgboost",
        model_name="XGBoost",
        display_name="XGBoost",
        experiment_id=EXPECTED_EXPERIMENT_ID,
        model_family="XGBRegressor",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        model_status="Final selected model",
        explanation="Primary recommendation",
        is_final_selected=True,
        default_rel_path=Path("models") / FINAL_MODEL_FILENAME,
        requirements_note=(
            "Verified frozen models/final_model.joblib + final_model_metadata.json + "
            "model_selection_lock.json (config_a_baseline + TransformedTargetRegressor "
            "log1p/expm1)."
        ),
    ),
    ComparisonModelSpec(
        model_key="svr",
        model_name="SVR",
        display_name="SVR (RBF)",
        experiment_id="P06-14-SVR-ROBUST-LOG1P",
        model_family="SVR",
        preprocessing_mode="config_c_robust",
        target_transform="log1p",
        model_status="Benchmark candidate",
        explanation="Strong CV performance",
        is_final_selected=False,
        default_rel_path=COMPARISON_MODELS_SUBDIR / "svr_rbf.joblib",
        requirements_note=(
            "Requires a validated serialized Pipeline bundle at "
            "models/comparison/svr_rbf.joblib combining config_c_robust "
            "(RobustScaler + OneHotEncoder over the 11 DOMAIN_FEATURE_COLUMNS) with "
            "TransformedTargetRegressor(log1p/expm1) fitted strictly on non-test splits "
            "(without parsing or using test.csv)."
        ),
    ),
    ComparisonModelSpec(
        model_key="random_forest",
        model_name="Random Forest",
        display_name="Random Forest",
        experiment_id="P07-TUNED-RF-T023",
        model_family="RandomForestRegressor",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        model_status="Benchmark candidate",
        explanation="Tree ensemble comparison",
        is_final_selected=False,
        default_rel_path=COMPARISON_MODELS_SUBDIR / "random_forest.joblib",
        requirements_note=(
            "Requires a validated serialized Pipeline bundle at "
            "models/comparison/random_forest.joblib combining config_a_baseline "
            "(median numeric + mode/OneHotEncoder categoricals over the 11 predictors) with "
            "TransformedTargetRegressor(log1p/expm1) fitted strictly on non-test splits."
        ),
    ),
    ComparisonModelSpec(
        model_key="catboost",
        model_name="CatBoost",
        display_name="CatBoost",
        experiment_id="P07-TUNED-CAT-T022",
        model_family="CatBoostRegressor",
        preprocessing_mode="native_catboost_base",
        target_transform="log1p",
        model_status="Benchmark candidate",
        explanation="Native categorical handling",
        is_final_selected=False,
        default_rel_path=COMPARISON_MODELS_SUBDIR / "catboost.joblib",
        requirements_note=(
            "Requires a validated serialized Pipeline bundle at "
            "models/comparison/catboost.joblib combining native_catboost_base "
            "(NativeCategoricalPreprocessor string categoricals + CatBoostRegressor cat_features) "
            "with TransformedTargetRegressor(log1p/expm1) fitted strictly on non-test splits."
        ),
    ),
)


@dataclass(frozen=True)
class LoadedComparisonArtifact:
    """Runtime verification result for one Top-4 comparison model family."""

    spec: ComparisonModelSpec
    artifact_path: Path
    is_available: bool
    estimator: Any | None = None
    unavailable_reason: str | None = None
    artifact_sha256: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _collect_pipeline_transformer_names(node: Any) -> set[str]:
    """Recursively collect estimator/transformer class names inside a Pipeline."""
    names: set[str] = {type(node).__name__}
    if isinstance(node, Pipeline):
        for _, step in node.steps:
            names.update(_collect_pipeline_transformer_names(step))
    elif isinstance(node, ColumnTransformer):
        for _, trans, _ in node.transformers:
            if trans not in {"drop", "passthrough"}:
                names.update(_collect_pipeline_transformer_names(trans))
    return names


def validate_comparison_pipeline_artifact(
    artifact: Any,
    spec: ComparisonModelSpec,
    *,
    metadata: Mapping[str, Any] | None = None,
    actual_sha256: str | None = None,
) -> tuple[bool, str | None]:
    """Validate schema, target inverse transform, estimator family, and preprocessing steps."""
    if not hasattr(artifact, "predict") or not callable(artifact.predict):
        return False, "Serialized artifact does not expose a callable .predict() method."

    expected_cols = list(DOMAIN_FEATURE_COLUMNS)

    if spec.target_transform == "log1p":
        if not isinstance(artifact, TransformedTargetRegressor):
            return (
                False,
                "Missing TransformedTargetRegressor wrapper for mandatory log1p/expm1 target "
                "inverse transformation.",
            )
        func_name = getattr(artifact.func, "__name__", "")
        inv_name = getattr(artifact.inverse_func, "__name__", "")
        if func_name != "log1p" or inv_name != "expm1":
            return (
                False,
                f"Target transform mismatch: expected log1p/expm1, got {func_name}/{inv_name}.",
            )
        inner: Any = getattr(artifact, "regressor_", None)
    else:
        inner = artifact

    if not isinstance(inner, Pipeline) or len(inner.steps) < 2:
        return (
            False,
            "Artifact must be a fitted sklearn Pipeline combining preprocessing and estimator.",
        )

    prep_step = inner.named_steps.get("prep", inner[0])
    est_step = inner.named_steps.get("regressor", inner[-1])

    model_cols = list(getattr(artifact, "feature_names_in_", []))
    if (
        not model_cols
        and isinstance(prep_step, NativeCategoricalPreprocessor)
        and hasattr(prep_step, "validator_")
    ):
        model_cols = list(getattr(prep_step.validator_, "feature_names_in_", []))
    if model_cols != expected_cols:
        return (
            False,
            f"Input schema mismatch: expected {expected_cols}, got {model_cols or 'missing'}.",
        )

    actual_family = type(est_step).__name__
    if actual_family != spec.model_family:
        return (
            False,
            f"Model family mismatch: expected {spec.model_family}, got {actual_family}.",
        )

    prep_types = _collect_pipeline_transformer_names(prep_step)

    if spec.preprocessing_mode == "config_c_robust":
        if "RobustScaler" not in prep_types or "OneHotEncoder" not in prep_types:
            return (
                False,
                "SVR comparison artifact must use config_c_robust preprocessing "
                "(RobustScaler + OneHotEncoder).",
            )
        if getattr(est_step, "kernel", None) != "rbf":
            return (
                False,
                f"SVR kernel mismatch: expected 'rbf', got {getattr(est_step, 'kernel', None)!r}.",
            )
    elif spec.preprocessing_mode == "config_a_baseline":
        if "OneHotEncoder" not in prep_types:
            return (
                False,
                f"{spec.display_name} artifact must use config_a_baseline OneHotEncoder pipeline.",
            )
        if isinstance(prep_step, NativeCategoricalPreprocessor):
            return False, "Expected OneHotEncoder baseline pipeline, got NativeCategorical."
        disallowed_scalers = sorted({"StandardScaler", "RobustScaler"} & prep_types)
        if disallowed_scalers:
            return (
                False,
                f"{spec.display_name} artifact uses disallowed scaler(s) "
                f"{', '.join(disallowed_scalers)} under config_a_baseline preprocessing.",
            )
    elif spec.preprocessing_mode == "native_catboost_base":
        if not isinstance(prep_step, NativeCategoricalPreprocessor):
            return (
                False,
                "CatBoost benchmark artifact must use NativeCategoricalPreprocessor "
                "(native_catboost_base) without OHE.",
            )

    if not spec.is_final_selected:
        if not isinstance(metadata, Mapping) or not metadata:
            return (
                False,
                "Missing or empty companion metadata JSON for non-final comparison artifact.",
            )
        test_accessed = metadata.get("test_set_accessed")
        if test_accessed is True:
            return False, "Rejected comparison metadata indicating test.csv access."
        if test_accessed is not False:
            return (
                False,
                "Comparison metadata must explicitly set boolean 'test_set_accessed': false.",
            )

        meta_exp_id = metadata.get("experiment_id")
        if not isinstance(meta_exp_id, str) or meta_exp_id != spec.experiment_id:
            return (
                False,
                f"Metadata experiment_id mismatch: {meta_exp_id!r} != {spec.experiment_id!r}.",
            )

        prep_cfg = metadata.get("preprocessing_configuration")
        meta_prep = metadata.get("preprocessing_mode") or (
            prep_cfg.get("preprocessing_mode") if isinstance(prep_cfg, Mapping) else None
        )
        if not isinstance(meta_prep, str) or meta_prep != spec.preprocessing_mode:
            return (
                False,
                f"Metadata preprocessing_mode mismatch: {meta_prep!r} != "
                f"{spec.preprocessing_mode!r}.",
            )

        meta_target = metadata.get("target_transform") or metadata.get("target_transformation")
        if not isinstance(meta_target, str) or meta_target != spec.target_transform:
            return (
                False,
                f"Metadata target_transform mismatch: {meta_target!r} != "
                f"{spec.target_transform!r}.",
            )

        feat_schema = metadata.get("feature_schema")
        meta_predictors = metadata.get("approved_predictor_names")
        if meta_predictors is None and isinstance(feat_schema, Mapping):
            meta_predictors = feat_schema.get("approved_predictor_names")
        if (
            not isinstance(meta_predictors, Sequence)
            or isinstance(meta_predictors, str | bytes)
            or list(meta_predictors) != expected_cols
        ):
            return (
                False,
                "Metadata approved_predictor_names missing or mismatched against frozen 11 "
                "predictors.",
            )
        if isinstance(feat_schema, Mapping) and "approved_predictor_names" in feat_schema:
            nested_predictors = feat_schema.get("approved_predictor_names")
            if (
                not isinstance(nested_predictors, Sequence)
                or isinstance(nested_predictors, str | bytes)
                or list(nested_predictors) != expected_cols
            ):
                return (
                    False,
                    "Metadata feature_schema.approved_predictor_names mismatched against "
                    "frozen 11 predictors.",
                )

        meta_sha = metadata.get("artifact_sha256")
        if not isinstance(meta_sha, str) or not meta_sha.strip():
            return False, "Comparison metadata missing required 'artifact_sha256' checksum."
        if not actual_sha256:
            return (
                False,
                "Missing computed artifact SHA-256 for comparison checksum verification.",
            )
        if meta_sha.strip().lower() != str(actual_sha256).strip().lower():
            return (
                False,
                f"Artifact SHA-256 mismatch against companion metadata: "
                f"{meta_sha} != {actual_sha256}.",
            )
    elif metadata is not None:
        if metadata.get("test_set_accessed") is True:
            return False, "Rejected comparison metadata indicating test.csv access."
        meta_exp_id = metadata.get("experiment_id")
        if meta_exp_id and str(meta_exp_id) != spec.experiment_id:
            return (
                False,
                f"Metadata experiment_id mismatch: {meta_exp_id!r} != {spec.experiment_id!r}.",
            )
        prep_cfg = metadata.get("preprocessing_configuration")
        meta_prep = metadata.get("preprocessing_mode") or (
            prep_cfg.get("preprocessing_mode") if isinstance(prep_cfg, Mapping) else None
        )
        if meta_prep and str(meta_prep) != spec.preprocessing_mode:
            return (
                False,
                f"Metadata preprocessing_mode mismatch: {meta_prep!r} != "
                f"{spec.preprocessing_mode!r}.",
            )
        meta_target = metadata.get("target_transform") or metadata.get("target_transformation")
        if meta_target and str(meta_target) != spec.target_transform:
            return (
                False,
                f"Metadata target_transform mismatch: {meta_target!r} != "
                f"{spec.target_transform!r}.",
            )
        feat_schema = metadata.get("feature_schema")
        meta_predictors = metadata.get("approved_predictor_names") or (
            feat_schema.get("approved_predictor_names")
            if isinstance(feat_schema, Mapping)
            else None
        )
        if meta_predictors is not None and list(meta_predictors) != expected_cols:
            return (
                False,
                "Metadata approved_predictor_names mismatch against frozen 11 predictors.",
            )
        meta_sha = metadata.get("artifact_sha256")
        if meta_sha and actual_sha256 and str(meta_sha) != str(actual_sha256):
            return (
                False,
                f"Artifact SHA-256 mismatch against companion metadata: "
                f"{meta_sha} != {actual_sha256}.",
            )

    return True, None


def load_comparison_model_registry(
    project_root: Path | None = None,
    *,
    comparison_dir_override: Path | None = None,
    artifact_paths_override: Mapping[str, Path | str] | None = None,
    final_model_path_override: Path | None = None,
    enforce_approved_hashes: bool = False,
    require_all_available: bool = False,
) -> tuple[LoadedComparisonArtifact, ...]:
    """Load read-only Top 4 comparison artifacts without retraining or reading test.csv."""
    root = resolve_project_root(project_root)
    if comparison_dir_override is not None:
        comp_dir = assert_non_test_path(Path(comparison_dir_override)).resolve()
    else:
        comp_dir = (root / COMPARISON_MODELS_SUBDIR).resolve()

    override_map: dict[str, Path] = {}
    if artifact_paths_override is not None:
        for k, raw_p in artifact_paths_override.items():
            override_map[str(k)] = assert_non_test_path(Path(raw_p)).resolve()

    loaded: list[LoadedComparisonArtifact] = []
    for spec in COMPARISON_MODEL_SPECS:
        if spec.is_final_selected:
            resolved_path = override_map.get(
                spec.model_key,
                resolve_final_model_path(root, model_path_override=final_model_path_override),
            )
            assert_non_test_path(resolved_path)
            try:
                fitted, meta, report = load_final_model_verified(
                    root,
                    model_path_override=resolved_path,
                )
                xgb_meta = dict(meta)
                xgb_meta.setdefault("experiment_id", EXPECTED_EXPERIMENT_ID)
                xgb_meta.setdefault("artifact_origin", "frozen_phase07_final_model")
                if "training_scope" not in xgb_meta and "train_validation_row_count" in meta:
                    xgb_meta["training_scope"] = (
                        f"train.csv + validation.csv "
                        f"({int(meta['train_validation_row_count']):,} rows)"
                    )
                xgb_meta.setdefault("artifact_sha256", report.model_sha256)
                valid, err = validate_comparison_pipeline_artifact(
                    fitted,
                    spec,
                    metadata=xgb_meta,
                    actual_sha256=report.model_sha256,
                )
                if not valid:
                    loaded.append(
                        LoadedComparisonArtifact(
                            spec=spec,
                            artifact_path=resolved_path,
                            is_available=False,
                            unavailable_reason=err,
                            metadata=xgb_meta,
                        )
                    )
                else:
                    loaded.append(
                        LoadedComparisonArtifact(
                            spec=spec,
                            artifact_path=resolved_path,
                            is_available=True,
                            estimator=fitted,
                            artifact_sha256=report.model_sha256,
                            metadata=xgb_meta,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                loaded.append(
                    LoadedComparisonArtifact(
                        spec=spec,
                        artifact_path=resolved_path,
                        is_available=False,
                        unavailable_reason=f"Final model unavailable or failed integrity: {exc}",
                    )
                )
            continue

        resolved_path = override_map.get(
            spec.model_key,
            (comp_dir / spec.default_rel_path.name).resolve(),
        )
        assert_non_test_path(resolved_path)

        if not resolved_path.exists():
            loaded.append(
                LoadedComparisonArtifact(
                    spec=spec,
                    artifact_path=resolved_path,
                    is_available=False,
                    unavailable_reason=(
                        f"No validated serialized model artifact exists at "
                        f"'{spec.default_rel_path.as_posix()}'. Phases 06–07 recorded CV and "
                        "validation benchmark metrics in reports/, and froze only final XGBoost "
                        f"({EXPECTED_EXPERIMENT_ID}) plus provisional Phase 06 XGBoost baseline."
                    ),
                )
            )
            continue

        meta_path = resolved_path.with_name(f"{resolved_path.stem}_metadata.json")
        if (
            not meta_path.exists()
            and spec.model_key in override_map
            and comparison_dir_override is None
        ):
            repo_meta_path = (comp_dir / f"{spec.default_rel_path.stem}_metadata.json").resolve()
            if repo_meta_path.exists():
                meta_path = repo_meta_path
        assert_non_test_path(meta_path)
        if not meta_path.exists():
            loaded.append(
                LoadedComparisonArtifact(
                    spec=spec,
                    artifact_path=resolved_path,
                    is_available=False,
                    unavailable_reason=(
                        f"Missing required companion metadata JSON: '{meta_path.name}'."
                    ),
                )
            )
            continue

        try:
            loaded_meta = load_json(meta_path)
        except Exception as exc:  # noqa: BLE001
            loaded.append(
                LoadedComparisonArtifact(
                    spec=spec,
                    artifact_path=resolved_path,
                    is_available=False,
                    unavailable_reason=f"Invalid companion metadata JSON: {exc}",
                )
            )
            continue

        if not isinstance(loaded_meta, Mapping) or not loaded_meta:
            loaded.append(
                LoadedComparisonArtifact(
                    spec=spec,
                    artifact_path=resolved_path,
                    is_available=False,
                    unavailable_reason=(
                        f"Companion metadata JSON is empty or malformed: '{meta_path.name}'."
                    ),
                )
            )
            continue

        meta_payload = dict(loaded_meta)

        try:
            sha = compute_file_sha256(resolved_path)
            if enforce_approved_hashes:
                expected_sha = EXPECTED_COMPARISON_MODEL_SHA256S.get(spec.model_key)
                if expected_sha is None or sha != expected_sha:
                    loaded.append(
                        LoadedComparisonArtifact(
                            spec=spec,
                            artifact_path=resolved_path,
                            is_available=False,
                            unavailable_reason=(
                                f"{spec.display_name} binary SHA-256 verification failed: "
                                f"got {sha}, expected {expected_sha}."
                            ),
                            artifact_sha256=sha,
                            metadata=meta_payload,
                        )
                    )
                    continue
            cand_model = joblib.load(resolved_path)
            valid, err = validate_comparison_pipeline_artifact(
                cand_model,
                spec,
                metadata=meta_payload,
                actual_sha256=sha,
            )
            if not valid:
                loaded.append(
                    LoadedComparisonArtifact(
                        spec=spec,
                        artifact_path=resolved_path,
                        is_available=False,
                        unavailable_reason=err,
                        artifact_sha256=sha,
                        metadata=meta_payload,
                    )
                )
            else:
                loaded.append(
                    LoadedComparisonArtifact(
                        spec=spec,
                        artifact_path=resolved_path,
                        is_available=True,
                        estimator=cand_model,
                        artifact_sha256=sha,
                        metadata=meta_payload,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            loaded.append(
                LoadedComparisonArtifact(
                    spec=spec,
                    artifact_path=resolved_path,
                    is_available=False,
                    unavailable_reason=f"Failed loading/validating artifact: {exc}",
                )
            )

    if require_all_available:
        missing_models = [item for item in loaded if not item.is_available]
        if missing_models:
            detail = "; ".join(
                f"{item.spec.display_name}: {item.unavailable_reason}" for item in missing_models
            )
            raise ArtifactIntegrityError(
                f"All four comparison models must pass verification before loading: {detail}"
            )

    return tuple(loaded)
