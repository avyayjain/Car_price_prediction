"""Input validation, EUR formatting, and inference wrappers for the Phase 09 Streamlit app."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cardekho.app_data import LoadedComparisonArtifact
from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.currency import (
    CURRENCY_CONFIG,
    convert_eur_to_inr,
    convert_inr_to_eur,
    format_eur,
    format_eur_compact,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)

APPROVED_PREDICTOR_COLUMNS: tuple[str, ...] = DOMAIN_FEATURE_COLUMNS

VALID_SEAT_COUNTS: tuple[int, ...] = (2, 4, 5, 6, 7, 8, 9)

AGE_BAND_MDAPE_REFERENCE: tuple[dict[str, Any], ...] = (
    {
        "age_band": "0-2 yrs",
        "min_age": 0,
        "max_age": 2,
        "test_mae_inr": 92_666.00,
        "test_mdape_pct": 6.97,
        "oof_val_mdape_pct": 7.20,
    },
    {
        "age_band": "3-5 yrs",
        "min_age": 3,
        "max_age": 5,
        "test_mae_inr": 81_669.34,
        "test_mdape_pct": 7.58,
        "oof_val_mdape_pct": 7.80,
    },
    {
        "age_band": "6-10 yrs",
        "min_age": 6,
        "max_age": 10,
        "test_mae_inr": 101_215.65,
        "test_mdape_pct": 12.12,
        "oof_val_mdape_pct": 11.70,
    },
    {
        "age_band": "11+ yrs",
        "min_age": 11,
        "max_age": 999,
        "test_mae_inr": 74_555.67,
        "test_mdape_pct": 16.47,
        "oof_val_mdape_pct": 16.80,
    },
)


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome from validating live-prediction form inputs."""

    is_valid: bool
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    cleaned_inputs: dict[str, Any] = field(default_factory=dict)
    cleaned_df: pd.DataFrame | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Verified single-vehicle prediction response produced by the frozen model.

    Internal model predictions and asking-price deviation checks remain in INR, while
    ``predicted_price_eur``, ``formatted_price_eur``, ``formatted_compact_eur``, and
    ``asking_price_eur`` expose single-step ECB EUR presentation values.
    """

    predicted_price_inr: float
    predicted_price_eur: float
    formatted_price_eur: str
    formatted_compact_eur: str
    input_summary: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    age_band_context: dict[str, Any] | None = None
    asking_price_inr: float | None = None
    asking_price_eur: float | None = None
    pct_deviation: float | None = None
    pricing_signal_label: str | None = None
    exchange_rate_inr_per_eur: float = CURRENCY_CONFIG.inr_per_eur


def get_models_for_brand(
    brand: str,
    reference_schema: Mapping[str, Any],
) -> list[str]:
    """Return sorted valid models observed for ``brand`` in the non-test reference schema."""
    brand_map = reference_schema.get("brand_to_models", {})
    models = brand_map.get(brand, [])
    return [str(m) for m in models]


def resolve_brand_model_selection(
    brand: str,
    current_model: str | None,
    reference_schema: Mapping[str, Any],
) -> tuple[str, bool, str | None]:
    """Ensure ``current_model`` is valid for ``brand``, resetting cleanly if incompatible."""
    valid_models = get_models_for_brand(brand, reference_schema)
    if not valid_models:
        return (
            "",
            current_model not in (None, ""),
            f"No reference models found for brand '{brand}'.",
        )

    if current_model in valid_models:
        return str(current_model), False, None

    default_model = valid_models[0]
    if current_model:
        note = (
            f"Model '{current_model}' is not associated with '{brand}'; "
            f"reset selection to '{default_model}'."
        )
        return default_model, True, note
    return default_model, True, None


def get_age_band_context(vehicle_age: int | float) -> dict[str, Any]:
    """Return documented Phase 07/08 reference error context with EUR boundary conversion."""
    age_val = float(vehicle_age)
    selected = AGE_BAND_MDAPE_REFERENCE[-1]
    for band in AGE_BAND_MDAPE_REFERENCE:
        if band["min_age"] <= age_val <= band["max_age"]:
            selected = band
            break
    ctx = dict(selected)
    test_mae_eur = convert_inr_to_eur(float(ctx["test_mae_inr"]))
    ctx["test_mae_eur"] = test_mae_eur
    ctx["formatted_test_mae_eur"] = format_eur(test_mae_eur, decimals=2)
    return ctx


def _parse_finite_float(raw_value: Any, field_name: str) -> float:
    """Convert raw numeric input into a finite float or raise ValueError."""
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"'{field_name}' is required and must be a finite number.")
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            raise ValueError(f"'{field_name}' cannot be blank.")
        raw_value = stripped
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be numeric, got {raw_value!r}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"'{field_name}' must be finite (not NaN or Inf).")
    return numeric


def validate_vehicle_inputs(
    payload: Mapping[str, Any],
    reference_schema: Mapping[str, Any] | None = None,
    *,
    allow_unlisted_combination: bool = False,
) -> ValidationResult:
    """Validate all 11 predictor fields before passing a single-row DataFrame to the model."""
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    missing_keys = [col for col in APPROVED_PREDICTOR_COLUMNS if col not in payload]
    if missing_keys:
        return ValidationResult(
            is_valid=False,
            errors=(f"Missing required predictor field(s): {', '.join(missing_keys)}",),
        )

    # Categorical strings
    for cat_col in ("brand", "model", "seller_type", "fuel_type", "transmission_type"):
        raw_cat = payload.get(cat_col)
        if raw_cat is None or not str(raw_cat).strip():
            errors.append(f"'{cat_col}' is required and cannot be empty.")
        else:
            cleaned[cat_col] = str(raw_cat).strip()

    if reference_schema is not None and "brand" in cleaned and "model" in cleaned:
        valid_brands = set(reference_schema.get("brands", []))
        brand_models = reference_schema.get("brand_to_models", {})
        if valid_brands and cleaned["brand"] not in valid_brands:
            if allow_unlisted_combination:
                warnings.append(
                    f"Brand '{cleaned['brand']}' was not present in the training+validation "
                    "reference schema; one-hot encoding will treat it as unseen."
                )
            else:
                errors.append(f"Unsupported brand selection: '{cleaned['brand']}'.")
        elif cleaned["brand"] in brand_models:
            allowed_models = set(brand_models[cleaned["brand"]])
            if cleaned["model"] not in allowed_models:
                msg = (
                    f"Model '{cleaned['model']}' does not belong to brand "
                    f"'{cleaned['brand']}' in the reference dataset."
                )
                if allow_unlisted_combination:
                    warnings.append(msg)
                else:
                    errors.append(msg)

        cat_opts = reference_schema.get("categorical_options", {})
        for cat_col in ("seller_type", "fuel_type", "transmission_type"):
            opts = cat_opts.get(cat_col, [])
            if opts and cleaned[cat_col] not in opts:
                errors.append(
                    f"Invalid '{cat_col}' value '{cleaned[cat_col]}'. Allowed: {', '.join(opts)}."
                )

    if cleaned.get("fuel_type") == "Electric":
        warnings.append(
            "Dataset caveat (DQ-06): only 4 listings in the CarDekho dataset are labeled "
            "'Electric' (all 2,494 cc Toyota Camry hybrids), so purely battery-electric "
            "valuations are not reliably represented."
        )

    # Numeric rules
    numeric_specs: tuple[tuple[str, bool, bool], ...] = (
        # (column, allow_zero, integer_only)
        ("vehicle_age", True, True),
        ("km_driven", True, True),
        ("mileage", False, False),
        ("engine", False, True),
        ("max_power", False, False),
        ("seats", False, True),
    )

    numeric_bounds = (
        reference_schema.get("numeric_bounds", {}) if reference_schema is not None else {}
    )

    for num_col, allow_zero, integer_only in numeric_specs:
        try:
            val = _parse_finite_float(payload.get(num_col), num_col)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        if allow_zero:
            if val < 0:
                errors.append(f"'{num_col}' must be non-negative (>= 0), got {val:g}.")
                continue
        else:
            if val <= 0:
                errors.append(f"'{num_col}' must be strictly positive (> 0), got {val:g}.")
                continue

        if integer_only:
            if abs(val - round(val)) > 1e-6:
                errors.append(f"'{num_col}' must be a whole integer, got {val:g}.")
                continue
            val = int(round(val))

        if num_col == "seats":
            cat_seats = (
                reference_schema.get("categorical_options", {}).get(
                    "seats", list(VALID_SEAT_COUNTS)
                )
                if reference_schema is not None
                else list(VALID_SEAT_COUNTS)
            )
            allowed_seats = cat_seats
            if int(val) not in [int(s) for s in allowed_seats]:
                errors.append(
                    f"'seats' must be one of {sorted(int(s) for s in allowed_seats)}, got {val}."
                )
                continue

        # Domain / training-range sanity checks
        if num_col == "vehicle_age" and val > 40:
            errors.append(f"'vehicle_age' ({val} years) exceeds the realistic 0-40 year range.")
            continue
        if num_col == "km_driven" and val > 5_000_000:
            errors.append(
                f"'km_driven' ({val:,} km) exceeds the 5,000,000 km realistic upper limit."
            )
            continue
        if num_col == "mileage" and (val < 1.0 or val > 60.0):
            errors.append(
                f"'mileage' ({val:.2f}) falls outside the realistic 1.0-60.0 km/l (or km/kg) bound."
            )
            continue
        if num_col == "engine" and (val < 500 or val > 8000):
            errors.append(
                f"'engine' ({val} cc) falls outside the realistic 500-8,000 cc displacement range."
            )
            continue
        if num_col == "max_power" and (val < 20.0 or val > 1000.0):
            errors.append(
                f"'max_power' ({val:.1f} BHP) falls outside the realistic 20-1,000 BHP range."
            )
            continue

        # Soft warnings for unusual combinations or values outside core training distribution
        bounds = numeric_bounds.get(num_col, {})
        if bounds:
            obs_min = bounds.get("min")
            obs_max = bounds.get("max")
            p01 = bounds.get("p01")
            p99 = bounds.get("p99")
            if obs_min is not None and val < float(obs_min):
                warnings.append(
                    f"'{num_col}' ({val:g}) is below the observed minimum ({obs_min:g}) in "
                    "non-test training+validation data; prediction relies on extrapolation."
                )
            elif obs_max is not None and val > float(obs_max):
                warnings.append(
                    f"'{num_col}' ({val:g}) is above the observed maximum ({obs_max:g}) in "
                    "non-test training+validation data; prediction relies on extrapolation."
                )
            elif p01 is not None and p99 is not None and (val < float(p01) or val > float(p99)):
                warnings.append(
                    f"'{num_col}' ({val:g}) lies outside the central 1st-99th percentile "
                    f"training range ({p01:g}-{p99:g})."
                )

        cleaned[num_col] = val

    if (
        "vehicle_age" in cleaned
        and "km_driven" in cleaned
        and cleaned["vehicle_age"] == 0
        and cleaned["km_driven"] > 10_000
    ):
        warnings.append(
            "Age 0 with >10,000 km driven is an unusual combination (flagged as DQ-04 in EDA)."
        )

    if errors:
        return ValidationResult(
            is_valid=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
            cleaned_inputs=cleaned,
            cleaned_df=None,
        )

    ordered_row = {col: cleaned[col] for col in APPROVED_PREDICTOR_COLUMNS}
    input_df = pd.DataFrame([ordered_row])
    return ValidationResult(
        is_valid=True,
        errors=(),
        warnings=tuple(warnings),
        cleaned_inputs=ordered_row,
        cleaned_df=input_df,
    )


def compute_asking_price_signal(
    predicted_price_inr: float,
    asking_price_inr: float | None,
) -> tuple[float | None, str | None]:
    """Compute Phase 08 percentage deviation ``(asking - pred) / pred * 100`` and ±15% label."""
    if asking_price_inr is None:
        return None, None
    ask = float(asking_price_inr)
    pred = float(predicted_price_inr)
    if not math.isfinite(ask) or ask <= 0:
        raise ValueError(f"Asking price must be finite and positive, got {asking_price_inr!r}.")
    if not math.isfinite(pred) or pred <= 0:
        raise ValueError(f"Predicted price must be finite and positive, got {pred!r}.")

    pct_dev = ((ask - pred) / pred) * 100.0
    if pct_dev < -15.0:
        label = "below_reference"
    elif pct_dev > 15.0:
        label = "above_reference"
    else:
        label = "near_reference"
    return float(pct_dev), label


def predict_vehicle_price(
    model: Any,
    input_df: pd.DataFrame,
    *,
    warnings: Sequence[str] = (),
    asking_price_inr: float | None = None,
    asking_price_eur: float | None = None,
) -> PredictionResult:
    """Invoke ``model.predict`` internally in INR and convert outputs once to EUR for display."""
    if not isinstance(input_df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame for prediction, got {type(input_df).__name__}.")
    if len(input_df) != 1:
        raise ValueError(f"Live prediction expects exactly 1 row, got {len(input_df)} rows.")
    if list(input_df.columns) != list(APPROVED_PREDICTOR_COLUMNS):
        raise ValueError(
            "Input DataFrame columns do not match the 11 approved predictors: "
            f"{list(input_df.columns)} != {list(APPROVED_PREDICTOR_COLUMNS)}"
        )
    if asking_price_inr is not None and asking_price_eur is not None:
        raise ValueError("Provide either asking_price_inr or asking_price_eur, not both.")

    raw_preds = np.asarray(model.predict(input_df), dtype=np.float64)
    if raw_preds.shape != (1,):
        raise ValueError(f"Expected 1 scalar prediction, got shape {raw_preds.shape}.")
    pred_price_inr = float(raw_preds[0])
    if not math.isfinite(pred_price_inr):
        raise ValueError(f"Model produced non-finite prediction: {pred_price_inr!r}.")
    if pred_price_inr <= 0.0:
        raise ValueError(f"Model produced non-positive prediction: {pred_price_inr!r} INR.")

    row_dict = {col: input_df.iloc[0][col] for col in APPROVED_PREDICTOR_COLUMNS}
    for int_col in ("vehicle_age", "km_driven", "engine", "seats"):
        row_dict[int_col] = int(row_dict[int_col])
    for float_col in ("mileage", "max_power"):
        row_dict[float_col] = float(row_dict[float_col])

    resolved_asking_inr: float | None = None
    resolved_asking_eur: float | None = None
    if asking_price_eur is not None:
        resolved_asking_eur = float(asking_price_eur)
        resolved_asking_inr = convert_eur_to_inr(resolved_asking_eur)
    elif asking_price_inr is not None:
        resolved_asking_inr = float(asking_price_inr)
        resolved_asking_eur = convert_inr_to_eur(resolved_asking_inr)

    pct_dev, signal_label = compute_asking_price_signal(pred_price_inr, resolved_asking_inr)
    pred_price_eur = convert_inr_to_eur(pred_price_inr)

    return PredictionResult(
        predicted_price_inr=pred_price_inr,
        predicted_price_eur=pred_price_eur,
        formatted_price_eur=format_eur(pred_price_eur, decimals=0),
        formatted_compact_eur=format_eur_compact(pred_price_eur),
        input_summary=row_dict,
        warnings=tuple(warnings),
        age_band_context=get_age_band_context(row_dict["vehicle_age"]),
        asking_price_inr=resolved_asking_inr,
        asking_price_eur=resolved_asking_eur,
        pct_deviation=pct_dev,
        pricing_signal_label=signal_label,
        exchange_rate_inr_per_eur=CURRENCY_CONFIG.inr_per_eur,
    )


@dataclass(frozen=True)
class Top4ComparisonEntry:
    """Single row in the Chapter 10 Top 4 live comparison result."""

    model_key: str
    model_name: str
    display_name: str
    experiment_id: str
    preprocessing_mode: str
    target_transform: str
    model_status: str
    explanation: str
    is_final_selected: bool
    is_available: bool
    predicted_price_inr: float | None = None
    predicted_price_eur: float | None = None
    formatted_price_eur: str = "Unavailable"
    abs_diff_eur: float | None = None
    pct_diff_vs_xgb: float | None = None
    unavailable_reason: str | None = None
    requirements_note: str | None = None
    training_scope: str | None = None
    artifact_origin: str | None = None
    artifact_sha256: str | None = None


@dataclass(frozen=True)
class Top4ComparisonResult:
    """Aggregate Top 4 live comparison result anchored to the locked XGBoost forecast."""

    entries: tuple[Top4ComparisonEntry, ...]
    xgb_predicted_price_eur: float
    available_count: int
    unavailable_count: int
    comparison_notes: tuple[str, ...] = ()


def build_input_df_from_summary(input_summary: Mapping[str, Any]) -> pd.DataFrame:
    """Reconstruct a canonical 1-row DataFrame matching ``APPROVED_PREDICTOR_COLUMNS``."""
    missing = [col for col in APPROVED_PREDICTOR_COLUMNS if col not in input_summary]
    if missing:
        raise ValueError(f"Input summary missing required column(s): {missing}")
    ordered_row = {col: input_summary[col] for col in APPROVED_PREDICTOR_COLUMNS}
    for cat_col in ("brand", "model", "seller_type", "fuel_type", "transmission_type"):
        ordered_row[cat_col] = str(ordered_row[cat_col])
    for int_col in ("vehicle_age", "km_driven", "engine", "seats"):
        ordered_row[int_col] = int(ordered_row[int_col])
    for float_col in ("mileage", "max_power"):
        ordered_row[float_col] = float(ordered_row[float_col])
    return pd.DataFrame([ordered_row], columns=list(APPROVED_PREDICTOR_COLUMNS))


def compare_top4_models(
    xgb_result: PredictionResult,
    input_df: pd.DataFrame,
    comparison_registry: Sequence[LoadedComparisonArtifact],
) -> Top4ComparisonResult:
    """Compare live predictions across validated Top 4 artifacts without altering XGBoost.

    Any family without a validated serialized artifact is flagged explicitly as
    ``Unavailable`` rather than approximated from benchmark metrics or XGBoost outputs.
    """
    if not isinstance(input_df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame for comparison, got {type(input_df).__name__}.")
    if len(input_df) != 1:
        raise ValueError(f"Top 4 comparison expects exactly 1 row, got {len(input_df)} rows.")
    if list(input_df.columns) != list(APPROVED_PREDICTOR_COLUMNS):
        raise ValueError(
            "Input DataFrame columns do not match the 11 approved predictors: "
            f"{list(input_df.columns)} != {list(APPROVED_PREDICTOR_COLUMNS)}"
        )

    xgb_eur = float(xgb_result.predicted_price_eur)
    xgb_inr = float(xgb_result.predicted_price_inr)
    if not math.isfinite(xgb_eur) or xgb_eur <= 0.0:
        raise ValueError(f"Locked XGBoost EUR prediction must be positive and finite: {xgb_eur!r}")

    entries: list[Top4ComparisonEntry] = []
    available_count = 0
    unavailable_count = 0

    for item in comparison_registry:
        spec = item.spec
        meta = item.metadata if isinstance(item.metadata, Mapping) else {}
        raw_scope = meta.get("training_scope")
        training_scope = (
            str(raw_scope).strip()
            if raw_scope is not None and str(raw_scope).strip()
            else "Unspecified"
        )
        artifact_origin = str(meta.get("artifact_origin") or "") or None
        artifact_sha256 = item.artifact_sha256 or (str(meta.get("artifact_sha256") or "") or None)

        if spec.is_final_selected:
            entries.append(
                Top4ComparisonEntry(
                    model_key=spec.model_key,
                    model_name=spec.model_name,
                    display_name=spec.display_name,
                    experiment_id=spec.experiment_id,
                    preprocessing_mode=spec.preprocessing_mode,
                    target_transform=spec.target_transform,
                    model_status=spec.model_status,
                    explanation=spec.explanation,
                    is_final_selected=True,
                    is_available=True,
                    predicted_price_inr=xgb_inr,
                    predicted_price_eur=xgb_eur,
                    formatted_price_eur=xgb_result.formatted_price_eur,
                    abs_diff_eur=0.0,
                    pct_diff_vs_xgb=0.0,
                    unavailable_reason=None,
                    requirements_note=spec.requirements_note,
                    training_scope=training_scope,
                    artifact_origin=artifact_origin or "frozen_phase07_final_model",
                    artifact_sha256=artifact_sha256,
                )
            )
            available_count += 1
            continue

        if not item.is_available or item.estimator is None:
            entries.append(
                Top4ComparisonEntry(
                    model_key=spec.model_key,
                    model_name=spec.model_name,
                    display_name=spec.display_name,
                    experiment_id=spec.experiment_id,
                    preprocessing_mode=spec.preprocessing_mode,
                    target_transform=spec.target_transform,
                    model_status=spec.model_status,
                    explanation=spec.explanation,
                    is_final_selected=False,
                    is_available=False,
                    formatted_price_eur="Unavailable",
                    unavailable_reason=(
                        item.unavailable_reason
                        or f"Validated artifact missing at {spec.default_rel_path.as_posix()}."
                    ),
                    requirements_note=spec.requirements_note,
                    training_scope=training_scope,
                    artifact_origin=artifact_origin,
                    artifact_sha256=artifact_sha256,
                )
            )
            unavailable_count += 1
            continue

        try:
            raw_preds = np.asarray(item.estimator.predict(input_df), dtype=np.float64)
            if raw_preds.shape != (1,):
                raise ValueError(f"Expected 1 scalar prediction, got shape {raw_preds.shape}.")
            pred_inr = float(raw_preds[0])
            if not math.isfinite(pred_inr) or pred_inr <= 0.0:
                raise ValueError(f"Benchmark model produced invalid INR forecast: {pred_inr!r}.")
            pred_eur = convert_inr_to_eur(pred_inr)
            abs_diff_eur = float(pred_eur - xgb_eur)
            pct_diff_vs_xgb = float(((pred_eur - xgb_eur) / xgb_eur) * 100.0)
            entries.append(
                Top4ComparisonEntry(
                    model_key=spec.model_key,
                    model_name=spec.model_name,
                    display_name=spec.display_name,
                    experiment_id=spec.experiment_id,
                    preprocessing_mode=spec.preprocessing_mode,
                    target_transform=spec.target_transform,
                    model_status=spec.model_status,
                    explanation=spec.explanation,
                    is_final_selected=False,
                    is_available=True,
                    predicted_price_inr=pred_inr,
                    predicted_price_eur=pred_eur,
                    formatted_price_eur=format_eur(pred_eur, decimals=0),
                    abs_diff_eur=abs_diff_eur,
                    pct_diff_vs_xgb=pct_diff_vs_xgb,
                    unavailable_reason=None,
                    requirements_note=spec.requirements_note,
                    training_scope=training_scope,
                    artifact_origin=artifact_origin,
                    artifact_sha256=artifact_sha256,
                )
            )
            available_count += 1
        except Exception as exc:  # noqa: BLE001
            entries.append(
                Top4ComparisonEntry(
                    model_key=spec.model_key,
                    model_name=spec.model_name,
                    display_name=spec.display_name,
                    experiment_id=spec.experiment_id,
                    preprocessing_mode=spec.preprocessing_mode,
                    target_transform=spec.target_transform,
                    model_status=spec.model_status,
                    explanation=spec.explanation,
                    is_final_selected=False,
                    is_available=False,
                    formatted_price_eur="Unavailable",
                    unavailable_reason=f"Benchmark inference failed safely: {exc}",
                    requirements_note=spec.requirements_note,
                    training_scope=training_scope,
                    artifact_origin=artifact_origin,
                    artifact_sha256=artifact_sha256,
                )
            )
            unavailable_count += 1

    notes = (
        "All available predictions run in native INR space through each model's exact validated "
        "preprocessing and log1p/expm1 inverse transform, then convert once to EUR "
        f"({CURRENCY_CONFIG.rate_label}).",
        "Provenance boundary: XGBoost (P07-TUNED-XGB-T012) uses the frozen Phase 07 final model, "
        "whereas SVR, Random Forest, and CatBoost are newly refitted comparison artifacts (not "
        "recovered original Phase 06/07 objects) fitted strictly on train.csv + validation.csv "
        "(12,957 rows) without accessing test.csv.",
        "Historical Phase 06/07 validation metrics in Chapters 06–07 and reports/ remain preserved "
        "unchanged from their original train.csv-only (10,670-row) evaluations.",
        "Forecast differences reflect inductive bias: sequential residual gradient boosting "
        "(XGBoost & CatBoost), smooth RBF kernel interpolation in scaled space (SVR), "
        "and variance-reducing bootstrap tree averaging (Random Forest).",
    )
    return Top4ComparisonResult(
        entries=tuple(entries),
        xgb_predicted_price_eur=xgb_eur,
        available_count=available_count,
        unavailable_count=unavailable_count,
        comparison_notes=notes,
    )


__all__ = [
    "AGE_BAND_MDAPE_REFERENCE",
    "APPROVED_PREDICTOR_COLUMNS",
    "CURRENCY_CONFIG",
    "PredictionResult",
    "Top4ComparisonEntry",
    "Top4ComparisonResult",
    "VALID_SEAT_COUNTS",
    "ValidationResult",
    "build_input_df_from_summary",
    "compare_top4_models",
    "compute_asking_price_signal",
    "convert_eur_to_inr",
    "convert_inr_to_eur",
    "format_eur",
    "format_eur_compact",
    "format_inr_as_eur",
    "format_inr_as_eur_compact",
    "get_age_band_context",
    "get_models_for_brand",
    "predict_vehicle_price",
    "resolve_brand_model_selection",
    "validate_vehicle_inputs",
]
