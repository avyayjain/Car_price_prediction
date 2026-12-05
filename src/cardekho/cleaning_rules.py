"""Deterministic, pure data-cleaning rules for the CarDekho dataset (Phase 03)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardekho.logging_config import get_logger
from cardekho.validation import validate_dataframe_non_empty, validate_required_columns

logger = get_logger(__name__)

EXPECTED_RAW_SHA256 = "72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0"
RAW_INDEX_COLUMN = "Unnamed: 0"
REDUNDANT_NAME_COLUMN = "car_name"
TARGET_COLUMN = "selling_price"

DOMAIN_FEATURE_COLUMNS: tuple[str, ...] = (
    "brand",
    "model",
    "vehicle_age",
    "km_driven",
    "seller_type",
    "fuel_type",
    "transmission_type",
    "mileage",
    "engine",
    "max_power",
    "seats",
)

DOMAIN_COLUMNS: tuple[str, ...] = (*DOMAIN_FEATURE_COLUMNS, TARGET_COLUMN)

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    RAW_INDEX_COLUMN,
    REDUNDANT_NAME_COLUMN,
    *DOMAIN_COLUMNS,
)

INTEGER_DOMAIN_COLUMNS: tuple[str, ...] = (
    "vehicle_age",
    "km_driven",
    "engine",
    TARGET_COLUMN,
)

FLOAT_DOMAIN_COLUMNS: tuple[str, ...] = (
    "mileage",
    "max_power",
)

NUMERIC_DOMAIN_COLUMNS: tuple[str, ...] = (
    *INTEGER_DOMAIN_COLUMNS,
    *FLOAT_DOMAIN_COLUMNS,
    "seats",
)

CATEGORICAL_DOMAIN_COLUMNS: tuple[str, ...] = (
    "brand",
    "model",
    "seller_type",
    "fuel_type",
    "transmission_type",
)

DQ_FLAG_COLUMNS: tuple[str, ...] = (
    "dq_flag_age_zero_high_km",
    "dq_flag_km_gt_500k",
    "dq_flag_km_eq_selling_price",
    "dq_flag_km_extreme_1m",
    "dq_flag_electric_review",
)

CLEANED_OUTPUT_COLUMNS: tuple[str, ...] = (*DOMAIN_COLUMNS, *DQ_FLAG_COLUMNS)

BRAND_CANONICAL_MAP: dict[str, str] = {
    "ISUZU": "Isuzu",
    "isuzu": "Isuzu",
}

AGE_ZERO_HIGH_KM_THRESHOLD = 10_000
KM_GT_500K_THRESHOLD = 500_000
KM_EXTREME_1M_THRESHOLD = 1_000_000


def compute_file_sha256(file_path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum for a file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_raw_dataset_integrity(
    file_path: Path | str,
    expected_sha256: str = EXPECTED_RAW_SHA256,
) -> str:
    """Verify that the raw dataset file exists and matches the expected SHA-256 digest."""
    actual_sha256 = compute_file_sha256(file_path)
    expected_normalized = expected_sha256.strip().lower()
    if actual_sha256 != expected_normalized:
        raise ValueError(
            "Raw dataset SHA-256 mismatch: "
            f"expected {expected_normalized}, got {actual_sha256} for {file_path}."
        )
    logger.info("Verified raw dataset SHA-256 for %s: %s", file_path, actual_sha256)
    return actual_sha256


def validate_input_schema(df: pd.DataFrame, *, strict_raw_schema: bool = False) -> None:
    """Validate that input DataFrame contains required domain (and optionally raw) columns."""
    validate_dataframe_non_empty(df, name="cardekho_dataframe")
    required = EXPECTED_RAW_COLUMNS if strict_raw_schema else DOMAIN_COLUMNS
    validate_required_columns(df, required)


def normalize_text_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Strip leading/trailing whitespace and turn empty strings into NaN on text columns."""
    result = df.copy(deep=True)
    stripped_cells = 0
    empty_to_nan_cells = 0

    for col in result.columns:
        if pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col]):
            series = result[col]
            non_null_mask = series.notna()
            if not non_null_mask.any():
                continue

            raw_values = series.loc[non_null_mask].astype(str)
            stripped_values = raw_values.str.strip()
            stripped_cells += int((stripped_values != raw_values).sum())

            empty_mask = stripped_values == ""
            empty_to_nan_cells += int(empty_mask.sum())

            cleaned_values: pd.Series = stripped_values.mask(empty_mask, other=np.nan)
            result.loc[non_null_mask, col] = cleaned_values

    stats = {
        "stripped_cells": stripped_cells,
        "empty_to_nan_cells": empty_to_nan_cells,
    }
    return result, stats


def _coerce_finite_numeric_series(
    series: pd.Series,
    col_name: str,
    *,
    allow_nan: bool,
    require_integer: bool,
    strictly_positive: bool,
) -> pd.Series:
    """Coerce a column to numeric, checking finiteness, non-negativity, and integrality."""
    numeric = pd.to_numeric(series, errors="coerce")

    unparseable_mask = series.notna() & numeric.isna()
    if unparseable_mask.any():
        bad_examples = series.loc[unparseable_mask].head(5).tolist()
        raise ValueError(f"Column '{col_name}' contains non-numeric values: {bad_examples}.")

    non_null_vals = numeric.dropna().to_numpy(dtype=float)
    if not np.isfinite(non_null_vals).all():
        raise ValueError(f"Column '{col_name}' contains infinite values.")

    if not allow_nan and numeric.isna().any():
        missing_count = int(numeric.isna().sum())
        raise ValueError(f"Column '{col_name}' contains {missing_count} missing or empty values.")

    if (non_null_vals < 0).any():
        min_val = float(non_null_vals.min())
        raise ValueError(f"Column '{col_name}' contains negative value(s): min={min_val}.")

    if strictly_positive and (non_null_vals <= 0).any():
        min_val = float(non_null_vals.min())
        raise ValueError(
            f"Target column '{col_name}' must be strictly positive (> 0), got min={min_val}."
        )

    if require_integer:
        if not np.equal(np.mod(non_null_vals, 1.0), 0.0).all():
            raise ValueError(f"Integer column '{col_name}' contains fractional values.")
        return numeric.astype("int64")

    if col_name == "seats" and not numeric.isna().any():
        if np.equal(np.mod(non_null_vals, 1.0), 0.0).all():
            return numeric.astype("int64")

    return numeric.astype("float64")


def validate_and_coerce_numeric_columns(
    df: pd.DataFrame,
    *,
    allow_seats_nan: bool = True,
) -> pd.DataFrame:
    """Validate finiteness, non-negativity, target positivity, and dtypes for numeric columns."""
    result = df.copy(deep=True)

    for col in INTEGER_DOMAIN_COLUMNS:
        result[col] = _coerce_finite_numeric_series(
            result[col],
            col,
            allow_nan=False,
            require_integer=True,
            strictly_positive=(col == TARGET_COLUMN),
        )

    for col in FLOAT_DOMAIN_COLUMNS:
        result[col] = _coerce_finite_numeric_series(
            result[col],
            col,
            allow_nan=False,
            require_integer=False,
            strictly_positive=False,
        )

    result["seats"] = _coerce_finite_numeric_series(
        result["seats"],
        "seats",
        allow_nan=allow_seats_nan,
        require_integer=False,
        strictly_positive=False,
    )

    if RAW_INDEX_COLUMN in result.columns:
        result[RAW_INDEX_COLUMN] = _coerce_finite_numeric_series(
            result[RAW_INDEX_COLUMN],
            RAW_INDEX_COLUMN,
            allow_nan=False,
            require_integer=True,
            strictly_positive=False,
        )

    for cat_col in CATEGORICAL_DOMAIN_COLUMNS:
        if result[cat_col].isna().any():
            missing_count = int(result[cat_col].isna().sum())
            raise ValueError(
                f"Categorical column '{cat_col}' contains {missing_count} missing/empty values."
            )

    return result


def audit_and_drop_index_column(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and drop exported CSV index column `Unnamed: 0` (DQ-01) if present."""
    result = df.copy(deep=True)
    if RAW_INDEX_COLUMN not in result.columns:
        return result, {"present": False, "dropped": False}

    idx_series = result[RAW_INDEX_COLUMN]
    min_val = int(idx_series.min())
    max_val = int(idx_series.max())
    nunique = int(idx_series.nunique())
    skipped_ids = int((max_val - min_val + 1) - nunique)

    result = result.drop(columns=[RAW_INDEX_COLUMN])
    stats = {
        "present": True,
        "dropped": True,
        "row_count": int(len(idx_series)),
        "unique_count": nunique,
        "min_id": min_val,
        "max_id": max_val,
        "skipped_id_count": skipped_ids,
    }
    logger.info(
        "DQ-01: Audited and dropped '%s' (min=%d, max=%d, skipped_ids=%d).",
        RAW_INDEX_COLUMN,
        min_val,
        max_val,
        skipped_ids,
    )
    return result, stats


def verify_and_drop_redundant_car_name(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify `car_name == brand + ' ' + model` and drop redundant `car_name` (DQ-07)."""
    result = df.copy(deep=True)
    if REDUNDANT_NAME_COLUMN not in result.columns:
        return result, {"present": False, "dropped": False, "mismatch_count": 0}

    expected_car_name = result["brand"].astype(str) + " " + result["model"].astype(str)
    mismatch_mask = result[REDUNDANT_NAME_COLUMN].astype(str) != expected_car_name
    mismatch_count = int(mismatch_mask.sum())
    if mismatch_count > 0:
        sample = result.loc[mismatch_mask, [REDUNDANT_NAME_COLUMN, "brand", "model"]].head(5)
        raise ValueError(
            f"DQ-07 verification failed: {mismatch_count} rows where "
            f"'{REDUNDANT_NAME_COLUMN}' != brand + ' ' + model. Sample:\n{sample}"
        )

    unique_car_names = int(result[REDUNDANT_NAME_COLUMN].nunique())
    result = result.drop(columns=[REDUNDANT_NAME_COLUMN])
    stats = {
        "present": True,
        "dropped": True,
        "verified_exact_matches": int(len(result)),
        "mismatch_count": 0,
        "raw_unique_car_name_count": unique_car_names,
    }
    logger.info(
        "DQ-07: Verified '%s' == brand + ' ' + model on %d/%d rows and dropped it.",
        REDUNDANT_NAME_COLUMN,
        len(result),
        len(result),
    )
    return result, stats


def normalize_categorical_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply non-destructive canonical mapping (e.g., `ISUZU` -> `Isuzu`) and return audit table."""
    result = df.copy(deep=True)
    mapping_rows: list[dict[str, Any]] = []

    raw_brand = result["brand"].astype(str)
    canonical_brand = raw_brand.replace(BRAND_CANONICAL_MAP)
    result["brand"] = canonical_brand

    brand_pairs = (
        pd.DataFrame({"raw_value": raw_brand, "canonical_value": canonical_brand})
        .value_counts(sort=False)
        .reset_index(name="row_count")
        .sort_values(["canonical_value", "raw_value"])
    )
    for row in brand_pairs.itertuples(index=False):
        changed = bool(row.raw_value != row.canonical_value)
        mapping_rows.append(
            {
                "column_name": "brand",
                "raw_value": row.raw_value,
                "canonical_value": row.canonical_value,
                "row_count": int(row.row_count),
                "changed": changed,
                "rule_note": (
                    "DQ-07 case canonicalization (ISUZU -> Isuzu)"
                    if changed
                    else "Preserved canonical brand label"
                ),
            }
        )

    for cat_col in ("seller_type", "fuel_type", "transmission_type"):
        counts = result[cat_col].astype(str).value_counts().sort_index()
        for val, count in counts.items():
            note = (
                "Preserved raw 'Electric' label; flagged via dq_flag_electric_review (DQ-06)"
                if (cat_col == "fuel_type" and val == "Electric")
                else f"Preserved canonical {cat_col} label"
            )
            mapping_rows.append(
                {
                    "column_name": cat_col,
                    "raw_value": val,
                    "canonical_value": val,
                    "row_count": int(count),
                    "changed": False,
                    "rule_note": note,
                }
            )

    model_counts = result["model"].astype(str).value_counts().sort_index()
    for val, count in model_counts.items():
        mapping_rows.append(
            {
                "column_name": "model",
                "raw_value": val,
                "canonical_value": val,
                "row_count": int(count),
                "changed": False,
                "rule_note": "Preserved model string (no collision after brand canonicalization)",
            }
        )

    mapping_df = pd.DataFrame(mapping_rows)
    changed_rows = int(mapping_df.loc[mapping_df["changed"], "row_count"].sum())
    logger.info(
        "DQ-07: Canonicalized brand labels (%d rows updated; %d unique brands remaining).",
        changed_rows,
        result["brand"].nunique(),
    )
    return result, mapping_df


def deduplicate_candidate_records(
    df: pd.DataFrame,
    *,
    original_unnamed_0: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deterministically deduplicate across domain columns (DQ-02) with `keep='first'`."""
    result = df.copy(deep=True)
    subset_cols = list(DOMAIN_COLUMNS)

    dup_all_mask = result.duplicated(subset=subset_cols, keep=False)
    dup_drop_mask = result.duplicated(subset=subset_cols, keep="first")

    if dup_all_mask.any():
        audit_source = result.loc[dup_all_mask, subset_cols].copy()
        audit_source["original_row_position"] = audit_source.index.to_numpy()
        if original_unnamed_0 is not None:
            audit_source["original_unnamed_0"] = original_unnamed_0.loc[dup_all_mask].to_numpy()
        else:
            audit_source["original_unnamed_0"] = pd.NA
        audit_source["action"] = np.where(
            dup_drop_mask.loc[dup_all_mask],
            "dropped_duplicate",
            "retained_first",
        )
        group_ids = audit_source.groupby(subset_cols, sort=False).ngroup() + 1
        audit_source["duplicate_group_id"] = group_ids
        group_sizes = audit_source.groupby("duplicate_group_id")["action"].transform("size")
        audit_source["group_size"] = group_sizes

        ordered_cols = [
            "duplicate_group_id",
            "group_size",
            "action",
            "original_row_position",
            "original_unnamed_0",
            *subset_cols,
        ]
        duplicate_audit_df = (
            audit_source[ordered_cols]
            .sort_values(["duplicate_group_id", "original_row_position"])
            .reset_index(drop=True)
        )
        n_groups = int(duplicate_audit_df["duplicate_group_id"].nunique())
    else:
        duplicate_audit_df = pd.DataFrame(
            columns=[
                "duplicate_group_id",
                "group_size",
                "action",
                "original_row_position",
                "original_unnamed_0",
                *subset_cols,
            ]
        )
        n_groups = 0

    rows_before = int(len(result))
    dropped_rows = int(dup_drop_mask.sum())
    deduped = result.loc[~dup_drop_mask].copy().reset_index(drop=True)
    rows_after = int(len(deduped))

    stats = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "dropped_duplicate_rows": dropped_rows,
        "rows_in_duplicate_groups": int(dup_all_mask.sum()),
        "duplicate_group_count": n_groups,
    }
    logger.info(
        "DQ-02: Deduplicated domain records (%d -> %d rows; dropped %d across %d groups).",
        rows_before,
        rows_after,
        dropped_rows,
        n_groups,
    )
    return deduped, duplicate_audit_df, stats


def clean_impossible_seats(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert physically impossible `seats == 0` values to `NaN` without imputation (DQ-03)."""
    result = df.copy(deep=True)
    zero_mask = result["seats"] == 0
    zero_count = int(zero_mask.sum())

    if zero_count > 0:
        result["seats"] = result["seats"].astype("float64")
        result.loc[zero_mask, "seats"] = np.nan

    total_nan_after = int(result["seats"].isna().sum())
    stats = {
        "zero_seats_converted_to_nan": zero_count,
        "total_seats_nan": total_nan_after,
    }
    logger.info(
        "DQ-03: Converted %d `seats == 0` record(s) to NaN (total NaN in seats: %d).",
        zero_count,
        total_nan_after,
    )
    return result, stats


def flag_vehicle_age_anomalies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retain `vehicle_age == 0` rows and flag suspicious high-km zero-age listings (DQ-04)."""
    result = df.copy(deep=True)
    age_zero_mask = result["vehicle_age"] == 0
    suspicious_mask = age_zero_mask & (result["km_driven"] > AGE_ZERO_HIGH_KM_THRESHOLD)
    result["dq_flag_age_zero_high_km"] = suspicious_mask.astype(bool)

    stats = {
        "vehicle_age_zero_count": int(age_zero_mask.sum()),
        "age_zero_high_km_flagged": int(suspicious_mask.sum()),
    }
    logger.info(
        "DQ-04: Retained %d `vehicle_age == 0` row(s); flagged %d with km_driven > %d.",
        stats["vehicle_age_zero_count"],
        stats["age_zero_high_km_flagged"],
        AGE_ZERO_HIGH_KM_THRESHOLD,
    )
    return result, stats


def flag_odometer_anomalies(
    df: pd.DataFrame,
    *,
    original_unnamed_0: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Preserve raw `km_driven` values and generate explicit anomaly flags + audit table (DQ-05)."""
    result = df.copy(deep=True)

    gt_500k = result["km_driven"] > KM_GT_500K_THRESHOLD
    eq_price = result["km_driven"] == result[TARGET_COLUMN]
    ge_1m = result["km_driven"] >= KM_EXTREME_1M_THRESHOLD

    result["dq_flag_km_gt_500k"] = gt_500k.astype(bool)
    result["dq_flag_km_eq_selling_price"] = eq_price.astype(bool)
    result["dq_flag_km_extreme_1m"] = ge_1m.astype(bool)

    age_zero_high_km = (
        result["dq_flag_age_zero_high_km"]
        if "dq_flag_age_zero_high_km" in result.columns
        else pd.Series(False, index=result.index)
    )
    any_anomaly = gt_500k | eq_price | ge_1m | age_zero_high_km

    if any_anomaly.any():
        audit = result.loc[any_anomaly].copy()
        audit["cleaned_row_position"] = audit.index.to_numpy()
        if original_unnamed_0 is not None:
            audit["original_unnamed_0"] = original_unnamed_0.loc[any_anomaly].to_numpy()
        else:
            audit["original_unnamed_0"] = pd.NA

        audit["implied_km_per_year"] = np.round(
            audit["km_driven"].astype(float) / np.maximum(audit["vehicle_age"].astype(float), 1.0),
            2,
        )

        reasons: list[str] = []
        for idx in audit.index:
            row_reasons: list[str] = []
            if bool(gt_500k.loc[idx]):
                row_reasons.append(f"km_driven>{KM_GT_500K_THRESHOLD}")
            if bool(ge_1m.loc[idx]):
                row_reasons.append(f"km_driven>={KM_EXTREME_1M_THRESHOLD}")
            if bool(eq_price.loc[idx]):
                row_reasons.append("km_driven==selling_price")
            if bool(age_zero_high_km.loc[idx]):
                row_reasons.append(f"vehicle_age==0_and_km>{AGE_ZERO_HIGH_KM_THRESHOLD}")
            reasons.append(";".join(row_reasons))

        audit["anomaly_reasons"] = reasons
        audit_cols = [
            "cleaned_row_position",
            "original_unnamed_0",
            "brand",
            "model",
            "vehicle_age",
            "km_driven",
            "selling_price",
            "implied_km_per_year",
            "seller_type",
            "fuel_type",
            "anomaly_reasons",
        ]
        odometer_audit_df = (
            audit[audit_cols]
            .sort_values(["km_driven", "selling_price"], ascending=[False, False])
            .reset_index(drop=True)
        )
    else:
        odometer_audit_df = pd.DataFrame(
            columns=[
                "cleaned_row_position",
                "original_unnamed_0",
                "brand",
                "model",
                "vehicle_age",
                "km_driven",
                "selling_price",
                "implied_km_per_year",
                "seller_type",
                "fuel_type",
                "anomaly_reasons",
            ]
        )

    stats = {
        "km_gt_500k_count": int(gt_500k.sum()),
        "km_eq_selling_price_count": int(eq_price.sum()),
        "km_extreme_1m_count": int(ge_1m.sum()),
        "km_overlap_gt_500k_and_eq_price": int((gt_500k & eq_price).sum()),
        "total_odometer_audit_rows": int(len(odometer_audit_df)),
    }
    logger.info(
        "DQ-05: Flagged %d km>500k, %d km==selling_price, %d km>=1M (%d unique audit rows).",
        stats["km_gt_500k_count"],
        stats["km_eq_selling_price_count"],
        stats["km_extreme_1m_count"],
        stats["total_odometer_audit_rows"],
    )
    return result, odometer_audit_df, stats


def flag_electric_powertrain_review(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preserve raw `fuel_type == 'Electric'` values and attach explicit review flag (DQ-06)."""
    result = df.copy(deep=True)
    electric_mask = result["fuel_type"] == "Electric"
    result["dq_flag_electric_review"] = electric_mask.astype(bool)

    stats = {"electric_review_count": int(electric_mask.sum())}
    logger.info(
        "DQ-06: Preserved raw `fuel_type == 'Electric'` (%d row(s)) with review flag.",
        stats["electric_review_count"],
    )
    return result, stats
