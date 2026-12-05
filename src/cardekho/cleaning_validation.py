"""Post-cleaning validation checks for Phase 03 cleaned CarDekho datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cardekho.cleaning_rules import (
    BRAND_CANONICAL_MAP,
    CLEANED_OUTPUT_COLUMNS,
    DOMAIN_COLUMNS,
    DQ_FLAG_COLUMNS,
    FLOAT_DOMAIN_COLUMNS,
    INTEGER_DOMAIN_COLUMNS,
    RAW_INDEX_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
)
from cardekho.logging_config import get_logger
from cardekho.validation import validate_dataframe_non_empty

logger = get_logger(__name__)


def validate_cleaned_dataset(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    *,
    expect_deduplicated: bool = True,
) -> dict[str, Any]:
    """Validate structural, statistical, and invariant guarantees on the cleaned DataFrame.

    Args:
        raw_df: Original (pre-cleaning) DataFrame snapshot.
        cleaned_df: Output DataFrame produced by ``clean_cardekho_dataframe``.
        expect_deduplicated: When ``True``, requires zero duplicate candidate rows across
            domain columns. Set ``False`` when validating duplicate-retained sensitivity runs.

    Returns:
        Summary dictionary of verified post-cleaning invariants.

    Raises:
        ValueError: If any schema, missingness, duplicate, range, or preservation check fails.
    """
    validate_dataframe_non_empty(raw_df, name="raw_df")
    validate_dataframe_non_empty(cleaned_df, name="cleaned_df")

    for dropped_col in (RAW_INDEX_COLUMN, REDUNDANT_NAME_COLUMN):
        if dropped_col in cleaned_df.columns:
            raise ValueError(f"Post-cleaning validation failed: '{dropped_col}' still present.")

    if list(cleaned_df.columns) != list(CLEANED_OUTPUT_COLUMNS):
        raise ValueError(
            "Post-cleaning schema mismatch: "
            f"expected {list(CLEANED_OUTPUT_COLUMNS)}, got {list(cleaned_df.columns)}."
        )

    for col in INTEGER_DOMAIN_COLUMNS:
        if not pd.api.types.is_integer_dtype(cleaned_df[col]):
            raise ValueError(f"Expected integer dtype for '{col}', got {cleaned_df[col].dtype}.")
        if cleaned_df[col].isna().any():
            raise ValueError(f"Column '{col}' contains unexpected NaN values after cleaning.")
        if (cleaned_df[col] < 0).any():
            raise ValueError(f"Column '{col}' contains negative values after cleaning.")

    if (cleaned_df[TARGET_COLUMN] <= 0).any():
        raise ValueError(f"Target '{TARGET_COLUMN}' must remain strictly > 0 INR.")

    for col in (*FLOAT_DOMAIN_COLUMNS, "seats"):
        if not pd.api.types.is_numeric_dtype(cleaned_df[col]):
            raise ValueError(f"Expected numeric dtype for '{col}', got {cleaned_df[col].dtype}.")
        non_null = cleaned_df[col].dropna().to_numpy(dtype=float)
        if not np.isfinite(non_null).all():
            raise ValueError(f"Column '{col}' contains infinite values after cleaning.")
        if (non_null < 0).any():
            raise ValueError(f"Column '{col}' contains negative values after cleaning.")

    for col in CLEANED_OUTPUT_COLUMNS:
        if col != "seats" and cleaned_df[col].isna().any():
            raise ValueError(
                f"Unexpected missing values in '{col}': {int(cleaned_df[col].isna().sum())}."
            )

    for flag_col in DQ_FLAG_COLUMNS:
        if not pd.api.types.is_bool_dtype(cleaned_df[flag_col]):
            raise ValueError(
                f"Expected boolean dtype for '{flag_col}', got {cleaned_df[flag_col].dtype}."
            )

    if int((cleaned_df["seats"] == 0).sum()) != 0:
        raise ValueError("Post-cleaning validation failed: `seats == 0` values still present.")

    remaining_unnormalized_brands = set(cleaned_df["brand"].unique()).intersection(
        set(BRAND_CANONICAL_MAP.keys())
    )
    if remaining_unnormalized_brands:
        raise ValueError(
            f"Unnormalized brand labels still present: {sorted(remaining_unnormalized_brands)}."
        )

    remaining_duplicates = int(cleaned_df.duplicated(subset=list(DOMAIN_COLUMNS)).sum())
    if expect_deduplicated and remaining_duplicates != 0:
        raise ValueError(
            f"Post-cleaning validation failed: {remaining_duplicates} domain duplicate rows remain."
        )
    if not expect_deduplicated and len(cleaned_df) != len(raw_df):
        raise ValueError(
            f"Duplicate-retaining validation failed: expected {len(raw_df)} rows, "
            f"got {len(cleaned_df)}."
        )

    if len(cleaned_df) > len(raw_df):
        raise ValueError(
            f"Cleaned row count ({len(cleaned_df)}) exceeds raw row count ({len(raw_df)})."
        )

    raw_km_price_pairs = set(
        zip(
            pd.to_numeric(raw_df["km_driven"], errors="coerce").astype("int64"),
            pd.to_numeric(raw_df[TARGET_COLUMN], errors="coerce").astype("int64"),
            strict=True,
        )
    )
    cleaned_km_price_pairs = set(
        zip(cleaned_df["km_driven"], cleaned_df[TARGET_COLUMN], strict=True)
    )
    if not cleaned_km_price_pairs.issubset(raw_km_price_pairs):
        raise ValueError(
            "Target/odometer preservation check failed: altered `(km_driven, selling_price)` pairs."
        )

    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "cleaned_rows": int(len(cleaned_df)),
        "cleaned_cols": int(cleaned_df.shape[1]),
        "rows_removed": int(len(raw_df) - len(cleaned_df)),
        "seats_nan_count": int(cleaned_df["seats"].isna().sum()),
        "total_non_seat_missing": 0,
        "remaining_domain_duplicates": remaining_duplicates,
        "unique_brands": int(cleaned_df["brand"].nunique()),
        "unique_models": int(cleaned_df["model"].nunique()),
        "target_preserved_inr": True,
        "validation_passed": True,
    }
    logger.info(
        "Post-cleaning validation passed: %d -> %d rows, %d cols, %d intentional seats NaNs.",
        summary["raw_rows"],
        summary["cleaned_rows"],
        summary["cleaned_cols"],
        summary["seats_nan_count"],
    )
    return summary
