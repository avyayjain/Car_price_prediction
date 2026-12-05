"""Validation helpers for configurations, DataFrames, and split parameters."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from cardekho.logging_config import get_logger

logger = get_logger(__name__)


def validate_dataframe_non_empty(df: pd.DataFrame, name: str = "dataframe") -> None:
    """Verify that the given object is a non-empty pandas DataFrame.

    Args:
        df: DataFrame to validate.
        name: Descriptive label for error messages.

    Raises:
        TypeError: If ``df`` is not a ``pd.DataFrame``.
        ValueError: If ``df`` has zero rows or zero columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame for {name}, got {type(df).__name__}.")
    if df.empty or df.shape[1] == 0:
        raise ValueError(f"{name} must not be empty (got shape={df.shape}).")


def validate_required_columns(df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    """Verify that a DataFrame contains all required columns.

    Args:
        df: DataFrame to validate.
        required_columns: Column names expected to be present.

    Raises:
        ValueError: If any required column is missing.
    """
    validate_dataframe_non_empty(df)
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_split_proportions(
    train_size: float,
    val_size: float,
    test_size: float,
    tolerance: float = 1e-6,
) -> None:
    """Verify that train, validation, and test proportions are strictly positive and sum to 1.0.

    Args:
        train_size: Training split fraction.
        val_size: Validation split fraction.
        test_size: Test split fraction.
        tolerance: Floating-point tolerance for sum comparison.

    Raises:
        ValueError: If any split proportion is non-positive or the sum is not 1.0.
    """
    proportions = (
        ("train_size", train_size),
        ("val_size", val_size),
        ("test_size", test_size),
    )
    for label, value in proportions:
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"{label} must be numeric, got {type(value).__name__}.")
        if not (0.0 < float(value) < 1.0):
            raise ValueError(f"{label} must be strictly between 0 and 1, got {value}.")

    total = float(train_size) + float(val_size) + float(test_size)
    if not math.isclose(total, 1.0, abs_tol=tolerance):
        raise ValueError(
            "Split proportions must sum to 1.0 "
            f"(got {train_size} + {val_size} + {test_size} = {total})."
        )


def validate_target_series(series: pd.Series, name: str = "selling_price") -> None:
    """Verify that a regression target series is non-empty, numeric, and finite.

    Args:
        series: Target series to validate.
        name: Descriptive target name.

    Raises:
        TypeError: If ``series`` is not a ``pd.Series`` or is non-numeric.
        ValueError: If ``series`` is empty or contains NaN/infinite values.
    """
    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pandas Series for {name}, got {type(series).__name__}.")
    if series.empty:
        raise ValueError(f"Target series '{name}' must not be empty.")
    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(f"Target series '{name}' must be numeric, got dtype {series.dtype}.")
    if series.isna().any():
        missing_count = int(series.isna().sum())
        raise ValueError(f"Target series '{name}' contains {missing_count} missing values.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError(f"Target series '{name}' contains non-finite values.")
    logger.debug("Validated target series '%s' with %d finite numeric rows.", name, len(series))
