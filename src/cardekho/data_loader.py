"""Dataset loading and saving utilities for the cardekho package."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cardekho.logging_config import get_logger
from cardekho.utils import ensure_directory
from cardekho.validation import validate_dataframe_non_empty

logger = get_logger(__name__)


def load_csv_data(file_path: Path | str, **read_csv_kwargs: object) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame with explicit validation.

    Args:
        file_path: Path to the CSV file.
        **read_csv_kwargs: Optional keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        Loaded non-empty ``pd.DataFrame``.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If ``file_path`` is not a file or loads an empty DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a CSV file path, got: {path}")

    df = pd.read_csv(path, **read_csv_kwargs)
    validate_dataframe_non_empty(df, name=path.name)
    logger.info("Loaded CSV '%s' with shape=%s.", path.name, df.shape)
    return df


def save_dataframe(
    df: pd.DataFrame,
    file_path: Path | str,
    index: bool = False,
) -> Path:
    """Save a non-empty DataFrame to CSV, creating parent directories if needed.

    Args:
        df: DataFrame to persist.
        file_path: Destination CSV file path.
        index: Whether to write the DataFrame index.

    Returns:
        Resolved path to the written CSV file.
    """
    validate_dataframe_non_empty(df, name="output_dataframe")
    path = Path(file_path)
    ensure_directory(path.parent)
    df.to_csv(path, index=index)
    logger.info("Saved DataFrame with shape=%s to %s.", df.shape, path)
    return path.resolve()
