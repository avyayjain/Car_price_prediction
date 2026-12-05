"""General filesystem and serialization utilities for the cardekho package."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Return the repository root directory resolved relative to this module."""
    return Path(__file__).resolve().parents[2]


def ensure_directory(path: Path) -> Path:
    """Create a directory (including parents) if it does not already exist.

    Args:
        path: Directory path to ensure.

    Returns:
        The resolved directory path.
    """
    resolved = path.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary with explicit validation.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML mapping.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or does not parse into a mapping.
    """
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path for YAML loading, got: {path}")

    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)

    if content is None:
        raise ValueError(f"YAML file is empty: {path}")
    if not isinstance(content, dict):
        raise ValueError(f"YAML root must be a mapping, got {type(content).__name__}: {path}")

    return content


def save_json(data: dict[str, Any], path: Path, indent: int = 2) -> Path:
    """Serialize a dictionary to a JSON file, creating parent directories as needed.

    Args:
        data: JSON-serializable dictionary.
        path: Destination JSON file path.
        indent: Indentation spaces for pretty-printing.

    Returns:
        Path to the saved JSON file.
    """
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, ensure_ascii=False)
    logger.debug("Saved JSON file to %s", path)
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON dictionary.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        ValueError: If the JSON root is not a mapping.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        content = json.load(handle)

    if not isinstance(content, dict):
        raise ValueError(f"JSON root must be a mapping, got {type(content).__name__}: {path}")

    return content


def dataframe_to_markdown(
    df: Any,
    *,
    floatfmt: str | None = None,
) -> str:
    """Render a pandas DataFrame as a GitHub-flavored markdown table without tabulate."""
    from numbers import Integral, Real

    if df.empty:
        return "_No records._"
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, Real) and not isinstance(val, bool | Integral):
                fval = float(val)
                if fval != fval:  # NaN check
                    cells.append("NaN")
                elif floatfmt is not None:
                    cells.append(format(fval, floatfmt))
                elif abs(fval) >= 100:
                    cells.append(f"{fval:,.2f}")
                else:
                    cells.append(f"{fval:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
