"""Centralized logging configuration for the cardekho package."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _resolve_log_level(level: str | int | None) -> int:
    """Convert a string or integer log level into a Python logging level constant."""
    if isinstance(level, int):
        return level

    raw_level = level or os.getenv("CARDEKHO_LOG_LEVEL", "INFO")
    normalized = str(raw_level).strip().upper()
    numeric_level = logging.getLevelName(normalized)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {raw_level!r}")
    return numeric_level


def setup_logging(
    level: str | int | None = None,
    log_file: Path | None = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
    logger_name: str = "cardekho",
) -> logging.Logger:
    """Configure console and optional file logging for the application.

    Args:
        level: Log level name (e.g., 'INFO', 'DEBUG') or integer constant.
        log_file: Optional file path to write logs to.
        log_format: Logging formatter string.
        date_format: Datetime format string for log timestamps.
        logger_name: Root package logger name.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    resolved_level = _resolve_log_level(level)
    logger = logging.getLogger(logger_name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate emissions on repeated setup calls.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=log_format, datefmt=date_format)

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.debug("Logging initialized (level=%s, log_file=%s)", resolved_level, log_file)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``cardekho`` namespace.

    Args:
        name: Module or component name (typically ``__name__``).

    Returns:
        A ``logging.Logger`` instance.
    """
    if name == "cardekho" or name.startswith("cardekho."):
        return logging.getLogger(name)
    return logging.getLogger(f"cardekho.{name}")
