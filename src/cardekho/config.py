"""Centralized configuration loading and validation for the cardekho package."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from cardekho.logging_config import get_logger
from cardekho.utils import get_project_root, load_yaml
from cardekho.validation import validate_split_proportions

logger = get_logger(__name__)

DEFAULT_CONFIG_RELATIVE_PATH = Path("configs") / "config.yaml"


@dataclass(frozen=True)
class ProjectSettings:
    """Top-level project identity and reproducibility settings."""

    name: str
    package_name: str
    version: str
    random_seed: int


@dataclass(frozen=True)
class DataSettings:
    """Data directory and target column settings."""

    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    raw_filename: str | None
    target_column: str

    @property
    def raw_file_path(self) -> Path | None:
        """Return full path to the raw dataset file when configured."""
        if not self.raw_filename:
            return None
        return self.raw_dir / self.raw_filename


@dataclass(frozen=True)
class SplitSettings:
    """Train/validation/test split configuration."""

    train_size: float
    val_size: float
    test_size: float
    random_state: int
    stratify_by_price_quantile: bool
    n_price_quantiles: int


@dataclass(frozen=True)
class CrossValidationSettings:
    """Cross-validation strategy settings."""

    n_splits: int
    shuffle: bool
    random_state: int


@dataclass(frozen=True)
class ExperimentSettings:
    """Experiment tracking and evaluation configuration."""

    log_path: Path
    primary_metric: str
    metrics: tuple[str, ...]
    target_transforms: tuple[str, ...]


@dataclass(frozen=True)
class ArtifactSettings:
    """Paths for generated models, reports, figures, and tables."""

    models_dir: Path
    reports_dir: Path
    figures_dir: Path
    tables_dir: Path
    final_model_path: Path
    model_metadata_path: Path


@dataclass(frozen=True)
class LoggingSettings:
    """Centralized logging settings."""

    level: str
    log_dir: Path
    log_file: Path
    format: str
    date_format: str


@dataclass(frozen=True)
class AppConfig:
    """Validated application configuration container."""

    project_root: Path
    config_path: Path
    project: ProjectSettings
    data: DataSettings
    split: SplitSettings
    cross_validation: CrossValidationSettings
    experiments: ExperimentSettings
    artifacts: ArtifactSettings
    logging: LoggingSettings


def _resolve_path(project_root: Path, configured_path: str) -> Path:
    """Resolve a path relative to project_root unless already absolute."""
    candidate = Path(configured_path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def _require_section(raw_config: dict[str, Any], section: str) -> dict[str, Any]:
    """Extract a required mapping section from raw YAML configuration."""
    value = raw_config.get(section)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid configuration section: '{section}'.")
    return value


def load_config(
    config_path: Path | str | None = None,
    project_root: Path | None = None,
    load_env: bool = True,
) -> AppConfig:
    """Load and validate project configuration from YAML and optional ``.env``.

    Args:
        config_path: Optional path to YAML config file. Defaults to
            ``CARDEKHO_CONFIG_PATH`` env var or ``configs/config.yaml``.
        project_root: Optional project root override. Defaults to repository root.
        load_env: Whether to load ``.env`` variables before resolving configuration.

    Returns:
        Validated ``AppConfig`` instance.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
        ValueError: If required sections or constraints fail validation.
    """
    resolved_root = (project_root or get_project_root()).resolve()
    if load_env:
        env_path = resolved_root / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    env_config_path = os.getenv("CARDEKHO_CONFIG_PATH")
    raw_target = (
        config_path
        if config_path is not None
        else (env_config_path or DEFAULT_CONFIG_RELATIVE_PATH)
    )
    resolved_config_path = _resolve_path(resolved_root, str(raw_target))

    raw = load_yaml(resolved_config_path)

    project_raw = _require_section(raw, "project")
    data_raw = _require_section(raw, "data")
    split_raw = _require_section(raw, "split")
    cv_raw = _require_section(raw, "cross_validation")
    exp_raw = _require_section(raw, "experiments")
    artifacts_raw = _require_section(raw, "artifacts")
    logging_raw = _require_section(raw, "logging")

    train_size = float(split_raw["train_size"])
    val_size = float(split_raw["val_size"])
    test_size = float(split_raw["test_size"])
    validate_split_proportions(train_size, val_size, test_size)

    n_splits = int(cv_raw["n_splits"])
    if n_splits < 2:
        raise ValueError(f"cross_validation.n_splits must be >= 2, got {n_splits}.")

    n_price_quantiles = int(split_raw.get("n_price_quantiles", 10))
    if n_price_quantiles < 2:
        raise ValueError(f"split.n_price_quantiles must be >= 2, got {n_price_quantiles}.")

    config = AppConfig(
        project_root=resolved_root,
        config_path=resolved_config_path,
        project=ProjectSettings(
            name=str(project_raw["name"]),
            package_name=str(project_raw["package_name"]),
            version=str(project_raw["version"]),
            random_seed=int(project_raw["random_seed"]),
        ),
        data=DataSettings(
            raw_dir=_resolve_path(resolved_root, str(data_raw["raw_dir"])),
            interim_dir=_resolve_path(resolved_root, str(data_raw["interim_dir"])),
            processed_dir=_resolve_path(resolved_root, str(data_raw["processed_dir"])),
            raw_filename=str(data_raw["raw_filename"]) if data_raw.get("raw_filename") else None,
            target_column=str(data_raw["target_column"]),
        ),
        split=SplitSettings(
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_state=int(split_raw["random_state"]),
            stratify_by_price_quantile=bool(split_raw.get("stratify_by_price_quantile", True)),
            n_price_quantiles=n_price_quantiles,
        ),
        cross_validation=CrossValidationSettings(
            n_splits=n_splits,
            shuffle=bool(cv_raw.get("shuffle", True)),
            random_state=int(cv_raw["random_state"]),
        ),
        experiments=ExperimentSettings(
            log_path=_resolve_path(resolved_root, str(exp_raw["log_path"])),
            primary_metric=str(exp_raw["primary_metric"]),
            metrics=tuple(str(m) for m in exp_raw["metrics"]),
            target_transforms=tuple(str(t) for t in exp_raw["target_transforms"]),
        ),
        artifacts=ArtifactSettings(
            models_dir=_resolve_path(resolved_root, str(artifacts_raw["models_dir"])),
            reports_dir=_resolve_path(resolved_root, str(artifacts_raw["reports_dir"])),
            figures_dir=_resolve_path(resolved_root, str(artifacts_raw["figures_dir"])),
            tables_dir=_resolve_path(resolved_root, str(artifacts_raw["tables_dir"])),
            final_model_path=_resolve_path(resolved_root, str(artifacts_raw["final_model_path"])),
            model_metadata_path=_resolve_path(
                resolved_root, str(artifacts_raw["model_metadata_path"])
            ),
        ),
        logging=LoggingSettings(
            level=os.getenv("CARDEKHO_LOG_LEVEL", str(logging_raw.get("level", "INFO"))),
            log_dir=_resolve_path(resolved_root, str(logging_raw["log_dir"])),
            log_file=_resolve_path(resolved_root, str(logging_raw["log_file"])),
            format=str(logging_raw["format"]),
            date_format=str(logging_raw["date_format"]),
        ),
    )

    logger.debug("Loaded configuration from %s", resolved_config_path)
    return config
