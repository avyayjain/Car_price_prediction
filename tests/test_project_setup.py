"""Phase 00 tests verifying directory structure, package setup, configuration, and logging."""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

import cardekho
from cardekho.config import AppConfig, load_config
from cardekho.data_loader import load_csv_data, save_dataframe
from cardekho.logging_config import get_logger, setup_logging
from cardekho.utils import ensure_directory, get_project_root, load_json, save_json
from cardekho.validation import (
    validate_dataframe_non_empty,
    validate_required_columns,
    validate_split_proportions,
    validate_target_series,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.setup
def test_required_directory_structure_exists() -> None:
    """Verify that all directories mandated by the specification exist."""
    expected_dirs = [
        "data/raw",
        "data/interim",
        "data/processed",
        "notebooks",
        "src/cardekho",
        "app",
        "models",
        "reports/figures",
        "reports/tables",
        "tests",
        "configs",
        "docs",
    ]
    for relative_dir in expected_dirs:
        target = PROJECT_ROOT / relative_dir
        assert target.is_dir(), f"Missing required directory: {relative_dir}"


@pytest.mark.setup
def test_required_setup_and_doc_files_exist() -> None:
    """Verify that all required configuration, dependency, and documentation files exist."""
    expected_files = [
        ".env.example",
        ".gitignore",
        ".pre-commit-config.yaml",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "Makefile",
        "README.md",
        "LICENSE",
        "configs/config.yaml",
        "docs/MASTER_DEVELOPMENT_SPEC.md",
        "docs/PROJECT_PLAN.md",
        "docs/METHODOLOGY.md",
        "docs/PROJECT_STATUS.md",
        "docs/DEVELOPMENT_LOG.md",
        "docs/DECISIONS.md",
        "docs/DATA_DICTIONARY.md",
        "docs/USER_GUIDE.md",
    ]
    for relative_file in expected_files:
        target = PROJECT_ROOT / relative_file
        assert target.is_file(), f"Missing required file: {relative_file}"


@pytest.mark.setup
def test_cardekho_package_importable_from_src() -> None:
    """Verify that cardekho resolves cleanly from src/cardekho."""
    package_path = Path(cardekho.__file__).resolve()
    expected_src = (PROJECT_ROOT / "src" / "cardekho" / "__init__.py").resolve()
    assert package_path == expected_src
    assert cardekho.__version__ == "0.1.0"
    assert sys.version_info[:2] == (3, 10)


@pytest.mark.setup
@pytest.mark.parametrize(
    "module_name",
    [
        "pandas",
        "numpy",
        "scipy",
        "sklearn",
        "matplotlib",
        "seaborn",
        "plotly",
        "statsmodels",
        "xgboost",
        "catboost",
        "shap",
        "optuna",
        "streamlit",
        "joblib",
        "yaml",
        "dotenv",
    ],
)
def test_runtime_dependencies_importable(module_name: str) -> None:
    """Verify that all required runtime dependencies import cleanly."""
    module = importlib.import_module(module_name)
    assert module is not None


@pytest.mark.setup
def test_load_config_defaults() -> None:
    """Verify centralized YAML configuration loads and validates expected Phase 00 values."""
    cfg = load_config(project_root=PROJECT_ROOT)
    assert isinstance(cfg, AppConfig)
    assert cfg.project.package_name == "cardekho"
    assert cfg.project.random_seed == 42
    assert cfg.data.target_column == "selling_price"
    assert cfg.split.train_size == pytest.approx(0.70)
    assert cfg.split.val_size == pytest.approx(0.15)
    assert cfg.split.test_size == pytest.approx(0.15)
    assert cfg.split.random_state == 42
    assert cfg.cross_validation.n_splits == 5
    assert cfg.cross_validation.shuffle is True
    assert cfg.data.raw_dir == (PROJECT_ROOT / "data" / "raw").resolve()
    assert cfg.artifacts.models_dir == (PROJECT_ROOT / "models").resolve()


@pytest.mark.setup
def test_load_config_from_outside_repo_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_config resolves repository-root paths regardless of working directory."""
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.project_root == PROJECT_ROOT.resolve()
    assert cfg.config_path == (PROJECT_ROOT / "configs" / "config.yaml").resolve()
    assert cfg.data.raw_dir == (PROJECT_ROOT / "data" / "raw").resolve()


@pytest.mark.setup
def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    """Verify load_config raises FileNotFoundError for missing config files."""
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "missing.yaml", project_root=PROJECT_ROOT)


@pytest.mark.setup
def test_validate_split_proportions_rejects_invalid_sum() -> None:
    """Verify split proportion validation fails when proportions do not sum to 1.0."""
    validate_split_proportions(0.70, 0.15, 0.15)
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_split_proportions(0.70, 0.20, 0.20)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        validate_split_proportions(0.0, 0.5, 0.5)


@pytest.mark.setup
def test_logging_setup_emits_to_file_and_stream(tmp_path: Path) -> None:
    """Verify centralized logging creates the log file and writes formatted messages."""
    log_path = tmp_path / "logs" / "test_cardekho.log"
    logger = setup_logging(level="DEBUG", log_file=log_path, logger_name="cardekho.test")
    child = get_logger("cardekho.test.child")
    child.info("Phase 00 logging check")

    for handler in list(logger.handlers):
        handler.flush()
        if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)

    assert log_path.is_file()
    content = log_path.read_text(encoding="utf-8")
    assert "Phase 00 logging check" in content
    assert "INFO" in content


@pytest.mark.setup
def test_data_loader_and_validation_with_synthetic_csv(tmp_path: Path) -> None:
    """Verify CSV roundtrip and DataFrame validation helpers without touching real data."""
    sample_df = pd.DataFrame({"feature_a": [1, 2, 3], "selling_price": [100000, 200000, 300000]})
    csv_path = save_dataframe(sample_df, tmp_path / "nested" / "sample.csv")
    loaded = load_csv_data(csv_path)

    pd.testing.assert_frame_equal(loaded, sample_df)
    validate_dataframe_non_empty(loaded)
    validate_required_columns(loaded, ["feature_a", "selling_price"])
    validate_target_series(loaded["selling_price"])

    with pytest.raises(FileNotFoundError):
        load_csv_data(tmp_path / "does_not_exist.csv")
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_required_columns(loaded, ["nonexistent_col"])


@pytest.mark.setup
def test_utils_helpers_roundtrip(tmp_path: Path) -> None:
    """Verify directory creation, root resolution, and JSON roundtrip utilities."""
    assert get_project_root() == PROJECT_ROOT.resolve()
    target_dir = ensure_directory(tmp_path / "a" / "b")
    assert target_dir.is_dir()

    payload = {"phase": "00", "status": "ok"}
    json_path = save_json(payload, tmp_path / "meta" / "check.json")
    assert load_json(json_path) == payload
