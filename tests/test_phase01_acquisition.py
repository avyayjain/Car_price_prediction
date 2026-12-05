"""Phase 01 verification tests for configuration, documentation, and raw dataset integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cardekho.config import load_config
from cardekho.data_loader import load_csv_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RAW_FILENAME = "cardekho_dataset.csv"
EXPECTED_RAW_SIZE_BYTES = 1_359_890
EXPECTED_RAW_SHA256 = "72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0"
EXPECTED_COLUMNS = [
    "Unnamed: 0",
    "car_name",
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
    "selling_price",
]


@pytest.mark.setup
def test_phase01_deliverables_exist() -> None:
    """Verify that all Phase 01 notebooks, docs, and reports exist."""
    expected_files = [
        "notebooks/01_Business_Understanding.ipynb",
        "notebooks/02_Dataset_Acquisition_and_Initial_Inspection.ipynb",
        "docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md",
        "docs/DATA_DICTIONARY.md",
        "reports/dataset_source.md",
        "reports/dataset_suitability_report.md",
    ]
    for relative_path in expected_files:
        assert (PROJECT_ROOT / relative_path).is_file(), f"Missing Phase 01 file: {relative_path}"


@pytest.mark.setup
def test_phase01_config_references_raw_dataset() -> None:
    """Verify centralized config points to the acquired raw dataset filename."""
    cfg = load_config(project_root=PROJECT_ROOT)
    assert cfg.data.raw_filename == EXPECTED_RAW_FILENAME
    assert (
        cfg.data.raw_file_path == (PROJECT_ROOT / "data" / "raw" / EXPECTED_RAW_FILENAME).resolve()
    )


@pytest.mark.setup
def test_phase01_raw_dataset_integrity_and_schema() -> None:
    """Verify raw CSV size, SHA-256 checksum, shape, and column names without modifying it."""
    cfg = load_config(project_root=PROJECT_ROOT)
    raw_path = cfg.data.raw_file_path
    assert raw_path is not None and raw_path.is_file(), (
        f"Expected raw dataset at {raw_path}; acquire Phase 01 dataset first."
    )

    assert raw_path.stat().st_size == EXPECTED_RAW_SIZE_BYTES
    actual_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert actual_sha256 == EXPECTED_RAW_SHA256

    df = load_csv_data(raw_path)
    assert df.shape == (15411, 14)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert int(df.isna().sum().sum()) == 0
