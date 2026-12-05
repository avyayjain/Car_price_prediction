"""Unit, edge-case, and integration tests for Phase 03 data cleaning (cardekho.cleaning)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cardekho.cleaning import (
    clean_cardekho_dataframe,
    clean_cardekho_with_audit,
    run_cleaning_pipeline,
)
from cardekho.cleaning_rules import (
    CLEANED_COLUMN_ROLES,
    CLEANED_OUTPUT_COLUMNS,
    DIAGNOSTIC_FLAG_METADATA,
    DIAGNOSTIC_ONLY_COLUMNS,
    DOMAIN_COLUMNS,
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    EXPECTED_RAW_SHA256,
    TARGET_DERIVED_DIAGNOSTIC_FLAGS,
    assert_no_diagnostic_or_target_leakage,
    compute_file_sha256,
    extract_model_predictors,
    get_model_predictor_columns,
    verify_raw_dataset_integrity,
)
from cardekho.cleaning_validation import validate_cleaned_dataset
from cardekho.config import load_config


def _make_synthetic_raw_df() -> pd.DataFrame:
    """Build a small synthetic raw CarDekho-like DataFrame covering DQ-01..DQ-07 edge cases."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 3, 7, 10, 14, 18, 25, 30, 41, 45],
            "car_name": [
                "Maruti Swift",
                "Maruti Swift",  # Exact domain duplicate of row 0
                "ISUZU MUX",  # Case mismatch -> Isuzu
                "Isuzu MUX",  # Becomes duplicate of row 2 after ISUZU -> Isuzu
                "Honda City",  # seats == 0
                "Mahindra KUV",  # vehicle_age == 0 and km_driven > 10_000
                "  BMW   5  ",  # Wait: test whitespace normalization separately; keep exact here
                "Mercedes-AMG C43",  # Hyphen/acronym preservation + km > 500k & >= 1M
                "Toyota Camry",  # Electric review flag
                "Maruti Baleno",  # km_driven == selling_price
            ],
            "brand": [
                "Maruti",
                "Maruti",
                "ISUZU",
                "Isuzu",
                "Honda",
                "Mahindra",
                "BMW",
                "Mercedes-AMG",
                "Toyota",
                "Maruti",
            ],
            "model": [
                "Swift",
                "Swift",
                "MUX",
                "MUX",
                "City",
                "KUV",
                "5",
                "C43",
                "Camry",
                "Baleno",
            ],
            "vehicle_age": [4, 4, 3, 3, 18, 0, 0, 5, 4, 5],
            "km_driven": [
                40_000,
                40_000,
                50_000,
                50_000,
                45_000,
                30_000,
                2_000,
                1_200_000,
                35_000,
                479_000,
            ],
            "seller_type": [
                "Dealer",
                "Dealer",
                "Dealer",
                "Dealer",
                "Individual",
                "Individual",
                "Dealer",
                "Dealer",
                "Dealer",
                "Dealer",
            ],
            "fuel_type": [
                "Petrol",
                "Petrol",
                "Diesel",
                "Diesel",
                "Petrol",
                "Petrol",
                "Diesel",
                "Petrol",
                "Electric",
                "Petrol",
            ],
            "transmission_type": [
                "Manual",
                "Manual",
                "Automatic",
                "Automatic",
                "Manual",
                "Manual",
                "Automatic",
                "Automatic",
                "Automatic",
                "Manual",
            ],
            "mileage": [21.2, 21.2, 13.8, 13.8, 17.4, 18.1, 20.4, 10.5, 19.16, 21.4],
            "engine": [1197, 1197, 2999, 2999, 1497, 1198, 1995, 2996, 2494, 1197],
            "max_power": [81.8, 81.8, 174.5, 174.5, 117.3, 82.0, 190.0, 384.0, 157.7, 83.1],
            "seats": [5, 5, 7, 7, 0, 6, 5, 5, 5, 5],
            "selling_price": [
                550_000,
                550_000,
                2_100_000,
                2_100_000,
                115_000,
                400_000,
                4_850_000,
                5_500_000,
                1_900_000,
                479_000,
            ],
        }
    )


def _fix_row6_car_name(df: pd.DataFrame) -> pd.DataFrame:
    """Helper returning a copy with clean 'BMW 5' car_name matching brand + model."""
    out = df.copy(deep=True)
    out.loc[6, "car_name"] = "BMW 5"
    return out


def test_checksum_verification_success_and_failure(tmp_path: Path) -> None:
    """Verify SHA-256 verification succeeds on matching file and rejects mismatches."""
    sample_file = tmp_path / "sample.csv"
    sample_file.write_text("a,b\n1,2\n", encoding="utf-8")
    digest = compute_file_sha256(sample_file)

    assert verify_raw_dataset_integrity(sample_file, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_raw_dataset_integrity(sample_file, "0" * 64)
    with pytest.raises(FileNotFoundError):
        verify_raw_dataset_integrity(tmp_path / "missing.csv", digest)


def test_schema_rejection_and_car_name_mismatch() -> None:
    """Verify strict schema requirement and car_name consistency enforcement."""
    df = _fix_row6_car_name(_make_synthetic_raw_df())

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_cardekho_dataframe(df.drop(columns=["Unnamed: 0"]), strict_raw_schema=True)

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_cardekho_dataframe(df.drop(columns=["selling_price"]), strict_raw_schema=False)

    bad_car_name = df.copy(deep=True)
    bad_car_name.loc[0, "car_name"] = "Wrong Name"
    with pytest.raises(ValueError, match="DQ-07 verification failed"):
        clean_cardekho_dataframe(bad_car_name, strict_raw_schema=True)


def test_cleaning_rules_on_synthetic_edge_cases() -> None:
    """Verify DQ-01..DQ-07 behavior, preservation guarantees, idempotence, and immutability."""
    raw_df = _fix_row6_car_name(_make_synthetic_raw_df())
    snapshot = raw_df.copy(deep=True)

    result = clean_cardekho_with_audit(raw_df, strict_raw_schema=True)
    cleaned = result.cleaned_df

    # Input DataFrame must never be mutated
    pd.testing.assert_frame_equal(raw_df, snapshot)

    # Exact schema & column removals
    assert list(cleaned.columns) == list(CLEANED_OUTPUT_COLUMNS)
    assert "Unnamed: 0" not in cleaned.columns
    assert "car_name" not in cleaned.columns

    # Row reconciliation: 10 raw rows -> 2 dropped duplicates (row 1 Swift + row 3 Isuzu MUX) -> 8
    assert len(cleaned) == 8
    assert result.metrics["dq02_deduplication"]["dropped_duplicate_rows"] == 2
    assert result.metrics["dq02_deduplication"]["duplicate_group_count"] == 2
    assert len(result.duplicate_audit_df) == 4

    # DQ-07: Non-destructive brand normalization preserves BMW & Mercedes-AMG while fixing ISUZU
    assert "ISUZU" not in set(cleaned["brand"])
    assert "Isuzu" in set(cleaned["brand"])
    assert "BMW" in set(cleaned["brand"])
    assert "Mercedes-AMG" in set(cleaned["brand"])

    # DQ-03: seats == 0 -> NaN without imputation
    city_row = cleaned[cleaned["model"] == "City"].iloc[0]
    assert pd.isna(city_row["seats"])
    assert int((cleaned["seats"] == 0).sum()) == 0
    assert int(cleaned["seats"].isna().sum()) == 1

    # DQ-04: vehicle_age == 0 retained; only Mahindra KUV (30k km) flagged
    kuv_row = cleaned[cleaned["model"] == "KUV"].iloc[0]
    bmw_row = cleaned[cleaned["model"] == "5"].iloc[0]
    assert kuv_row["vehicle_age"] == 0
    assert bool(kuv_row["dq_flag_age_zero_high_km"]) is True
    assert bmw_row["vehicle_age"] == 0
    assert bool(bmw_row["dq_flag_age_zero_high_km"]) is False

    # DQ-05: km_driven anomalies preserved and flagged
    c43_row = cleaned[cleaned["model"] == "C43"].iloc[0]
    assert c43_row["km_driven"] == 1_200_000
    assert bool(c43_row["dq_flag_km_gt_500k"]) is True
    assert bool(c43_row["dq_flag_km_extreme_1m"]) is True
    assert bool(c43_row["dq_flag_km_eq_selling_price"]) is False

    baleno_row = cleaned[cleaned["model"] == "Baleno"].iloc[0]
    assert baleno_row["km_driven"] == 479_000
    assert baleno_row["selling_price"] == 479_000
    assert bool(baleno_row["dq_flag_km_eq_selling_price"]) is True

    # DQ-06: Electric preserved (not relabeled) with review flag
    camry_row = cleaned[cleaned["model"] == "Camry"].iloc[0]
    assert camry_row["fuel_type"] == "Electric"
    assert bool(camry_row["dq_flag_electric_review"]) is True

    # Idempotence and determinism
    cleaned_again = clean_cardekho_dataframe(cleaned, strict_raw_schema=False)
    pd.testing.assert_frame_equal(cleaned_again, cleaned)

    cleaned_repeat = clean_cardekho_dataframe(raw_df, strict_raw_schema=True)
    pd.testing.assert_frame_equal(cleaned_repeat, cleaned)


def test_whitespace_empty_negative_and_inf_edge_cases() -> None:
    """Verify whitespace trimming and explicit rejection of empty, negative, or inf values."""
    base = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0, 4]].copy()
    base.loc[0, "brand"] = "  Maruti  "
    base.loc[0, "car_name"] = " Maruti   Swift "
    # car_name has extra internal spaces vs single space in brand + " " + model -> align car_name
    base.loc[0, "car_name"] = "  Maruti Swift  "
    cleaned = clean_cardekho_dataframe(base, strict_raw_schema=True)
    assert cleaned.loc[0, "brand"] == "Maruti"

    # Empty/whitespace-only string in categorical column -> rejected
    empty_cat = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0]].copy()
    empty_cat.loc[0, "seller_type"] = "   "
    with pytest.raises(ValueError, match="missing/empty values"):
        clean_cardekho_dataframe(empty_cat, strict_raw_schema=True)

    # Negative numeric value -> rejected
    neg_km = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0]].copy()
    neg_km.loc[0, "km_driven"] = -100
    with pytest.raises(ValueError, match="negative value"):
        clean_cardekho_dataframe(neg_km, strict_raw_schema=True)

    # Non-positive target -> rejected
    zero_price = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0]].copy()
    zero_price.loc[0, "selling_price"] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        clean_cardekho_dataframe(zero_price, strict_raw_schema=True)

    # Infinite numeric value -> rejected
    inf_mileage = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0]].copy()
    inf_mileage.loc[0, "mileage"] = np.inf
    with pytest.raises(ValueError, match="infinite values"):
        clean_cardekho_dataframe(inf_mileage, strict_raw_schema=True)

    # Non-numeric string in numeric column -> rejected
    bad_engine = _fix_row6_car_name(_make_synthetic_raw_df()).iloc[[0]].copy()
    bad_engine["engine"] = bad_engine["engine"].astype(object)
    bad_engine.loc[0, "engine"] = "invalid_cc"
    with pytest.raises(ValueError, match="non-numeric values"):
        clean_cardekho_dataframe(bad_engine, strict_raw_schema=True)


def test_real_dataset_cleaning_invariants_and_outputs() -> None:
    """Verify raw CSV immutability, cleaning pipeline invariants, and generated artifacts."""
    cfg = load_config()
    raw_path = cfg.data.raw_file_path
    assert raw_path is not None and raw_path.exists()
    assert verify_raw_dataset_integrity(raw_path, EXPECTED_RAW_SHA256) == EXPECTED_RAW_SHA256

    raw_df = pd.read_csv(raw_path)
    result = clean_cardekho_with_audit(raw_df, strict_raw_schema=True)
    cleaned = result.cleaned_df

    assert raw_df.shape == (15_411, 14)
    assert cleaned.shape == (15_244, 17)
    assert result.metrics["dq02_deduplication"]["dropped_duplicate_rows"] == 167
    assert result.metrics["dq02_deduplication"]["duplicate_group_count"] == 162
    assert cleaned["brand"].nunique() == 31
    assert cleaned["model"].nunique() == 120
    assert int(cleaned["seats"].isna().sum()) == 2
    assert int((cleaned["seats"] == 0).sum()) == 0
    assert int(cleaned["dq_flag_age_zero_high_km"].sum()) == 1
    assert int(cleaned["dq_flag_km_gt_500k"].sum()) == 12
    assert int(cleaned["dq_flag_km_eq_selling_price"].sum()) == 22
    assert int(cleaned["dq_flag_electric_review"].sum()) == 4
    assert int(cleaned.duplicated(subset=list(DOMAIN_COLUMNS)).sum()) == 0

    # Verify idempotence on full real dataset
    pd.testing.assert_frame_equal(
        clean_cardekho_dataframe(cleaned, strict_raw_schema=False),
        cleaned,
    )

    # Verify generated interim CSV & companion artifacts when pipeline output exists
    interim_path = cfg.data.interim_dir / "cardekho_cleaned.csv"
    if interim_path.exists():
        persisted = pd.read_csv(interim_path)
        assert persisted.shape == (15_244, 17)
        validation = validate_cleaned_dataset(raw_df, persisted)
        assert validation["validation_passed"] is True
        assert (cfg.artifacts.reports_dir / "cleaning_report.md").exists()
        assert (cfg.artifacts.reports_dir / "duplicate_audit.csv").exists()
        assert (cfg.artifacts.reports_dir / "odometer_anomaly_audit.csv").exists()
        assert (cfg.artifacts.reports_dir / "category_normalisation_mapping.csv").exists()
        assert (cfg.artifacts.figures_dir / "cleaning_before_after_summary.png").exists()


def test_validate_cleaned_dataset_rejects_corrupted_outputs() -> None:
    """Verify validate_cleaned_dataset catches dropped-col, ISUZU, zero-seat, and dup errors."""
    raw_df = _fix_row6_car_name(_make_synthetic_raw_df())
    cleaned = clean_cardekho_dataframe(raw_df, strict_raw_schema=True)

    # Unexpected remaining Unnamed: 0 column
    with_idx = cleaned.copy()
    with_idx["Unnamed: 0"] = range(len(with_idx))
    with pytest.raises(ValueError, match="still present"):
        validate_cleaned_dataset(raw_df, with_idx)

    # Unexpected remaining seats == 0
    bad_seats = cleaned.copy()
    bad_seats["seats"] = bad_seats["seats"].fillna(0)
    with pytest.raises(ValueError, match="seats == 0"):
        validate_cleaned_dataset(raw_df, bad_seats)

    # Unexpected remaining ISUZU brand
    bad_brand = cleaned.copy()
    bad_brand.loc[bad_brand["brand"] == "Isuzu", "brand"] = "ISUZU"
    with pytest.raises(ValueError, match="Unnormalized brand labels"):
        validate_cleaned_dataset(raw_df, bad_brand)

    # Unexpected remaining duplicate across domain columns
    dup_out = pd.concat([cleaned, cleaned.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="domain duplicate rows"):
        validate_cleaned_dataset(raw_df, dup_out)

    # Altered target value fails preservation check
    bad_target = cleaned.copy()
    bad_target.loc[0, "selling_price"] = bad_target.loc[0, "selling_price"] + 1
    with pytest.raises(ValueError, match="preservation check failed"):
        validate_cleaned_dataset(raw_df, bad_target)


def test_run_cleaning_pipeline_end_to_end_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute run_cleaning_pipeline end-to-end inside an isolated tmp_path project."""
    raw_df = _fix_row6_car_name(_make_synthetic_raw_df())
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "cardekho_dataset.csv"
    raw_df.to_csv(raw_csv, index=False)
    synthetic_sha = compute_file_sha256(raw_csv)

    base_cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg_path = tmp_path / "configs" / "config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    isolated_cfg = load_config(config_path=cfg_path, project_root=tmp_path, load_env=False)
    monkeypatch.setattr("cardekho.cleaning.EXPECTED_RAW_SHA256", synthetic_sha)

    outputs = run_cleaning_pipeline(config=isolated_cfg)

    assert outputs.raw_sha256 == synthetic_sha
    assert outputs.interim_csv_path.exists()
    assert outputs.cleaning_report_path is not None and outputs.cleaning_report_path.exists()
    assert outputs.duplicate_audit_path is not None and outputs.duplicate_audit_path.exists()
    assert outputs.odometer_audit_path is not None and outputs.odometer_audit_path.exists()
    assert outputs.category_mapping_path is not None and outputs.category_mapping_path.exists()
    assert outputs.summary_figure_path is not None and outputs.summary_figure_path.exists()
    assert "Idempotence Verified" in outputs.cleaning_report_path.read_text(encoding="utf-8")

    # Task 2: Configurable duplicate-retaining sensitivity run never overwrites cleaned CSV
    cleaned_before_sha = compute_file_sha256(outputs.interim_csv_path)
    sens_outputs = run_cleaning_pipeline(config=isolated_cfg, deduplicate=False)
    assert sens_outputs.interim_csv_path.name == "cardekho_cleaned_with_duplicates.csv"
    assert sens_outputs.interim_csv_path.exists()
    assert sens_outputs.cleaning_report_path is None
    assert len(sens_outputs.result.cleaned_df) == len(raw_df)
    assert compute_file_sha256(outputs.interim_csv_path) == cleaned_before_sha

    with pytest.raises(ValueError, match="must not overwrite"):
        run_cleaning_pipeline(
            config=isolated_cfg,
            deduplicate=False,
            output_filename="cardekho_cleaned.csv",
        )


def test_diagnostic_feature_leakage_guards_and_roles() -> None:
    """Verify all five dq_flag_* columns are diagnostic-only and excluded from predictors."""
    assert set(DQ_FLAG_COLUMNS) == set(DIAGNOSTIC_ONLY_COLUMNS)
    assert "dq_flag_km_eq_selling_price" in TARGET_DERIVED_DIAGNOSTIC_FLAGS
    assert DIAGNOSTIC_FLAG_METADATA["dq_flag_km_eq_selling_price"]["target_derived"] is True
    assert CLEANED_COLUMN_ROLES["dq_flag_km_eq_selling_price"] == "diagnostic_only_target_derived"

    for flag in DQ_FLAG_COLUMNS:
        assert CLEANED_COLUMN_ROLES[flag].startswith("diagnostic_only")
        assert DIAGNOSTIC_FLAG_METADATA[flag]["diagnostic_only"] is True
        assert DIAGNOSTIC_FLAG_METADATA[flag]["model_predictor_allowed"] is False

    raw_df = _fix_row6_car_name(_make_synthetic_raw_df())
    cleaned = clean_cardekho_dataframe(raw_df, strict_raw_schema=True)

    # Diagnostic columns remain present in the cleaned dataset
    for flag in DQ_FLAG_COLUMNS:
        assert flag in cleaned.columns

    # Predictor selection strictly returns the 11 domain feature columns
    predictor_cols = get_model_predictor_columns(cleaned)
    assert predictor_cols == list(DOMAIN_FEATURE_COLUMNS)
    assert "selling_price" not in predictor_cols
    assert not any(col.startswith("dq_flag_") for col in predictor_cols)

    x_df = extract_model_predictors(cleaned)
    assert list(x_df.columns) == list(DOMAIN_FEATURE_COLUMNS)

    # Attempting to select ANY diagnostic flag (or target/raw ID) as predictor raises ValueError
    with pytest.raises(ValueError, match="Target-derived diagnostic flag"):
        extract_model_predictors(
            cleaned,
            candidate_columns=[*DOMAIN_FEATURE_COLUMNS, "dq_flag_km_eq_selling_price"],
        )

    for flag in DQ_FLAG_COLUMNS:
        with pytest.raises(ValueError, match="cannot enter model predictors"):
            assert_no_diagnostic_or_target_leakage([*DOMAIN_FEATURE_COLUMNS, flag])

    with pytest.raises(ValueError, match="Diagnostic-only columns"):
        assert_no_diagnostic_or_target_leakage([*DOMAIN_FEATURE_COLUMNS, "dq_flag_custom_future"])

    with pytest.raises(ValueError, match="Target or non-feature"):
        assert_no_diagnostic_or_target_leakage([*DOMAIN_FEATURE_COLUMNS, "selling_price"])


def test_deduplication_sensitivity_and_idempotence_integrity() -> None:
    """Verify dedup sensitivity, non-default index idempotence, dtypes, and CSV reload fidelity."""
    raw_df = _fix_row6_car_name(_make_synthetic_raw_df())
    # Assign non-default shuffled index to verify index handling & deterministic ordering
    shuffled_idx_df = raw_df.copy()
    shuffled_idx_df.index = pd.Index([100, 50, 200, 30, 90, 10, 77, 88, 99, 12], name="row_id")

    dedup_df = clean_cardekho_dataframe(shuffled_idx_df, strict_raw_schema=True, deduplicate=True)
    dup_kept_df = clean_cardekho_dataframe(
        shuffled_idx_df, strict_raw_schema=True, deduplicate=False
    )

    assert len(dedup_df) == 8
    assert len(dup_kept_df) == 10
    assert list(dedup_df.index) == list(range(8))
    assert list(dup_kept_df.index) == list(range(10))

    # Re-running on already cleaned DataFrames preserves exact values, column order, dtypes, index
    dedup_recleaned = clean_cardekho_dataframe(dedup_df, strict_raw_schema=False, deduplicate=True)
    dup_kept_recleaned = clean_cardekho_dataframe(
        dup_kept_df, strict_raw_schema=False, deduplicate=False
    )
    pd.testing.assert_frame_equal(
        dedup_recleaned, dedup_df, check_dtype=True, check_index_type=True
    )
    pd.testing.assert_frame_equal(
        dup_kept_recleaned, dup_kept_df, check_dtype=True, check_index_type=True
    )

    # Changing selling_price on an otherwise duplicate row distinguishes it under DQ-02
    distinct_price_df = raw_df.copy()
    distinct_price_df.loc[1, "selling_price"] = distinct_price_df.loc[1, "selling_price"] + 5000
    assert (
        len(clean_cardekho_dataframe(distinct_price_df, strict_raw_schema=True, deduplicate=True))
        == 9
    )

    # Real cleaned CSV reload fidelity (dtypes, validation, idempotence, untransformed INR target)
    cfg = load_config()
    interim_path = cfg.data.interim_dir / "cardekho_cleaned.csv"
    raw_path = cfg.data.raw_file_path
    assert raw_path is not None and interim_path.exists()

    real_raw = pd.read_csv(raw_path)
    reloaded = pd.read_csv(interim_path)
    expected = clean_cardekho_dataframe(real_raw, strict_raw_schema=True, deduplicate=True)
    pd.testing.assert_frame_equal(reloaded, expected, check_dtype=True, check_index_type=True)
    assert validate_cleaned_dataset(real_raw, reloaded, expect_deduplicated=True)[
        "validation_passed"
    ]
    assert pd.api.types.is_integer_dtype(reloaded["selling_price"])
    assert int(reloaded["seats"].isna().sum()) == 2
    assert reloaded["brand"].dtype == object
