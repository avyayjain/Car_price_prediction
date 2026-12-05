"""Phase 04 unit, edge-case, leakage-guard, and integration tests for splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import KFold

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    EXPECTED_RAW_SHA256,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    compute_file_sha256,
    extract_model_predictors,
    get_model_predictor_columns,
)
from cardekho.config import load_config
from cardekho.splitting import (
    EXPECTED_CLEANED_SHA256,
    MANIFEST_COLUMNS,
    SPLIT_OUTPUT_COLUMNS,
    compute_price_quantile_bins,
    create_training_cv_splitter,
    generate_deterministic_record_ids,
    run_splitting_pipeline,
    split_cleaned_dataset,
    validate_cv_splits,
    validate_saved_split_files,
    validate_split_integrity,
    validate_splitting_input,
)


def _make_synthetic_cleaned_df(n_rows: int = 120) -> pd.DataFrame:
    """Create a synthetic cleaned DataFrame matching Phase 03 cleaned schema (17 columns)."""
    rng = np.random.default_rng(42)
    brands = ["Maruti", "Hyundai", "Honda", "Toyota", "Tata"]
    models = ["Swift", "i20", "City", "Innova", "Nexon"]
    fuels = ["Petrol", "Diesel", "CNG"]
    transmissions = ["Manual", "Automatic"]
    sellers = ["Dealer", "Individual"]

    rows: list[dict[str, object]] = []
    for idx in range(n_rows):
        b_idx = idx % len(brands)
        price = int(200_000 + idx * 15_000 + int(rng.integers(0, 5_000)))
        seats_val: float = float(np.nan) if idx == 3 else 5.0
        rows.append(
            {
                "brand": brands[b_idx],
                "model": f"{models[b_idx]}_{idx}",
                "vehicle_age": int(1 + (idx % 12)),
                "km_driven": int(10_000 + idx * 700),
                "seller_type": sellers[idx % len(sellers)],
                "fuel_type": fuels[idx % len(fuels)],
                "transmission_type": transmissions[idx % len(transmissions)],
                "mileage": round(14.0 + (idx % 10) * 0.8, 2),
                "engine": int(1197 + (idx % 4) * 300),
                "max_power": round(74.0 + (idx % 6) * 12.5, 2),
                "seats": seats_val,
                "selling_price": price,
                "dq_flag_age_zero_high_km": False,
                "dq_flag_km_gt_500k": bool(idx == 5),
                "dq_flag_km_eq_selling_price": False,
                "dq_flag_km_extreme_1m": False,
                "dq_flag_electric_review": False,
            }
        )
    return pd.DataFrame(rows)


def test_partition_proportions_determinism_coverage_and_disjointness() -> None:
    """Tests 1-5 & 15: Verify 70/15/15 proportions, determinism, zero overlap, coverage, bins."""
    df = _make_synthetic_cleaned_df(n_rows=200)
    original_snapshot = df.copy(deep=True)

    res_a = split_cleaned_dataset(df, random_state=42, n_price_quantiles=10)
    res_b = split_cleaned_dataset(df, random_state=42, n_price_quantiles=10)

    # 17: Original DataFrame untouched
    pd.testing.assert_frame_equal(df, original_snapshot, check_dtype=True)

    # 1: Proportions (~70/15/15)
    assert len(res_a.train_df) == 140
    assert len(res_a.validation_df) == 30
    assert len(res_a.test_df) == 30
    assert res_a.validation_summary["train_proportion"] == pytest.approx(0.70)
    assert res_a.validation_summary["validation_proportion"] == pytest.approx(0.15)
    assert res_a.validation_summary["test_proportion"] == pytest.approx(0.15)

    # 2: Deterministic splitting across repeated calls
    pd.testing.assert_frame_equal(res_a.train_df, res_b.train_df, check_dtype=True)
    pd.testing.assert_frame_equal(res_a.validation_df, res_b.validation_df, check_dtype=True)
    pd.testing.assert_frame_equal(res_a.test_df, res_b.test_df, check_dtype=True)
    pd.testing.assert_frame_equal(res_a.manifest_df, res_b.manifest_df, check_dtype=True)

    # 3 & 4: Disjoint IDs and complete coverage
    tr_ids = set(res_a.train_df[RECORD_ID_COLUMN])
    va_ids = set(res_a.validation_df[RECORD_ID_COLUMN])
    te_ids = set(res_a.test_df[RECORD_ID_COLUMN])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)
    assert len(tr_ids | va_ids | te_ids) == len(df)

    # 5: Quantile bin stratification preserved in all three partitions
    assert res_a.binning.final_n_bins == 10
    for col in ("train_count", "validation_count", "test_count"):
        assert (res_a.bin_distribution_summary[col] >= 1).all()

    # 15: INR target preserved untransformed and missing seats retained without imputation
    assert res_a.train_df[TARGET_COLUMN].dtype == np.dtype("int64")
    combined_nan_seats = int(
        pd.concat([res_a.train_df, res_a.validation_df, res_a.test_df])["seats"].isna().sum()
    )
    assert combined_nan_seats == int(df["seats"].isna().sum())


def test_insufficient_quantile_bin_population_reduction_and_failure() -> None:
    """Test 6: Verify deterministic bin reduction when q=10 is sparse and explicit failure."""
    # 30 rows cannot sustain 10 two-stage stratified bins (only 3 rows/bin < 2 holdout minimum).
    small_df = _make_synthetic_cleaned_df(n_rows=30)
    binning = compute_price_quantile_bins(
        small_df[TARGET_COLUMN],
        initial_n_bins=10,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=42,
    )
    assert binning.requested_n_bins == 10
    assert 2 <= binning.final_n_bins < 10
    assert bool(binning.inspection_history["accepted"].iloc[-1]) is True
    assert bool(binning.inspection_history["accepted"].iloc[0]) is False

    artifacts = split_cleaned_dataset(small_df, n_price_quantiles=10, random_state=42)
    assert artifacts.binning.final_n_bins == binning.final_n_bins

    # Constant target -> cannot form >= 2 quantile bins -> must raise explicit ValueError
    constant_target = pd.Series([500_000] * 40, name=TARGET_COLUMN)
    with pytest.raises(ValueError, match="Cannot construct valid two-stage"):
        compute_price_quantile_bins(constant_target, initial_n_bins=10, random_state=42)

    # Tiny 8-row dataset -> holdout has <= 2 rows total, cannot populate 2 bins in both splits
    tiny_df = _make_synthetic_cleaned_df(n_rows=8)
    with pytest.raises(ValueError, match="Cannot construct valid two-stage"):
        split_cleaned_dataset(tiny_df, n_price_quantiles=10, random_state=42)


def test_invalid_target_and_missing_required_columns_rejection() -> None:
    """Tests 7 & 8: Reject invalid/non-positive targets, missing columns, and raw ID columns."""
    base_df = _make_synthetic_cleaned_df(n_rows=60)

    # Non-positive target (0 and negative)
    zero_df = base_df.copy()
    zero_df.loc[0, TARGET_COLUMN] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_splitting_input(zero_df)

    neg_df = base_df.copy()
    neg_df.loc[0, TARGET_COLUMN] = -50_000
    with pytest.raises(ValueError, match="strictly positive"):
        validate_splitting_input(neg_df)

    # NaN target
    nan_df = base_df.copy()
    nan_df.loc[0, TARGET_COLUMN] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_splitting_input(nan_df)

    # Infinite target
    inf_df = base_df.copy()
    inf_df[TARGET_COLUMN] = inf_df[TARGET_COLUMN].astype(float)
    inf_df.loc[0, TARGET_COLUMN] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_splitting_input(inf_df)

    # Non-numeric target
    str_df = base_df.copy()
    str_df[TARGET_COLUMN] = str_df[TARGET_COLUMN].astype(str)
    with pytest.raises(TypeError, match="must be numeric"):
        validate_splitting_input(str_df)

    # Missing required domain column
    missing_domain = base_df.drop(columns=["engine"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_splitting_input(missing_domain)

    # Missing required diagnostic flag column
    missing_flag = base_df.drop(columns=["dq_flag_electric_review"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_splitting_input(missing_flag)

    # Forbidden uncleaned columns present
    with_raw_idx = base_df.copy()
    with_raw_idx[RAW_INDEX_COLUMN] = range(len(with_raw_idx))
    with pytest.raises(ValueError, match="Forbidden uncleaned column"):
        validate_splitting_input(with_raw_idx)

    with_car_name = base_df.copy()
    with_car_name[REDUNDANT_NAME_COLUMN] = "Maruti Swift"
    with pytest.raises(ValueError, match="Forbidden uncleaned column"):
        validate_splitting_input(with_car_name)


def test_forbidden_predictor_and_diagnostic_leakage_prevention() -> None:
    """Tests 9 & 10: Block target, record_id, Unnamed: 0, car_name, and all dq_flag_* columns."""
    df = _make_synthetic_cleaned_df(n_rows=80)
    artifacts = split_cleaned_dataset(df, n_price_quantiles=5, random_state=42)
    train_df = artifacts.train_df

    assert list(train_df.columns) == list(SPLIT_OUTPUT_COLUMNS)
    assert RECORD_ID_COLUMN in train_df.columns
    for flag in DQ_FLAG_COLUMNS:
        assert flag in train_df.columns

    predictors = get_model_predictor_columns(train_df)
    assert predictors == list(DOMAIN_FEATURE_COLUMNS)
    assert RECORD_ID_COLUMN not in predictors
    assert TARGET_COLUMN not in predictors
    assert not any(col.startswith("dq_flag_") for col in predictors)

    x_train = extract_model_predictors(train_df)
    assert list(x_train.columns) == list(DOMAIN_FEATURE_COLUMNS)

    for forbidden in (
        RECORD_ID_COLUMN,
        TARGET_COLUMN,
        RAW_INDEX_COLUMN,
        REDUNDANT_NAME_COLUMN,
        *DQ_FLAG_COLUMNS,
    ):
        with pytest.raises(ValueError):
            assert_no_diagnostic_or_target_leakage([*DOMAIN_FEATURE_COLUMNS, forbidden])

    with pytest.raises(ValueError, match="cannot enter predictors"):
        extract_model_predictors(train_df, candidate_columns=[*DOMAIN_FEATURE_COLUMNS, "record_id"])


def test_record_id_uniqueness_determinism_and_manifest_integrity() -> None:
    """Tests 11 & 12: Deterministic unique IDs (even with duplicate rows) & manifest validation."""
    df = _make_synthetic_cleaned_df(n_rows=50)
    # Append an identical twin row to verify occurrence counter keeps IDs unique
    twin_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    ids_1 = generate_deterministic_record_ids(twin_df)
    ids_2 = generate_deterministic_record_ids(twin_df.copy(deep=True))
    pd.testing.assert_series_equal(ids_1, ids_2)
    assert ids_1.nunique() == len(twin_df)
    assert all(str(val).startswith("cdk_") and len(str(val)) == 20 for val in ids_1)
    assert ids_1.iloc[0] != ids_1.iloc[-1]

    # Manifest integrity catches tampering, duplicates, overlap, and missing records
    artifacts = split_cleaned_dataset(df, n_price_quantiles=5, random_state=42)
    assert list(artifacts.manifest_df.columns) == list(MANIFEST_COLUMNS)

    # Duplicate record_id in manifest
    dup_manifest = artifacts.manifest_df.copy()
    dup_manifest.loc[1, RECORD_ID_COLUMN] = dup_manifest.loc[0, RECORD_ID_COLUMN]
    with pytest.raises(ValueError, match="missing or duplicate record_ids"):
        validate_split_integrity(
            df,
            artifacts.train_df,
            artifacts.validation_df,
            artifacts.test_df,
            dup_manifest,
        )

    # Missing row in manifest
    short_manifest = artifacts.manifest_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="do not cover the complete cleaned dataset"):
        validate_split_integrity(
            df,
            artifacts.train_df,
            artifacts.validation_df,
            artifacts.test_df,
            short_manifest,
        )

    # Overlap between train and validation
    overlap_val = pd.concat(
        [artifacts.validation_df, artifacts.train_df.iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="overlapping record_ids"):
        validate_split_integrity(
            df,
            artifacts.train_df,
            overlap_val,
            artifacts.test_df,
            artifacts.manifest_df,
        )

    # Mutated target in manifest
    bad_target_manifest = artifacts.manifest_df.copy()
    bad_target_manifest.loc[0, TARGET_COLUMN] = bad_target_manifest.loc[0, TARGET_COLUMN] + 100
    with pytest.raises(AssertionError):
        validate_split_integrity(
            df,
            artifacts.train_df,
            artifacts.validation_df,
            artifacts.test_df,
            bad_target_manifest,
        )


def test_five_fold_cv_configuration_and_training_only_indices() -> None:
    """Tests 13 & 14: 5-fold shuffled KFold on training data only with disjoint full coverage."""
    df = _make_synthetic_cleaned_df(n_rows=100)
    artifacts = split_cleaned_dataset(df, n_price_quantiles=5, random_state=42)

    assert isinstance(artifacts.cv_splitter, KFold)
    assert artifacts.cv_splitter.n_splits == 5
    assert artifacts.cv_splitter.shuffle is True
    assert artifacts.cv_splitter.random_state == 42

    assert len(artifacts.cv_folds_summary) == 5
    assert int(artifacts.cv_folds_summary["n_val"].sum()) == len(artifacts.train_df)

    # Verify validate_cv_splits explicitly rejects holdout leakage
    leaked_train = pd.concat([artifacts.train_df, artifacts.test_df.iloc[[0]]], ignore_index=True)
    cv = create_training_cv_splitter(leaked_train, n_splits=5, shuffle=True, random_state=42)
    with pytest.raises(ValueError, match="Holdout record IDs"):
        validate_cv_splits(
            leaked_train,
            cv,
            validation_df=artifacts.validation_df,
            test_df=artifacts.test_df,
        )


def test_isolated_pipeline_save_reload_reproducibility_and_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests 16 & 17: Save/reload CSV reproducibility and non-mutation of cleaned CSV."""
    df = _make_synthetic_cleaned_df(n_rows=120)
    interim_dir = tmp_path / "data" / "interim"
    interim_dir.mkdir(parents=True)
    cleaned_csv = interim_dir / "cardekho_cleaned.csv"
    df.to_csv(cleaned_csv, index=False)
    cleaned_sha_before = compute_file_sha256(cleaned_csv)

    base_cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg_path = tmp_path / "configs" / "config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    isolated_cfg = load_config(config_path=cfg_path, project_root=tmp_path, load_env=False)
    monkeypatch.setattr("cardekho.splitting.EXPECTED_CLEANED_SHA256", cleaned_sha_before)

    outputs = run_splitting_pipeline(config=isolated_cfg, verify_cleaned_sha256=cleaned_sha_before)

    assert outputs.train_path.exists()
    assert outputs.validation_path.exists()
    assert outputs.test_path.exists()
    assert outputs.manifest_path.exists()
    assert outputs.report_path.exists()
    assert compute_file_sha256(cleaned_csv) == cleaned_sha_before

    # Reload from disk and verify exact integrity + identical regeneration
    reload_summary = validate_saved_split_files(
        cleaned_csv_path=cleaned_csv,
        train_path=outputs.train_path,
        validation_path=outputs.validation_path,
        test_path=outputs.test_path,
        manifest_path=outputs.manifest_path,
    )
    assert reload_summary["validation_passed"] is True
    assert reload_summary["seats_nan_preserved"] == 1
    assert reload_summary["inr_target_dtype"] == "int64"


def test_real_cleaned_dataset_splitting_and_persisted_outputs() -> None:
    """Verify exact Phase 04 invariants and saved outputs on the real CarDekho cleaned CSV."""
    cfg = load_config()
    cleaned_path = cfg.data.interim_dir / "cardekho_cleaned.csv"
    raw_path = cfg.data.raw_file_path
    assert cleaned_path.is_file()
    assert raw_path is not None and raw_path.is_file()

    assert compute_file_sha256(raw_path) == EXPECTED_RAW_SHA256
    assert compute_file_sha256(cleaned_path) == EXPECTED_CLEANED_SHA256

    cleaned_df = pd.read_csv(cleaned_path)
    assert cleaned_df.shape == (15_244, 17)

    artifacts = split_cleaned_dataset(
        cleaned_df,
        train_size=cfg.split.train_size,
        val_size=cfg.split.val_size,
        test_size=cfg.split.test_size,
        random_state=cfg.split.random_state,
        stratify_by_price_quantile=cfg.split.stratify_by_price_quantile,
        n_price_quantiles=cfg.split.n_price_quantiles,
        n_cv_splits=cfg.cross_validation.n_splits,
        cv_shuffle=cfg.cross_validation.shuffle,
        cv_random_state=cfg.cross_validation.random_state,
        target_col=cfg.data.target_column,
    )

    assert len(artifacts.train_df) == 10_670
    assert len(artifacts.validation_df) == 2_287
    assert len(artifacts.test_df) == 2_287
    assert artifacts.binning.final_n_bins == 10
    assert artifacts.validation_summary["seats_nan_preserved"] == 2
    assert artifacts.validation_summary["inr_target_dtype"] == "int64"

    train_csv = cfg.data.processed_dir / "train.csv"
    val_csv = cfg.data.processed_dir / "validation.csv"
    test_csv = cfg.data.processed_dir / "test.csv"
    manifest_csv = cfg.data.processed_dir / "split_manifest.csv"
    if all(p.exists() for p in (train_csv, val_csv, test_csv, manifest_csv)):
        saved_summary = validate_saved_split_files(
            cleaned_csv_path=cleaned_path,
            train_path=train_csv,
            validation_path=val_csv,
            test_path=test_csv,
            manifest_path=manifest_csv,
        )
        assert saved_summary["validation_passed"] is True
        assert saved_summary["train_rows"] == 10_670
        assert saved_summary["validation_rows"] == 2_287
        assert saved_summary["test_rows"] == 2_287
        assert (cfg.artifacts.reports_dir / "split_report.md").is_file()
