"""Reproducible Phase 04 train/validation/test splitting and leakage-safe preparation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from cardekho.cleaning_rules import (
    CLEANED_OUTPUT_COLUMNS,
    DOMAIN_COLUMNS,
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    EXPECTED_RAW_SHA256,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    compute_file_sha256,
    get_model_predictor_columns,
)
from cardekho.config import AppConfig, load_config
from cardekho.data_loader import load_csv_data, save_dataframe
from cardekho.logging_config import get_logger, setup_logging
from cardekho.utils import ensure_directory
from cardekho.validation import (
    validate_dataframe_non_empty,
    validate_required_columns,
    validate_split_proportions,
    validate_target_series,
)

logger = get_logger(__name__)

EXPECTED_CLEANED_FILENAME = "cardekho_cleaned.csv"
EXPECTED_CLEANED_SHA256 = "7e31c3276bce9e86d537c2b5737aa90143c556ae29a2c27eb918a74648cafd57"

SPLIT_OUTPUT_COLUMNS: tuple[str, ...] = (RECORD_ID_COLUMN, *CLEANED_OUTPUT_COLUMNS)
MANIFEST_COLUMNS: tuple[str, ...] = (
    RECORD_ID_COLUMN,
    "source_row_index",
    "partition",
    "price_bin",
    "price_bin_label",
    TARGET_COLUMN,
)
ALLOWED_PARTITIONS: tuple[str, ...] = ("train", "validation", "test")
REQUIRED_MIN_TOTAL_PER_BIN = 4
REQUIRED_MIN_HOLDOUT_PER_BIN = 2


@dataclass(frozen=True)
class QuantileBinningResult:
    """Result of price-quantile bin creation and stratum population verification."""

    bin_ids: pd.Series
    bin_intervals: pd.Series
    requested_n_bins: int
    final_n_bins: int
    bin_counts: pd.DataFrame
    inspection_history: pd.DataFrame


@dataclass(frozen=True)
class SplitArtifacts:
    """In-memory Phase 04 split partitions, manifest, CV configuration, and audit summaries."""

    train_df: pd.DataFrame
    validation_df: pd.DataFrame
    test_df: pd.DataFrame
    manifest_df: pd.DataFrame
    binning: QuantileBinningResult
    cv_splitter: KFold
    cv_folds_summary: pd.DataFrame
    partition_summary: pd.DataFrame
    bin_distribution_summary: pd.DataFrame
    validation_summary: dict[str, Any]
    stage_a_random_state: int
    stage_b_random_state: int


@dataclass(frozen=True)
class SplitPipelineOutputs:
    """Persisted paths, checksums, and summary artifacts for the Phase 04 pipeline."""

    artifacts: SplitArtifacts
    cleaned_csv_path: Path
    cleaned_sha256: str
    raw_sha256: str | None
    train_path: Path
    validation_path: Path
    test_path: Path
    manifest_path: Path
    report_path: Path


def _format_canonical_value(value: Any) -> str:
    """Format a scalar domain value deterministically for record hashing."""
    if pd.isna(value):
        return "NaN"
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return f"{float(value):.12g}"
    return str(value).strip()


def validate_splitting_input(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
    require_full_cleaned_schema: bool = True,
) -> list[str]:
    """Validate cleaned dataset schema, positive finite target, and Phase 03 predictor contract."""
    validate_dataframe_non_empty(df, name="cleaned_input_df")

    for forbidden_raw_col in (RAW_INDEX_COLUMN, REDUNDANT_NAME_COLUMN):
        if forbidden_raw_col in df.columns:
            raise ValueError(
                f"Forbidden uncleaned column '{forbidden_raw_col}' present in Phase 04 input."
            )

    required_cols = CLEANED_OUTPUT_COLUMNS if require_full_cleaned_schema else DOMAIN_COLUMNS
    validate_required_columns(df, required_cols)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from input DataFrame.")

    validate_target_series(df[target_col], name=target_col)
    if (df[target_col] <= 0).any():
        invalid_count = int((df[target_col] <= 0).sum())
        raise ValueError(
            f"Target column '{target_col}' must remain strictly positive INR (> 0); "
            f"found {invalid_count} non-positive rows."
        )

    predictors = get_model_predictor_columns(df, target_col=target_col)
    assert_no_diagnostic_or_target_leakage(predictors, target_col=target_col)
    if predictors != list(DOMAIN_FEATURE_COLUMNS):
        raise ValueError(
            "Predictor columns do not match approved Phase 03 list: "
            f"expected {list(DOMAIN_FEATURE_COLUMNS)}, got {predictors}."
        )

    logger.debug(
        "Validated splitting input (%d rows, %d columns; %d approved predictors).",
        len(df),
        df.shape[1],
        len(predictors),
    )
    return predictors


def generate_deterministic_record_ids(
    df: pd.DataFrame,
    *,
    id_column: str = RECORD_ID_COLUMN,
) -> pd.Series:
    """Generate deterministic, unique, non-UUID record IDs from canonical domain values.

    Each row's ID is computed as ``cdk_<sha256_prefix_16>`` over the canonical pipe-delimited
    12 domain columns (``brand`` through ``selling_price``) plus a deterministic within-group
    occurrence counter (``occ``) so identical domain rows (if any) remain uniquely distinguishable
    without relying on the dropped ``Unnamed: 0`` index or random UUIDs.
    """
    validate_dataframe_non_empty(df, name="record_id_source_df")
    validate_required_columns(df, DOMAIN_COLUMNS)

    canonical_payloads: list[str] = []
    for row in df.loc[:, list(DOMAIN_COLUMNS)].itertuples(index=False, name=None):
        canonical_payloads.append("|".join(_format_canonical_value(v) for v in row))

    payload_series = pd.Series(canonical_payloads, index=df.index, dtype="object")
    occurrences = payload_series.groupby(payload_series, sort=False).cumcount()

    ids = [
        f"cdk_{hashlib.sha256(f'{payload}|occ={int(occ)}'.encode()).hexdigest()[:16]}"
        for payload, occ in zip(canonical_payloads, occurrences.to_numpy(), strict=True)
    ]
    id_series = pd.Series(ids, index=df.index, name=id_column, dtype="object")

    if len(id_series) != len(df) or id_series.nunique() != len(df):
        raise AssertionError("Generated record IDs failed uniqueness verification.")

    logger.info("Generated %d deterministic unique '%s' identifiers.", len(id_series), id_column)
    return id_series


def compute_price_quantile_bins(
    target_series: pd.Series,
    *,
    initial_n_bins: int = 10,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> QuantileBinningResult:
    """Create price-quantile bins via ``pd.qcut`` and validate two-stage stratum counts.

    Inspects bin counts starting from ``initial_n_bins`` (default 10) with
    ``duplicates="drop"``. If any bin lacks enough observations for both Stage A
    (train vs. temporary holdout) and Stage B (validation vs. test), the target
    bin count is deterministically reduced by 1 down to 2. Raises ``ValueError``
    instead of silently falling back to unstratified splitting if valid strata
    cannot be achieved.
    """
    validate_target_series(target_series, name=TARGET_COLUMN)
    if (target_series <= 0).any():
        raise ValueError("Cannot compute price-quantile bins with non-positive target values.")
    validate_split_proportions(train_size, val_size, test_size)
    if initial_n_bins < 2:
        raise ValueError(f"initial_n_bins must be >= 2, got {initial_n_bins}.")

    holdout_test_fraction = float(test_size) / (float(val_size) + float(test_size))
    indices = np.arange(len(target_series))
    history_rows: list[dict[str, Any]] = []

    for attempted_q in range(initial_n_bins, 1, -1):
        try:
            qcut_intervals = pd.qcut(target_series, q=attempted_q, duplicates="drop")
        except ValueError as exc:
            history_rows.append(
                {
                    "attempted_q": attempted_q,
                    "effective_bins": 0,
                    "min_bin_count": 0,
                    "min_stage_b_count": 0,
                    "accepted": False,
                    "reason": f"pd.qcut raised ValueError: {exc}",
                }
            )
            continue

        codes = pd.Series(qcut_intervals.cat.codes, index=target_series.index, name="price_bin")
        effective_bins = int(codes.nunique())
        counts = codes.value_counts().sort_index()
        min_bin_count = int(counts.min())

        if effective_bins < 2:
            history_rows.append(
                {
                    "attempted_q": attempted_q,
                    "effective_bins": effective_bins,
                    "min_bin_count": min_bin_count,
                    "min_stage_b_count": 0,
                    "accepted": False,
                    "reason": "Insufficient distinct quantile bins (< 2) after dropping ties.",
                }
            )
            continue

        if min_bin_count < REQUIRED_MIN_TOTAL_PER_BIN:
            history_rows.append(
                {
                    "attempted_q": attempted_q,
                    "effective_bins": effective_bins,
                    "min_bin_count": min_bin_count,
                    "min_stage_b_count": 0,
                    "accepted": False,
                    "reason": (
                        f"Minimum total bin count {min_bin_count} < "
                        f"required {REQUIRED_MIN_TOTAL_PER_BIN}."
                    ),
                }
            )
            continue

        # Dry-run Stage A + Stage B to confirm every stratum survives both splitting stages.
        try:
            idx_train, idx_holdout, bins_train, bins_holdout = train_test_split(
                indices,
                codes.to_numpy(),
                train_size=train_size,
                random_state=random_state,
                stratify=codes.to_numpy(),
            )
            holdout_counts = pd.Series(bins_holdout).value_counts()
            min_stage_b_count = int(holdout_counts.min())
            if len(holdout_counts) < effective_bins or (
                min_stage_b_count < REQUIRED_MIN_HOLDOUT_PER_BIN
            ):
                history_rows.append(
                    {
                        "attempted_q": attempted_q,
                        "effective_bins": effective_bins,
                        "min_bin_count": min_bin_count,
                        "min_stage_b_count": min_stage_b_count,
                        "accepted": False,
                        "reason": (
                            f"Holdout stage min stratum count {min_stage_b_count} < "
                            f"required {REQUIRED_MIN_HOLDOUT_PER_BIN}."
                        ),
                    }
                )
                continue

            idx_val, idx_test = train_test_split(
                idx_holdout,
                test_size=holdout_test_fraction,
                random_state=random_state,
                stratify=bins_holdout,
            )
            if len(idx_train) == 0 or len(idx_val) == 0 or len(idx_test) == 0:
                raise ValueError("Empty partition produced during dry-run split.")
            val_bins_count = pd.Series(codes.to_numpy()[idx_val]).nunique()
            test_bins_count = pd.Series(codes.to_numpy()[idx_test]).nunique()
            train_bins_count = pd.Series(bins_train).nunique()
            if min(train_bins_count, val_bins_count, test_bins_count) < effective_bins:
                history_rows.append(
                    {
                        "attempted_q": attempted_q,
                        "effective_bins": effective_bins,
                        "min_bin_count": min_bin_count,
                        "min_stage_b_count": min_stage_b_count,
                        "accepted": False,
                        "reason": "One or more bins missing in train/validation/test partition.",
                    }
                )
                continue
        except ValueError as exc:
            history_rows.append(
                {
                    "attempted_q": attempted_q,
                    "effective_bins": effective_bins,
                    "min_bin_count": min_bin_count,
                    "min_stage_b_count": 0,
                    "accepted": False,
                    "reason": f"Two-stage stratified dry-run failed: {exc}",
                }
            )
            continue

        history_rows.append(
            {
                "attempted_q": attempted_q,
                "effective_bins": effective_bins,
                "min_bin_count": min_bin_count,
                "min_stage_b_count": min_stage_b_count,
                "accepted": True,
                "reason": "Valid two-stage price-quantile stratification.",
            }
        )

        interval_labels = qcut_intervals.astype(str)
        bin_table = (
            pd.DataFrame(
                {
                    "price_bin": codes.to_numpy(),
                    "price_bin_label": interval_labels.to_numpy(),
                }
            )
            .value_counts(sort=False)
            .reset_index(name="count")
            .sort_values("price_bin")
            .reset_index(drop=True)
        )
        bin_table["proportion"] = bin_table["count"] / float(len(target_series))

        if attempted_q < initial_n_bins:
            logger.warning(
                "Reduced price quantile bins from requested %d to %d (effective=%d) "
                "to satisfy two-stage stratum population requirements.",
                initial_n_bins,
                attempted_q,
                effective_bins,
            )
        else:
            logger.info(
                "Verified %d price-quantile bins (min_bin_count=%d, min_stage_b=%d).",
                effective_bins,
                min_bin_count,
                min_stage_b_count,
            )

        return QuantileBinningResult(
            bin_ids=codes,
            bin_intervals=pd.Series(
                interval_labels.to_numpy(),
                index=target_series.index,
                name="price_bin_label",
                dtype="object",
            ),
            requested_n_bins=initial_n_bins,
            final_n_bins=effective_bins,
            bin_counts=bin_table,
            inspection_history=pd.DataFrame(history_rows),
        )

    history_df = pd.DataFrame(history_rows)
    raise ValueError(
        "Cannot construct valid two-stage price-quantile stratification even after reducing "
        f"quantile bins from {initial_n_bins} down to 2. Inspection summary:\n{history_df}"
    )


def create_training_cv_splitter(
    train_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> KFold:
    """Create a reusable shuffled KFold CV splitter strictly for the training partition."""
    validate_dataframe_non_empty(train_df, name="train_df")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
    if len(train_df) < n_splits:
        raise ValueError(
            f"Cannot build {n_splits}-fold CV on training set with only {len(train_df)} rows."
        )
    if not shuffle:
        logger.warning("Building unshuffled KFold splitter; config expects shuffle=True.")
    splitter = KFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    logger.info(
        "Configured training-only KFold CV: n_splits=%d, shuffle=%s, random_state=%s.",
        n_splits,
        shuffle,
        random_state if shuffle else None,
    )
    return splitter


def validate_cv_splits(
    train_df: pd.DataFrame,
    cv_splitter: KFold,
    *,
    validation_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Verify training-only KFold coverage, fold disjointness, and holdout exclusion."""
    validate_dataframe_non_empty(train_df, name="train_df")
    validate_required_columns(train_df, [target_col])

    train_reset = train_df.reset_index(drop=True)
    n_train = len(train_reset)
    expected_indices = set(range(n_train))
    val_appearance_counts = np.zeros(n_train, dtype="int64")

    holdout_ids: set[str] = set()
    if validation_df is not None and RECORD_ID_COLUMN in validation_df.columns:
        holdout_ids.update(validation_df[RECORD_ID_COLUMN].astype(str).tolist())
    if test_df is not None and RECORD_ID_COLUMN in test_df.columns:
        holdout_ids.update(test_df[RECORD_ID_COLUMN].astype(str).tolist())

    if holdout_ids and RECORD_ID_COLUMN in train_reset.columns:
        train_ids = set(train_reset[RECORD_ID_COLUMN].astype(str).tolist())
        leaked_ids = train_ids.intersection(holdout_ids)
        if leaked_ids:
            raise ValueError(
                f"Holdout record IDs found inside training CV source: {sorted(leaked_ids)[:5]}."
            )

    predictors = get_model_predictor_columns(train_reset, target_col=target_col)
    x_train = train_reset.loc[:, predictors]
    y_train = train_reset[target_col]

    fold_rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splitter.split(x_train, y_train), start=1):
        tr_set = set(map(int, tr_idx))
        va_set = set(map(int, va_idx))

        if not tr_set or not va_set:
            raise ValueError(f"CV fold {fold_idx} produced an empty train or validation fold.")
        if tr_set.intersection(va_set):
            raise ValueError(f"CV fold {fold_idx} has overlapping train and validation indices.")
        if tr_set.union(va_set) != expected_indices:
            raise ValueError(f"CV fold {fold_idx} indices do not match 0..{n_train - 1}.")
        if max(tr_set) >= n_train or max(va_set) >= n_train or min(tr_set) < 0 or min(va_set) < 0:
            raise ValueError(f"CV fold {fold_idx} contains out-of-bounds training indices.")

        if holdout_ids and RECORD_ID_COLUMN in train_reset.columns:
            fold_ids = set(train_reset.iloc[va_idx][RECORD_ID_COLUMN].astype(str).tolist())
            if fold_ids.intersection(holdout_ids):
                raise ValueError(f"CV fold {fold_idx} references holdout record_ids.")

        val_appearance_counts[va_idx] += 1
        fold_target = y_train.iloc[va_idx]
        fold_rows.append(
            {
                "fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "val_fraction": float(len(va_idx) / n_train),
                "val_target_mean": float(fold_target.mean()),
                "val_target_median": float(fold_target.median()),
                "val_target_min": int(fold_target.min()),
                "val_target_max": int(fold_target.max()),
            }
        )

    if not np.all(val_appearance_counts == 1):
        bad_counts = int(np.sum(val_appearance_counts != 1))
        raise ValueError(
            "Every training row must appear in exactly one CV validation fold; "
            f"{bad_counts} rows violated this invariant."
        )

    return pd.DataFrame(fold_rows)


def _compute_partition_summary(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compute target and missingness summary statistics across full dataset and splits."""
    total_rows = len(full_df)
    rows: list[dict[str, Any]] = []
    for label, part_df in (
        ("full_cleaned", full_df),
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ):
        target = part_df[target_col]
        rows.append(
            {
                "partition": label,
                "row_count": int(len(part_df)),
                "proportion": float(len(part_df) / total_rows),
                "seats_missing": int(part_df["seats"].isna().sum()),
                "min_inr": int(target.min()),
                "q25_inr": float(target.quantile(0.25)),
                "median_inr": float(target.median()),
                "mean_inr": float(target.mean()),
                "q75_inr": float(target.quantile(0.75)),
                "max_inr": int(target.max()),
                "std_inr": float(target.std(ddof=1)),
                "skewness": float(target.skew()),
            }
        )
    return pd.DataFrame(rows)


def _compute_bin_distribution_summary(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact per-quantile-bin counts and proportions across full and split partitions."""
    bin_labels = (
        manifest_df[["price_bin", "price_bin_label"]]
        .drop_duplicates()
        .sort_values("price_bin")
        .reset_index(drop=True)
    )
    total_per_bin = manifest_df.groupby("price_bin").size().rename("full_count")
    summary = bin_labels.merge(total_per_bin, on="price_bin", how="left")
    summary["full_pct"] = summary["full_count"] / float(len(manifest_df)) * 100.0

    for part in ALLOWED_PARTITIONS:
        part_df = manifest_df.loc[manifest_df["partition"] == part]
        part_total = max(len(part_df), 1)
        part_counts = part_df.groupby("price_bin").size().rename(f"{part}_count")
        summary = summary.merge(part_counts, on="price_bin", how="left")
        summary[f"{part}_count"] = summary[f"{part}_count"].fillna(0).astype("int64")
        summary[f"{part}_pct"] = summary[f"{part}_count"] / float(part_total) * 100.0

    return summary


def validate_split_integrity(
    source_df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    *,
    expected_proportions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    proportion_tolerance: float = 0.02,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Run exhaustive split integrity, coverage, proportion, and leakage assertions."""
    validate_splitting_input(source_df, target_col=target_col)
    validate_split_proportions(*expected_proportions)
    validate_required_columns(manifest_df, MANIFEST_COLUMNS)

    for part_name, part_df in (
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ):
        validate_dataframe_non_empty(part_df, name=f"{part_name}_df")
        validate_required_columns(part_df, SPLIT_OUTPUT_COLUMNS)
        if list(part_df.columns) != list(SPLIT_OUTPUT_COLUMNS):
            raise ValueError(
                f"Partition '{part_name}' columns mismatch: "
                f"expected {list(SPLIT_OUTPUT_COLUMNS)}, got {list(part_df.columns)}."
            )
        validate_target_series(part_df[target_col], name=f"{part_name}.{target_col}")
        if (part_df[target_col] <= 0).any():
            raise ValueError(f"Partition '{part_name}' contains non-positive target values.")

        predictors = get_model_predictor_columns(part_df, target_col=target_col)
        if predictors != list(DOMAIN_FEATURE_COLUMNS):
            raise ValueError(
                f"Partition '{part_name}' predictors mismatch: "
                f"expected {list(DOMAIN_FEATURE_COLUMNS)}, got {predictors}."
            )
        assert_no_diagnostic_or_target_leakage(predictors, target_col=target_col)

        if part_df[RECORD_ID_COLUMN].isna().any() or (
            part_df[RECORD_ID_COLUMN].nunique() != len(part_df)
        ):
            raise ValueError(f"Partition '{part_name}' contains missing or duplicate record_ids.")

    train_ids = set(train_df[RECORD_ID_COLUMN].astype(str))
    val_ids = set(validation_df[RECORD_ID_COLUMN].astype(str))
    test_ids = set(test_df[RECORD_ID_COLUMN].astype(str))

    if train_ids.intersection(val_ids):
        raise ValueError("Train and validation partitions share overlapping record_ids.")
    if train_ids.intersection(test_ids):
        raise ValueError("Train and test partitions share overlapping record_ids.")
    if val_ids.intersection(test_ids):
        raise ValueError("Validation and test partitions share overlapping record_ids.")

    if manifest_df[RECORD_ID_COLUMN].isna().any() or (
        manifest_df[RECORD_ID_COLUMN].nunique() != len(manifest_df)
    ):
        raise ValueError("Manifest contains missing or duplicate record_ids.")

    manifest_partitions = set(manifest_df["partition"].astype(str).unique())
    if not manifest_partitions.issubset(set(ALLOWED_PARTITIONS)):
        raise ValueError(f"Manifest has invalid partition labels: {sorted(manifest_partitions)}.")

    expected_ids = generate_deterministic_record_ids(source_df)
    expected_id_set = set(expected_ids.astype(str))
    union_ids = train_ids | val_ids | test_ids
    manifest_id_set = set(manifest_df[RECORD_ID_COLUMN].astype(str))

    if union_ids != expected_id_set:
        raise ValueError(
            "Union of train/validation/test record_ids does not equal the cleaned dataset."
        )
    if manifest_id_set != expected_id_set:
        raise ValueError("Manifest record_ids do not cover the complete cleaned dataset.")

    # Check manifest per-partition alignment and exact target match.
    for part_name, part_df in (
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ):
        sub_manifest = manifest_df.loc[manifest_df["partition"] == part_name]
        if set(sub_manifest[RECORD_ID_COLUMN].astype(str)) != set(
            part_df[RECORD_ID_COLUMN].astype(str)
        ):
            raise ValueError(f"Manifest partition '{part_name}' does not match split file IDs.")

    # Verify exact row-by-row content reconstruction against source_df (including INR target).
    source_with_id = source_df.copy(deep=True)
    source_with_id.insert(0, RECORD_ID_COLUMN, expected_ids.to_numpy())
    source_sorted = source_with_id.sort_values(RECORD_ID_COLUMN).reset_index(drop=True)

    recombined = pd.concat([train_df, validation_df, test_df], ignore_index=True)
    recombined_sorted = (
        recombined.loc[:, list(SPLIT_OUTPUT_COLUMNS)]
        .sort_values(RECORD_ID_COLUMN)
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(recombined_sorted, source_sorted, check_dtype=True)

    # Verify manifest selling_price values match source_with_id 1:1 on record_id.
    manifest_target_aligned = (
        manifest_df[[RECORD_ID_COLUMN, target_col]]
        .sort_values(RECORD_ID_COLUMN)
        .reset_index(drop=True)
    )
    pd.testing.assert_series_equal(
        manifest_target_aligned[target_col],
        source_sorted[target_col],
        check_dtype=True,
    )

    # Verify partition proportions lie within tolerance of requested ratios.
    n_total = len(source_df)
    actual_props = (
        len(train_df) / n_total,
        len(validation_df) / n_total,
        len(test_df) / n_total,
    )
    for label, actual, target in zip(
        ALLOWED_PARTITIONS, actual_props, expected_proportions, strict=True
    ):
        max_allowed_diff = max(proportion_tolerance, 1.0 / n_total + 1e-9)
        if abs(actual - target) > max_allowed_diff:
            raise ValueError(
                f"Partition '{label}' proportion {actual:.4f} deviates from target {target:.4f} "
                f"by more than {max_allowed_diff:.4f}."
            )

    # Confirm zero imputation occurred on seats.
    if int(recombined["seats"].isna().sum()) != int(source_df["seats"].isna().sum()):
        raise ValueError("Missing count in 'seats' changed during Phase 04 splitting!")

    return {
        "validation_passed": True,
        "total_rows": int(n_total),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "train_proportion": float(actual_props[0]),
        "validation_proportion": float(actual_props[1]),
        "test_proportion": float(actual_props[2]),
        "unique_record_ids": int(len(expected_id_set)),
        "predictor_columns": list(DOMAIN_FEATURE_COLUMNS),
        "excluded_diagnostic_columns": list(DQ_FLAG_COLUMNS),
        "seats_nan_preserved": int(recombined["seats"].isna().sum()),
        "inr_target_dtype": str(recombined[target_col].dtype),
    }


def validate_saved_split_files(
    cleaned_csv_path: Path | str,
    train_path: Path | str,
    validation_path: Path | str,
    test_path: Path | str,
    manifest_path: Path | str,
    *,
    expected_proportions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, Any]:
    """Reload persisted Phase 04 CSVs from disk and validate integrity and reproducibility."""
    source_df = load_csv_data(cleaned_csv_path)
    train_df = load_csv_data(train_path)
    validation_df = load_csv_data(validation_path)
    test_df = load_csv_data(test_path)
    manifest_df = load_csv_data(manifest_path)

    return validate_split_integrity(
        source_df=source_df,
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        manifest_df=manifest_df,
        expected_proportions=expected_proportions,
    )


def split_cleaned_dataset(
    df: pd.DataFrame,
    *,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    stage_b_random_state: int | None = None,
    stratify_by_price_quantile: bool = True,
    n_price_quantiles: int = 10,
    n_cv_splits: int = 5,
    cv_shuffle: bool = True,
    cv_random_state: int = 42,
    target_col: str = TARGET_COLUMN,
) -> SplitArtifacts:
    """Split cleaned CarDekho records deterministically into train/validation/test partitions."""
    validate_splitting_input(df, target_col=target_col)
    validate_split_proportions(train_size, val_size, test_size)

    resolved_stage_b_seed = random_state if stage_b_random_state is None else stage_b_random_state
    working = df.copy(deep=True).reset_index(drop=True)
    record_ids = generate_deterministic_record_ids(working)
    working.insert(0, RECORD_ID_COLUMN, record_ids.to_numpy())

    if stratify_by_price_quantile:
        binning = compute_price_quantile_bins(
            working[target_col],
            initial_n_bins=n_price_quantiles,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_state=random_state,
        )
        stratify_stage_a = binning.bin_ids
    else:
        dummy_codes = pd.Series(0, index=working.index, name="price_bin", dtype="int64")
        dummy_labels = pd.Series("unstratified", index=working.index, name="price_bin_label")
        bin_counts = pd.DataFrame(
            {
                "price_bin": [0],
                "price_bin_label": ["unstratified"],
                "count": [int(len(working))],
                "proportion": [1.0],
            }
        )
        history = pd.DataFrame(
            [
                {
                    "attempted_q": 0,
                    "effective_bins": 1,
                    "min_bin_count": int(len(working)),
                    "min_stage_b_count": int(len(working)),
                    "accepted": True,
                    "reason": "Stratification disabled explicitly by caller.",
                }
            ]
        )
        binning = QuantileBinningResult(
            bin_ids=dummy_codes,
            bin_intervals=dummy_labels,
            requested_n_bins=n_price_quantiles,
            final_n_bins=1,
            bin_counts=bin_counts,
            inspection_history=history,
        )
        stratify_stage_a = None

    # Stage A: 70% training vs 30% temporary holdout
    train_raw, holdout_raw = train_test_split(
        working,
        train_size=train_size,
        random_state=random_state,
        stratify=stratify_stage_a,
    )

    # Stage B: 30% temporary holdout split equally (or per ratio) into validation & test
    holdout_test_fraction = float(test_size) / (float(val_size) + float(test_size))
    stratify_stage_b = (
        binning.bin_ids.loc[holdout_raw.index] if stratify_stage_a is not None else None
    )
    validation_raw, test_raw = train_test_split(
        holdout_raw,
        test_size=holdout_test_fraction,
        random_state=resolved_stage_b_seed,
        stratify=stratify_stage_b,
    )

    # Build partition assignment lookup preserving original source_row_index ordering in manifest
    partition_lookup = pd.Series(index=working.index, dtype="object")
    partition_lookup.loc[train_raw.index] = "train"
    partition_lookup.loc[validation_raw.index] = "validation"
    partition_lookup.loc[test_raw.index] = "test"

    manifest_df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: working[RECORD_ID_COLUMN].astype(str),
            "source_row_index": np.arange(len(working), dtype="int64"),
            "partition": partition_lookup.astype(str),
            "price_bin": binning.bin_ids.astype("int64"),
            "price_bin_label": binning.bin_intervals.astype(str),
            TARGET_COLUMN: working[target_col].astype("int64"),
        }
    )

    train_df = train_raw.reset_index(drop=True)
    validation_df = validation_raw.reset_index(drop=True)
    test_df = test_raw.reset_index(drop=True)

    cv_splitter = create_training_cv_splitter(
        train_df,
        n_splits=n_cv_splits,
        shuffle=cv_shuffle,
        random_state=cv_random_state,
    )
    cv_folds_summary = validate_cv_splits(
        train_df,
        cv_splitter,
        validation_df=validation_df,
        test_df=test_df,
        target_col=target_col,
    )

    validation_summary = validate_split_integrity(
        source_df=df,
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        manifest_df=manifest_df,
        expected_proportions=(train_size, val_size, test_size),
        target_col=target_col,
    )

    partition_summary = _compute_partition_summary(
        df,
        train_df,
        validation_df,
        test_df,
        target_col=target_col,
    )
    bin_distribution_summary = _compute_bin_distribution_summary(manifest_df)

    logger.info(
        "Phase 04 split complete: train=%d (%.2f%%), validation=%d (%.2f%%), test=%d (%.2f%%), "
        "price_bins=%d, cv_folds=%d.",
        len(train_df),
        validation_summary["train_proportion"] * 100.0,
        len(validation_df),
        validation_summary["validation_proportion"] * 100.0,
        len(test_df),
        validation_summary["test_proportion"] * 100.0,
        binning.final_n_bins,
        n_cv_splits,
    )

    return SplitArtifacts(
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        manifest_df=manifest_df,
        binning=binning,
        cv_splitter=cv_splitter,
        cv_folds_summary=cv_folds_summary,
        partition_summary=partition_summary,
        bin_distribution_summary=bin_distribution_summary,
        validation_summary=validation_summary,
        stage_a_random_state=random_state,
        stage_b_random_state=resolved_stage_b_seed,
    )


def _format_markdown_table(df: pd.DataFrame, float_digits: int = 2) -> str:
    """Format a small summary DataFrame as a clean GitHub-flavored Markdown table."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        cells: list[str] = []
        for val in row:
            if isinstance(val, float | np.floating):
                cells.append(f"{float(val):,.{float_digits}f}")
            elif isinstance(val, int | np.integer):
                cells.append(f"{int(val):,}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_split_report(
    *,
    cleaned_path: Path,
    cleaned_sha256: str,
    raw_sha256: str | None,
    artifacts: SplitArtifacts,
    cfg: AppConfig,
) -> str:
    """Render the Phase 04 `reports/split_report.md` summary from verified artifacts."""
    total_rows = artifacts.validation_summary["total_rows"]
    train_rows = artifacts.validation_summary["train_rows"]
    val_rows = artifacts.validation_summary["validation_rows"]
    test_rows = artifacts.validation_summary["test_rows"]

    part_table = _format_markdown_table(artifacts.partition_summary, float_digits=2)
    bin_table = _format_markdown_table(artifacts.bin_distribution_summary, float_digits=2)
    cv_table = _format_markdown_table(artifacts.cv_folds_summary, float_digits=4)

    lines = [
        "# Phase 04 Data Splitting & Preparation Report — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 04 — Train/Validation/Test Splitting and Leakage-Safe Data Preparation",
        f"- **Source Cleaned Dataset:** `{cleaned_path.as_posix()}` (`{total_rows:,} × 17`)",
        f"- **Cleaned Input SHA-256 (Verified Unchanged):** `{cleaned_sha256}`",
        (
            f"- **Raw Dataset SHA-256 (Verified Unchanged):** `{raw_sha256}`"
            if raw_sha256
            else "- **Raw Dataset SHA-256:** Not configured"
        ),
        (
            "- **Target Variable:** `selling_price` in untransformed original Indian Rupees (INR), "
            f"dtype `{artifacts.validation_summary['inr_target_dtype']}`"
        ),
        "",
        "---",
        "",
        "## 1. Partition Counts, Proportions & Seeds",
        "",
        "| Partition | Row Count | Actual % | Target % | Purpose |",
        "|---|---:|---:|---:|---|",
        (
            f"| `train` | {train_rows:,} | "
            f"{artifacts.validation_summary['train_proportion'] * 100:.4f}% | "
            f"{cfg.split.train_size * 100:.2f}% | "
            "Training, 5-fold CV, feature engineering fitting |"
        ),
        (
            f"| `validation` | {val_rows:,} | "
            f"{artifacts.validation_summary['validation_proportion'] * 100:.4f}% | "
            f"{cfg.split.val_size * 100:.2f}% | "
            "Model comparison and hyperparameter selection |"
        ),
        (
            f"| `test` | {test_rows:,} | "
            f"{artifacts.validation_summary['test_proportion'] * 100:.4f}% | "
            f"{cfg.split.test_size * 100:.2f}% | "
            "Strictly locked untouched holdout for final Phase 07 evaluation |"
        ),
        (
            f"| **Total** | **{total_rows:,}** | **100.0000%** | **100.00%** | "
            "Full cleaned dataset coverage |"
        ),
        "",
        (
            "- **Two-Stage Stratified Split Seeds:** Stage A (`70/30` train vs. holdout) "
            f"`random_state={artifacts.stage_a_random_state}`; Stage B (`50/50` validation vs. "
            f"test of holdout) `random_state={artifacts.stage_b_random_state}`."
        ),
        (
            "- **Stratification Method:** `pd.qcut(selling_price, q=10, duplicates='drop')` "
            "verified across both stages; "
            f"requested bins = `{artifacts.binning.requested_n_bins}`, "
            f"final effective bins = `{artifacts.binning.final_n_bins}` "
            f"(minimum bin count full = `{int(artifacts.binning.bin_counts['count'].min()):,}`, "
            "minimum holdout stratum = "
            f"`{int(artifacts.binning.inspection_history.iloc[-1]['min_stage_b_count']):,}`)."
        ),
        "",
        "---",
        "",
        "## 2. Target (`selling_price` INR) Summary Statistics per Partition",
        "",
        part_table,
        "",
        (
            "> **Statistical Observation Note:** Stratified quantile binning keeps partition "
            "sizes and price-decile proportions closely balanced, while minor sample-level "
            "differences remain (especially in upper-tail mean, standard deviation, and skewness "
            "driven by rare luxury vehicles up to `39,500,000` INR). Partitions are closely "
            "balanced, not claimed to be statistically identical."
        ),
        "",
        "---",
        "",
        "## 3. Price-Quantile Bin Counts per Partition",
        "",
        bin_table,
        "",
        "---",
        "",
        "## 4. Stable Record Identification & Manifest Traceability",
        "",
        (
            "- **Record ID Method:** Deterministic `cdk_<sha256_prefix_16>` generated by hashing "
            "the canonical pipe-delimited 12-domain-column payload (`brand` through "
            "`selling_price`) plus within-group occurrence counter (`occ`), verified unique across "
            f"all `{artifacts.validation_summary['unique_record_ids']:,}` cleaned rows."
        ),
        (
            "- **Dropped `Unnamed: 0` Policy:** The exported upstream index `Unnamed: 0` "
            "(which had 4,133 gaps in raw data and was dropped in Phase 03) is not used."
        ),
        (
            "- **Non-UUID Guarantee:** No random `uuid4()` or timestamp component is used; "
            "reloading `data/interim/cardekho_cleaned.csv` reproduces identical `record_id` "
            "values and exact splits."
        ),
        (
            "- **Limitation:** Because the dataset lacks an upstream listing primary key, "
            "`record_id` is content-derived from the 12 domain columns (`source_row_index` is "
            "also recorded in `data/processed/split_manifest.csv` for row-position auditing). "
            "If upstream domain values were edited later, content-derived hashes would change."
        ),
        (
            "- **Processed Artifacts (`data/processed/`):** `train.csv`, `validation.csv`, "
            "`test.csv` (18 columns: `record_id` + 17 cleaned columns; zero "
            "imputation/scaling/encoding/target change) and `split_manifest.csv` (`record_id`, "
            "`source_row_index`, `partition`, `price_bin`, `price_bin_label`, `selling_price`)."
        ),
        "",
        "---",
        "",
        "## 5. Training-Only Cross-Validation Configuration",
        "",
        (
            f"- **Splitter:** `sklearn.model_selection.KFold("
            f"n_splits={cfg.cross_validation.n_splits}, "
            f"shuffle={cfg.cross_validation.shuffle}, "
            f"random_state={cfg.cross_validation.random_state})`"
        ),
        (
            f"- **Scope:** Constructed and validated strictly on the `{train_rows:,}` training "
            "records only (`validation` and `test` records excluded)."
        ),
        (
            "- **Coverage Check:** Verified that every training observation appears in "
            f"**exactly one** validation fold (`{train_rows:,} / {train_rows:,}`)."
        ),
        "",
        cv_table,
        "",
        "---",
        "",
        "## 6. Leakage Prevention & Reproducibility Verification",
        "",
        (
            f"- **Approved Predictors (`{len(DOMAIN_FEATURE_COLUMNS)}`):** "
            f"`{', '.join(DOMAIN_FEATURE_COLUMNS)}` (reusing Phase 03 "
            "`DOMAIN_FEATURE_COLUMNS` / `get_model_predictor_columns()` / "
            "`extract_model_predictors()`)."
        ),
        (
            "- **Strictly Excluded Columns:** `selling_price` (target), `record_id` "
            "(identifier), `Unnamed: 0`, `car_name`, and all five `dq_flag_*` columns "
            f"(`{', '.join(DQ_FLAG_COLUMNS)}`), including target-derived "
            "`dq_flag_km_eq_selling_price`."
        ),
        (
            "- **Deferred Operations (Zero Leakage):** `seats` missing values (`2` total "
            "across cleaned data) remain `NaN`; no imputation, feature scaling, encoding, "
            "outlier removal, or model fitting was performed in Phase 04."
        ),
        (
            "- **Reload & Reproducibility Check:** Saved `train.csv`, `validation.csv`, "
            "`test.csv`, and `split_manifest.csv` were reloaded from disk and verified to "
            "reconstruct `cardekho_cleaned.csv` exactly (`assert_frame_equal(..., "
            "check_dtype=True)`) with zero duplicate IDs and zero overlap."
        ),
        "",
        "---",
        "",
        "## 7. Methodological Decisions & Known Limitations",
        "",
        (
            "- **Two-stage `pd.qcut` stratification:** Balances the extreme right skew of "
            "`selling_price` (skewness `~10.11`, max `39.5M` INR) across train/validation/test "
            "without transforming the stored INR target."
        ),
        (
            "- **Known Limitations:** Rare categories in high-cardinality `model` (`120` "
            "distinct values) and rare edge flags (e.g. `4` `Electric` Camry rows, `2` missing "
            "`seats` rows) are not simultaneously stratified because stratification targets "
            "`selling_price` quantiles; unseen/rare categories at fold or validation boundaries "
            "must be handled gracefully by downstream Phase 06 encoders "
            "(`handle_unknown='ignore'` / `CatBoost` / ordinal unknown handling)."
        ),
        "",
    ]
    return "\n".join(lines)


def run_splitting_pipeline(
    config: AppConfig | None = None,
    *,
    cleaned_filename: str = EXPECTED_CLEANED_FILENAME,
    verify_cleaned_sha256: str | None = EXPECTED_CLEANED_SHA256,
) -> SplitPipelineOutputs:
    """Execute the full Phase 04 splitting pipeline, save processed CSVs, and verify reload."""
    cfg = config or load_config()
    setup_logging(
        level=cfg.logging.level,
        log_file=cfg.logging.log_file,
        log_format=cfg.logging.format,
        date_format=cfg.logging.date_format,
    )

    cleaned_path = cfg.data.interim_dir / cleaned_filename
    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"Expected cleaned dataset does not exist: {cleaned_path}. Run Phase 03 cleaning first."
        )

    cleaned_sha256_before = compute_file_sha256(cleaned_path)
    if verify_cleaned_sha256 and cleaned_sha256_before != verify_cleaned_sha256.lower():
        logger.warning(
            "Cleaned CSV SHA-256 (%s) differs from Phase 03 reference (%s).",
            cleaned_sha256_before,
            verify_cleaned_sha256.lower(),
        )

    raw_sha256_before: str | None = None
    if cfg.data.raw_file_path and cfg.data.raw_file_path.exists():
        raw_sha256_before = compute_file_sha256(cfg.data.raw_file_path)
        if raw_sha256_before != EXPECTED_RAW_SHA256:
            raise ValueError(
                f"Raw dataset SHA-256 mismatch: expected {EXPECTED_RAW_SHA256}, "
                f"got {raw_sha256_before}."
            )

    cleaned_df = load_csv_data(cleaned_path)

    artifacts = split_cleaned_dataset(
        cleaned_df,
        train_size=cfg.split.train_size,
        val_size=cfg.split.val_size,
        test_size=cfg.split.test_size,
        random_state=cfg.split.random_state,
        stage_b_random_state=cfg.split.random_state,
        stratify_by_price_quantile=cfg.split.stratify_by_price_quantile,
        n_price_quantiles=cfg.split.n_price_quantiles,
        n_cv_splits=cfg.cross_validation.n_splits,
        cv_shuffle=cfg.cross_validation.shuffle,
        cv_random_state=cfg.cross_validation.random_state,
        target_col=cfg.data.target_column,
    )

    processed_dir = cfg.data.processed_dir
    train_path = save_dataframe(artifacts.train_df, processed_dir / "train.csv", index=False)
    validation_path = save_dataframe(
        artifacts.validation_df, processed_dir / "validation.csv", index=False
    )
    test_path = save_dataframe(artifacts.test_df, processed_dir / "test.csv", index=False)
    manifest_path = save_dataframe(
        artifacts.manifest_df, processed_dir / "split_manifest.csv", index=False
    )

    # Re-validate from persisted CSV files on disk to verify roundtrip reproducibility
    reload_summary = validate_saved_split_files(
        cleaned_csv_path=cleaned_path,
        train_path=train_path,
        validation_path=validation_path,
        test_path=test_path,
        manifest_path=manifest_path,
        expected_proportions=(cfg.split.train_size, cfg.split.val_size, cfg.split.test_size),
    )
    if not reload_summary["validation_passed"]:
        raise AssertionError("Reload validation of saved split files failed.")

    # Verify raw and interim datasets were never mutated
    cleaned_sha256_after = compute_file_sha256(cleaned_path)
    if cleaned_sha256_after != cleaned_sha256_before:
        raise RuntimeError("Interim cleaned dataset SHA-256 changed unexpectedly!")
    if raw_sha256_before is not None and cfg.data.raw_file_path is not None:
        raw_sha256_after = compute_file_sha256(cfg.data.raw_file_path)
        if raw_sha256_after != raw_sha256_before:
            raise RuntimeError("Raw dataset SHA-256 changed unexpectedly!")

    report_path = cfg.artifacts.reports_dir / "split_report.md"
    ensure_directory(report_path.parent)
    report_markdown = build_split_report(
        cleaned_path=cleaned_path.relative_to(cfg.project_root),
        cleaned_sha256=cleaned_sha256_after,
        raw_sha256=raw_sha256_before,
        artifacts=artifacts,
        cfg=cfg,
    )
    report_path.write_text(report_markdown, encoding="utf-8")
    logger.info("Wrote Phase 04 split report to %s", report_path)

    return SplitPipelineOutputs(
        artifacts=artifacts,
        cleaned_csv_path=cleaned_path.resolve(),
        cleaned_sha256=cleaned_sha256_after,
        raw_sha256=raw_sha256_before,
        train_path=train_path,
        validation_path=validation_path,
        test_path=test_path,
        manifest_path=manifest_path,
        report_path=report_path.resolve(),
    )


def main() -> None:
    """CLI entrypoint to run the Phase 04 splitting and manifest pipeline."""
    outputs = run_splitting_pipeline()
    logger.info(
        "Phase 04 splitting complete: train=%d, validation=%d, test=%d -> %s",
        len(outputs.artifacts.train_df),
        len(outputs.artifacts.validation_df),
        len(outputs.artifacts.test_df),
        outputs.manifest_path,
    )


if __name__ == "__main__":
    main()
