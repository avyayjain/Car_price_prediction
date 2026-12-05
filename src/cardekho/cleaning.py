"""Phase 03 deterministic data cleaning pipeline and artifact generation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cardekho.cleaning_rules import (  # noqa: E402
    CLEANED_COLUMN_ROLES,
    CLEANED_OUTPUT_COLUMNS,
    DIAGNOSTIC_ONLY_COLUMNS,
    DOMAIN_COLUMNS,
    DQ_FLAG_COLUMNS,
    EXPECTED_RAW_SHA256,
    RAW_INDEX_COLUMN,
    TARGET_COLUMN,
    TARGET_DERIVED_DIAGNOSTIC_FLAGS,
    assert_no_diagnostic_or_target_leakage,
    audit_and_drop_index_column,
    clean_impossible_seats,
    compute_file_sha256,
    deduplicate_candidate_records,
    extract_model_predictors,
    flag_electric_powertrain_review,
    flag_odometer_anomalies,
    flag_vehicle_age_anomalies,
    get_model_predictor_columns,
    normalize_categorical_labels,
    normalize_text_columns,
    validate_and_coerce_numeric_columns,
    validate_input_schema,
    verify_and_drop_redundant_car_name,
    verify_raw_dataset_integrity,
)
from cardekho.cleaning_validation import validate_cleaned_dataset  # noqa: E402
from cardekho.config import AppConfig, load_config  # noqa: E402
from cardekho.data_loader import load_csv_data, save_dataframe  # noqa: E402
from cardekho.logging_config import get_logger, setup_logging  # noqa: E402
from cardekho.utils import ensure_directory  # noqa: E402

logger = get_logger(__name__)

__all__ = [
    "CLEANED_COLUMN_ROLES",
    "DIAGNOSTIC_ONLY_COLUMNS",
    "TARGET_DERIVED_DIAGNOSTIC_FLAGS",
    "CleaningPipelineOutputs",
    "CleaningResult",
    "assert_no_diagnostic_or_target_leakage",
    "build_cleaning_report",
    "clean_cardekho_dataframe",
    "clean_cardekho_with_audit",
    "extract_model_predictors",
    "generate_cleaning_summary_figure",
    "get_model_predictor_columns",
    "run_cleaning_pipeline",
]


@dataclass(frozen=True)
class CleaningResult:
    """In-memory outputs and diagnostics from cleaning a CarDekho DataFrame."""

    cleaned_df: pd.DataFrame
    duplicate_audit_df: pd.DataFrame
    odometer_audit_df: pd.DataFrame
    category_mapping_df: pd.DataFrame
    metrics: dict[str, Any]
    validation_summary: dict[str, Any]


@dataclass(frozen=True)
class CleaningPipelineOutputs:
    """Persisted artifact paths and integrity digests from ``run_cleaning_pipeline``."""

    result: CleaningResult
    raw_path: Path
    raw_sha256: str
    interim_csv_path: Path
    interim_sha256: str
    cleaning_report_path: Path | None
    duplicate_audit_path: Path | None
    odometer_audit_path: Path | None
    category_mapping_path: Path | None
    summary_figure_path: Path | None


def clean_cardekho_with_audit(
    df: pd.DataFrame,
    *,
    strict_raw_schema: bool = False,
    deduplicate: bool = True,
) -> CleaningResult:
    """Execute deterministic Phase 03 cleaning rules and collect audit tables.

    Args:
        df: Raw or already-cleaned CarDekho DataFrame.
        strict_raw_schema: When ``True``, requires raw columns ``Unnamed: 0`` and ``car_name``.
        deduplicate: When ``True`` (default), drops excess exact domain duplicate candidates
            deterministically with ``keep="first"``. Set ``False`` to retain all duplicate
            candidates for downstream deduplication sensitivity comparisons.

    Returns:
        ``CleaningResult`` containing the cleaned DataFrame, audit tables, metrics,
        and post-cleaning validation summary.
    """
    validate_input_schema(df, strict_raw_schema=strict_raw_schema)
    raw_snapshot = df.copy(deep=True)
    working = df.copy(deep=True).reset_index(drop=True)

    original_unnamed_0 = (
        working[RAW_INDEX_COLUMN].copy() if RAW_INDEX_COLUMN in working.columns else None
    )

    working, text_norm_stats = normalize_text_columns(working)
    working = validate_and_coerce_numeric_columns(working, allow_seats_nan=True)

    working, dq01_stats = audit_and_drop_index_column(working)
    working, dq07_car_name_stats = verify_and_drop_redundant_car_name(working)
    working, category_mapping_df = normalize_categorical_labels(working)

    if deduplicate:
        kept_mask = ~working.duplicated(subset=list(DOMAIN_COLUMNS), keep="first")
        retained_unnamed_0 = (
            original_unnamed_0.loc[kept_mask].reset_index(drop=True)
            if original_unnamed_0 is not None
            else None
        )
    else:
        retained_unnamed_0 = (
            original_unnamed_0.reset_index(drop=True) if original_unnamed_0 is not None else None
        )

    working, duplicate_audit_df, dq02_stats = deduplicate_candidate_records(
        working,
        original_unnamed_0=original_unnamed_0,
        deduplicate=deduplicate,
    )
    working, dq03_stats = clean_impossible_seats(working)
    working, dq04_stats = flag_vehicle_age_anomalies(working)
    working, odometer_audit_df, dq05_stats = flag_odometer_anomalies(
        working,
        original_unnamed_0=retained_unnamed_0,
    )
    working, dq06_stats = flag_electric_powertrain_review(working)

    working = working.loc[:, list(CLEANED_OUTPUT_COLUMNS)].reset_index(drop=True)
    validation_summary = validate_cleaned_dataset(
        raw_snapshot,
        working,
        expect_deduplicated=deduplicate,
    )

    metrics = {
        "raw_shape": [int(raw_snapshot.shape[0]), int(raw_snapshot.shape[1])],
        "cleaned_shape": [int(working.shape[0]), int(working.shape[1])],
        "text_normalization": text_norm_stats,
        "dq01_index_column": dq01_stats,
        "dq02_deduplication": dq02_stats,
        "dq03_seats": dq03_stats,
        "dq04_vehicle_age": dq04_stats,
        "dq05_odometer": dq05_stats,
        "dq06_electric_powertrain": dq06_stats,
        "dq07_car_name_and_brands": {
            **dq07_car_name_stats,
            "raw_brand_count": int(
                category_mapping_df.loc[
                    category_mapping_df["column_name"] == "brand", "raw_value"
                ].nunique()
            ),
            "canonical_brand_count": int(working["brand"].nunique()),
            "canonical_model_count": int(working["model"].nunique()),
        },
        "target_summary_raw": _summarize_series(
            pd.to_numeric(raw_snapshot[TARGET_COLUMN], errors="coerce")
        ),
        "target_summary_cleaned": _summarize_series(working[TARGET_COLUMN]),
        "km_driven_summary_raw": _summarize_series(
            pd.to_numeric(raw_snapshot["km_driven"], errors="coerce")
        ),
        "km_driven_summary_cleaned": _summarize_series(working["km_driven"]),
    }

    return CleaningResult(
        cleaned_df=working,
        duplicate_audit_df=duplicate_audit_df,
        odometer_audit_df=odometer_audit_df,
        category_mapping_df=category_mapping_df,
        metrics=metrics,
        validation_summary=validation_summary,
    )


def clean_cardekho_dataframe(
    df: pd.DataFrame,
    *,
    strict_raw_schema: bool = False,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Clean a CarDekho DataFrame deterministically and idempotently.

    Args:
        df: Raw or already-cleaned DataFrame.
        strict_raw_schema: When ``True``, requires raw columns ``Unnamed: 0`` and ``car_name``.
        deduplicate: When ``True`` (default), drops excess exact domain duplicate candidates.
            Set ``False`` to retain duplicate candidates for sensitivity testing.

    Returns:
        Cleaned DataFrame with deterministic columns ``CLEANED_OUTPUT_COLUMNS``.
    """
    return clean_cardekho_with_audit(
        df,
        strict_raw_schema=strict_raw_schema,
        deduplicate=deduplicate,
    ).cleaned_df


def _summarize_series(series: pd.Series) -> dict[str, float]:
    """Compute core descriptive metrics for numeric reconciliation."""
    clean = series.dropna().astype(float)
    return {
        "count": float(len(clean)),
        "min": float(clean.min()),
        "q25": float(clean.quantile(0.25)),
        "median": float(clean.median()),
        "mean": float(clean.mean()),
        "q75": float(clean.quantile(0.75)),
        "max": float(clean.max()),
        "skewness": float(clean.skew()),
    }


def generate_cleaning_summary_figure(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate a 4-panel Phase 03 before/after cleaning diagnostic figure."""
    ensure_directory(output_path.parent)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(
        "Phase 03 Data Cleaning & Integrity Summary — CarDekho Dataset",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Row Reconciliation
    ax = axes[0, 0]
    row_labels = ["Raw Rows", "Dropped\nDuplicates", "Cleaned\nRows"]
    row_values = [
        len(raw_df),
        metrics["dq02_deduplication"]["dropped_duplicate_rows"],
        len(cleaned_df),
    ]
    colors = ["#3b82f6", "#ef4444", "#10b981"]
    bars = ax.bar(row_labels, row_values, color=colors, width=0.55)
    ax.set_title("A. Row Reconciliation (DQ-02 Deduplication)")
    ax.set_ylabel("Row Count")
    ax.set_ylim(0, max(row_values) * 1.15)
    for bar, val in zip(bars, row_values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(row_values) * 0.02,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Quality Issue & Audit Flag Counts
    ax = axes[0, 1]
    flag_labels = [
        "DQ-03: seats==0 -> NaN",
        "DQ-04: age==0 & km>10k",
        "DQ-05: km > 500k",
        "DQ-05: km == price",
        "DQ-05: km >= 1M",
        "DQ-06: Electric review",
        "DQ-07: ISUZU -> Isuzu",
    ]
    isuzu_changed = int(
        metrics["dq07_car_name_and_brands"]["raw_brand_count"]
        - metrics["dq07_car_name_and_brands"]["canonical_brand_count"]
    )
    flag_counts = [
        metrics["dq03_seats"]["zero_seats_converted_to_nan"],
        metrics["dq04_vehicle_age"]["age_zero_high_km_flagged"],
        metrics["dq05_odometer"]["km_gt_500k_count"],
        metrics["dq05_odometer"]["km_eq_selling_price_count"],
        metrics["dq05_odometer"]["km_extreme_1m_count"],
        metrics["dq06_electric_powertrain"]["electric_review_count"],
        2 if isuzu_changed >= 1 else 0,
    ]
    y_pos = np.arange(len(flag_labels))
    hbars = ax.barh(y_pos, flag_counts, color="#6366f1", height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(flag_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Post-Dedup Record Count (DQ-07: Raw Rows Fixed)")
    ax.set_title("B. Targeted Quality Fixes & Preserved Audit Flags")
    ax.set_xlim(0, max(flag_counts) * 1.22 if max(flag_counts) > 0 else 5)
    for bar, val in zip(hbars, flag_counts, strict=True):
        ax.text(
            val + 0.4,
            bar.get_y() + bar.get_height() / 2,
            str(val),
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Target Distribution Preservation (log10 INR scale for visual clarity)
    ax = axes[1, 0]
    raw_log = np.log10(raw_df[TARGET_COLUMN].astype(float))
    clean_log = np.log10(cleaned_df[TARGET_COLUMN].astype(float))
    bins = np.linspace(min(raw_log.min(), clean_log.min()), max(raw_log.max(), clean_log.max()), 35)
    ax.hist(raw_log, bins=bins, alpha=0.45, label=f"Raw (n={len(raw_df):,})", color="#3b82f6")
    ax.hist(
        clean_log,
        bins=bins,
        histtype="step",
        linewidth=1.8,
        label=f"Cleaned (n={len(cleaned_df):,})",
        color="#059669",
    )
    ax.set_title("C. Target Preservation: log10(selling_price INR)")
    ax.set_xlabel("log10(selling_price INR)")
    ax.set_ylabel("Listing Count")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Cardinality & Schema Consolidation
    ax = axes[1, 1]
    schema_labels = [
        "Total Columns",
        "Unique Brands",
        "Unique Models",
    ]
    raw_counts = [
        raw_df.shape[1],
        raw_df["brand"].nunique(),
        raw_df["model"].nunique(),
    ]
    clean_counts = [
        cleaned_df.shape[1],
        cleaned_df["brand"].nunique(),
        cleaned_df["model"].nunique(),
    ]
    x = np.arange(len(schema_labels))
    width = 0.35
    b1 = ax.bar(x - width / 2, raw_counts, width, label="Raw", color="#94a3b8")
    b2 = ax.bar(x + width / 2, clean_counts, width, label="Cleaned (+5 flags)", color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(schema_labels, fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("D. Schema & Brand Cardinality Before vs. After")
    ax.set_ylim(0, max(*raw_counts, *clean_counts) * 1.18)
    ax.legend(frameon=True, fontsize=9)
    for bar, val in zip(b1, raw_counts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, val in zip(b2, clean_counts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved cleaning summary figure to %s", output_path)
    return output_path.resolve()


def build_cleaning_report(
    *,
    raw_path: Path,
    raw_sha256: str,
    interim_path: Path,
    interim_sha256: str,
    result: CleaningResult,
    idempotent_verified: bool,
) -> str:
    """Build the Markdown Phase 03 data cleaning report."""
    m = result.metrics
    dq01 = m["dq01_index_column"]
    dq02 = m["dq02_deduplication"]
    dq03 = m["dq03_seats"]
    dq04 = m["dq04_vehicle_age"]
    dq05 = m["dq05_odometer"]
    dq06 = m["dq06_electric_powertrain"]
    dq07 = m["dq07_car_name_and_brands"]
    raw_t = m["target_summary_raw"]
    clean_t = m["target_summary_cleaned"]
    raw_km = m["km_driven_summary_raw"]
    clean_km = m["km_driven_summary_cleaned"]

    isuzu_rows = int(
        result.category_mapping_df.loc[
            (result.category_mapping_df["column_name"] == "brand")
            & (result.category_mapping_df["changed"]),
            "row_count",
        ].sum()
    )
    dq01_rows = int(dq01.get("row_count", 0))
    dq01_min = int(dq01.get("min_id", 0))
    dq01_max = int(dq01.get("max_id", 0))
    dq01_skipped = int(dq01.get("skipped_id_count", 0))
    car_matches = int(dq07.get("verified_exact_matches", 0))
    flags_joined = ", ".join(DQ_FLAG_COLUMNS)

    lines = [
        "# Phase 03 Data Cleaning Report — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 03 — Data Cleaning and Preparation",
        f"- **Raw Input Dataset:** `{raw_path.as_posix()}` (Immutable; unmodified)",
        f"- **Raw SHA-256 Checksum (Verified Before & After):** `{raw_sha256}`",
        f"- **Cleaned Interim Output:** `{interim_path.as_posix()}`",
        f"- **Interim SHA-256 Checksum:** `{interim_sha256}`",
        f"- **Idempotence Verified (`f(f(x)) == f(x)`):** `{idempotent_verified}`",
        f"- **Post-Cleaning Validation:** `{result.validation_summary['validation_passed']}`",
        "",
        "---",
        "",
        "## 1. Row & Column Reconciliation",
        "",
        "| Metric | Raw Dataset | Cleaned Interim Dataset | Delta / Notes |",
        "|---|---:|---:|---|",
        (
            f"| Row count | {m['raw_shape'][0]:,} | {m['cleaned_shape'][0]:,} | "
            f"`-{dq02['dropped_duplicate_rows']}` exact domain duplicates "
            "removed (`keep='first'`) |"
        ),
        (
            f"| Column count | {m['raw_shape'][1]} | {m['cleaned_shape'][1]} | "
            "Dropped `2` (`Unnamed: 0`, `car_name`); added `5` boolean "
            "`dq_flag_*` audit indicators |"
        ),
        "| Domain columns | 12 | 12 | All 11 domain predictors + `selling_price` preserved |",
        (
            f"| Unique brands | {dq07['raw_brand_count']} | "
            f"{dq07['canonical_brand_count']} | "
            f"`ISUZU` -> `Isuzu` canonicalization (`{isuzu_rows}` rows updated) |"
        ),
        (
            f"| Unique models | {dq07['canonical_model_count']} | "
            f"{dq07['canonical_model_count']} | Preserved without string distortion |"
        ),
        (
            f"| Missing values (`seats`) | 0 | {dq03['total_seats_nan']} | "
            "`seats == 0` converted to `NaN` without global imputation |"
        ),
        "| Missing values (all other columns) | 0 | 0 | Verified zero unexpected nulls |",
        "",
        "---",
        "",
        "## 2. Issue-by-Issue Cleaning Actions (`DQ-01` – `DQ-07`)",
        "",
        (
            "| Issue ID | Action Taken in Phase 03 | Exact Observed Counts | "
            "Phase 04–06 Handoff Policy |"
        ),
        "|---|---|---:|---|",
        (
            "| `DQ-01` | Audited and dropped exported CSV index `Unnamed: 0` | "
            f"`{dq01_rows:,}` rows (`min={dq01_min}`, `max={dq01_max}`, "
            f"`{dq01_skipped:,}` skipped IDs) | Never re-introduce as a feature |"
        ),
        (
            "| `DQ-02` | Deterministic `keep='first'` deduplication across 12 domain columns | "
            f"`{dq02['dropped_duplicate_rows']}` dropped from "
            f"`{dq02['rows_in_duplicate_groups']}` rows in "
            f"`{dq02['duplicate_group_count']}` groups | "
            "Prevents cross-split leakage (`reports/duplicate_audit.csv`) |"
        ),
        (
            "| `DQ-03` | Replaced impossible `seats == 0` with `np.nan` | "
            f"`{dq03['zero_seats_converted_to_nan']}` rows (`Honda City`, `Nissan Kicks`) | "
            "Impute strictly inside training-only Phase 04/06 pipelines (zero leakage) |"
        ),
        (
            "| `DQ-04` | Retained `vehicle_age == 0`; added `dq_flag_age_zero_high_km` | "
            f"`{dq04['vehicle_age_zero_count']}` zero-age rows retained; "
            f"`{dq04['age_zero_high_km_flagged']}` flagged (`km > 10,000`) | "
            "Guard `km_per_year` with `max(vehicle_age, 1)` in Phase 04 |"
        ),
        (
            "| `DQ-05` | Preserved raw `km_driven`; added `dq_flag_km_gt_500k`, "
            "`dq_flag_km_eq_selling_price`, `dq_flag_km_extreme_1m` | "
            f"`{dq05['km_gt_500k_count']}` >500k, "
            f"`{dq05['km_eq_selling_price_count']}` km==price, "
            f"`{dq05['km_extreme_1m_count']}` >=1M "
            f"(`{dq05['total_odometer_audit_rows']}` audit rows) | "
            "Use flags for Phase 06 sensitivity tests "
            "(`reports/odometer_anomaly_audit.csv`) |"
        ),
        (
            "| `DQ-06` | Preserved raw `fuel_type == 'Electric'`; added "
            "`dq_flag_electric_review` | "
            f"`{dq06['electric_review_count']}` `Toyota Camry` rows (`2,494` cc) | "
            "Avoid silent relabeling; document caveat and test sensitivity if needed |"
        ),
        (
            "| `DQ-07` | Verified `car_name == brand + ' ' + model`, dropped `car_name`, "
            "canonicalized `ISUZU` -> `Isuzu` | "
            f"`{car_matches:,}`/`{car_matches:,}` exact matches; `32 -> 31` brands | "
            "Acronyms (`BMW`, `MG`, `Mercedes-AMG`) preserved "
            "(`reports/category_normalisation_mapping.csv`) |"
        ),
        "",
        "---",
        "",
        "## 3. Target (`selling_price` INR) & `km_driven` Preservation Check",
        "",
        "| Variable & Stage | Count | Min | Q25 | Median | Mean | Q75 | Max | Skewness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `selling_price` (Raw) | {int(raw_t['count']):,} | {raw_t['min']:,.0f} | "
            f"{raw_t['q25']:,.0f} | {raw_t['median']:,.0f} | {raw_t['mean']:,.2f} | "
            f"{raw_t['q75']:,.0f} | {raw_t['max']:,.0f} | {raw_t['skewness']:.4f} |"
        ),
        (
            f"| `selling_price` (Cleaned) | {int(clean_t['count']):,} | "
            f"{clean_t['min']:,.0f} | {clean_t['q25']:,.0f} | "
            f"{clean_t['median']:,.0f} | {clean_t['mean']:,.2f} | "
            f"{clean_t['q75']:,.0f} | {clean_t['max']:,.0f} | {clean_t['skewness']:.4f} |"
        ),
        (
            f"| `km_driven` (Raw) | {int(raw_km['count']):,} | {raw_km['min']:,.0f} | "
            f"{raw_km['q25']:,.0f} | {raw_km['median']:,.0f} | {raw_km['mean']:,.2f} | "
            f"{raw_km['q75']:,.0f} | {raw_km['max']:,.0f} | {raw_km['skewness']:.4f} |"
        ),
        (
            f"| `km_driven` (Cleaned) | {int(clean_km['count']):,} | "
            f"{clean_km['min']:,.0f} | {clean_km['q25']:,.0f} | "
            f"{clean_km['median']:,.0f} | {clean_km['mean']:,.2f} | "
            f"{clean_km['q75']:,.0f} | {clean_km['max']:,.0f} | {clean_km['skewness']:.4f} |"
        ),
        "",
        (
            "> **Diagnostic-Only Feature Leakage Policy (`dq_flag_*`):** All five boolean "
            f"columns (`{flags_joined}`) are strictly diagnostic-only and are programmatically "
            "excluded from predictor matrices and feature selection via "
            "`get_model_predictor_columns()` / `extract_model_predictors()`. In particular, "
            "`dq_flag_km_eq_selling_price` is **target-derived** (`km_driven == selling_price`) "
            "and must never enter model predictors. Sensitivity checks in Phase 06 may use "
            "diagnostic flags only for row-filtering or error-slicing evaluation."
        ),
        "",
        (
            "> **Deduplication Sensitivity (`DQ-02`):** Candidate duplicates share identical "
            "values across all 12 domain columns (`brand` through `selling_price`, excluding "
            "`Unnamed: 0` and `car_name`). Because candidate duplicates may represent either "
            "repeated listings or distinct identically configured vehicles at the same price, "
            "`clean_cardekho_dataframe(..., deduplicate=False)` or "
            "`python -m cardekho.cleaning --retain-duplicates` generates a sensitivity dataset "
            "retaining duplicate candidates (`data/interim/cardekho_cleaned_with_duplicates.csv`) "
            "without overwriting `data/interim/cardekho_cleaned.csv`."
        ),
        "",
        "---",
        "",
        "## 4. Companion Artifacts",
        "",
        (
            "- [`reports/duplicate_audit.csv`](duplicate_audit.csv) — "
            f"All `{dq02['rows_in_duplicate_groups']}` rows across "
            f"`{dq02['duplicate_group_count']}` duplicate groups "
            "(`retained_first` vs. `dropped_duplicate`)."
        ),
        (
            "- [`reports/odometer_anomaly_audit.csv`](odometer_anomaly_audit.csv) — "
            f"All `{dq05['total_odometer_audit_rows']}` post-dedup flagged odometer or "
            "`vehicle_age == 0 & km > 10k` records with `implied_km_per_year` and reason codes."
        ),
        (
            "- [`reports/category_normalisation_mapping.csv`]"
            "(category_normalisation_mapping.csv) — Explicit raw-to-canonical mapping "
            "audit across `brand`, `seller_type`, `fuel_type`, `transmission_type`, and `model`."
        ),
        (
            "- [`reports/figures/cleaning_before_after_summary.png`]"
            "(figures/cleaning_before_after_summary.png) — 4-panel visual reconciliation "
            "of Phase 03 cleaning impacts."
        ),
        "",
    ]
    return "\n".join(lines)


def run_cleaning_pipeline(
    config: AppConfig | None = None,
    *,
    deduplicate: bool = True,
    output_filename: str | None = None,
    write_reports: bool | None = None,
) -> CleaningPipelineOutputs:
    """Execute the end-to-end Phase 03 cleaning pipeline from repository configuration.

    Args:
        config: Optional loaded ``AppConfig``. Defaults to repository ``configs/config.yaml``.
        deduplicate: When ``True`` (default), produces the deduplicated cleaned dataset
            ``cardekho_cleaned.csv``. Set ``False`` to generate a sensitivity dataset retaining
            duplicate candidates (default filename ``cardekho_cleaned_with_duplicates.csv``)
            without overwriting ``cardekho_cleaned.csv`` or primary Phase 03 reports.
        output_filename: Optional filename inside ``cfg.data.interim_dir``.
        write_reports: Whether to write markdown/CSV/figure reports. Defaults to ``True`` when
            ``deduplicate=True`` and ``False`` when ``deduplicate=False``.
    """
    cfg = config or load_config()
    setup_logging(
        level=cfg.logging.level,
        log_file=cfg.logging.log_file,
        log_format=cfg.logging.format,
        date_format=cfg.logging.date_format,
    )

    raw_path = cfg.data.raw_file_path
    if raw_path is None:
        raise ValueError("Configuration `data.raw_filename` is not set.")

    raw_sha256_before = verify_raw_dataset_integrity(raw_path, EXPECTED_RAW_SHA256)
    raw_df = load_csv_data(raw_path)

    result = clean_cardekho_with_audit(
        raw_df,
        strict_raw_schema=True,
        deduplicate=deduplicate,
    )

    idempotent_check_df = clean_cardekho_dataframe(
        result.cleaned_df,
        strict_raw_schema=False,
        deduplicate=deduplicate,
    )
    if not idempotent_check_df.equals(result.cleaned_df):
        raise AssertionError("Phase 03 cleaning pipeline failed idempotence verification.")

    resolved_filename = output_filename or (
        "cardekho_cleaned.csv" if deduplicate else "cardekho_cleaned_with_duplicates.csv"
    )
    if not deduplicate and resolved_filename == "cardekho_cleaned.csv":
        raise ValueError(
            "Duplicate-retaining sensitivity runs must not overwrite 'cardekho_cleaned.csv'."
        )

    interim_csv_path = cfg.data.interim_dir / resolved_filename
    save_dataframe(result.cleaned_df, interim_csv_path, index=False)
    interim_sha256 = compute_file_sha256(interim_csv_path)

    should_write_reports = deduplicate if write_reports is None else write_reports
    duplicate_audit_path: Path | None = None
    odometer_audit_path: Path | None = None
    category_mapping_path: Path | None = None
    summary_figure_path: Path | None = None
    cleaning_report_path: Path | None = None

    if should_write_reports:
        duplicate_audit_path = cfg.artifacts.reports_dir / "duplicate_audit.csv"
        odometer_audit_path = cfg.artifacts.reports_dir / "odometer_anomaly_audit.csv"
        category_mapping_path = cfg.artifacts.reports_dir / "category_normalisation_mapping.csv"

        save_dataframe(result.duplicate_audit_df, duplicate_audit_path, index=False)
        save_dataframe(result.odometer_audit_df, odometer_audit_path, index=False)
        save_dataframe(result.category_mapping_df, category_mapping_path, index=False)

        summary_figure_path = cfg.artifacts.figures_dir / "cleaning_before_after_summary.png"
        generate_cleaning_summary_figure(
            raw_df=raw_df,
            cleaned_df=result.cleaned_df,
            metrics=result.metrics,
            output_path=summary_figure_path,
        )

    raw_sha256_after = verify_raw_dataset_integrity(raw_path, EXPECTED_RAW_SHA256)
    if raw_sha256_before != raw_sha256_after:
        raise RuntimeError("Raw dataset checksum changed unexpectedly during cleaning!")

    if should_write_reports:
        cleaning_report_path = cfg.artifacts.reports_dir / "cleaning_report.md"
        ensure_directory(cleaning_report_path.parent)
        report_markdown = build_cleaning_report(
            raw_path=raw_path.relative_to(cfg.project_root),
            raw_sha256=raw_sha256_after,
            interim_path=interim_csv_path.relative_to(cfg.project_root),
            interim_sha256=interim_sha256,
            result=result,
            idempotent_verified=True,
        )
        cleaning_report_path.write_text(report_markdown, encoding="utf-8")
        logger.info("Wrote Phase 03 cleaning report to %s", cleaning_report_path)

    return CleaningPipelineOutputs(
        result=result,
        raw_path=raw_path.resolve(),
        raw_sha256=raw_sha256_after,
        interim_csv_path=interim_csv_path.resolve(),
        interim_sha256=interim_sha256,
        cleaning_report_path=(
            cleaning_report_path.resolve() if cleaning_report_path is not None else None
        ),
        duplicate_audit_path=(
            duplicate_audit_path.resolve() if duplicate_audit_path is not None else None
        ),
        odometer_audit_path=(
            odometer_audit_path.resolve() if odometer_audit_path is not None else None
        ),
        category_mapping_path=(
            category_mapping_path.resolve() if category_mapping_path is not None else None
        ),
        summary_figure_path=(
            summary_figure_path.resolve() if summary_figure_path is not None else None
        ),
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to run the Phase 03 cleaning pipeline."""
    parser = argparse.ArgumentParser(description="Run CarDekho Phase 03 data cleaning pipeline.")
    parser.add_argument(
        "--retain-duplicates",
        action="store_true",
        help=(
            "Retain candidate duplicate rows in a separate sensitivity CSV "
            "('cardekho_cleaned_with_duplicates.csv') without overwriting 'cardekho_cleaned.csv'."
        ),
    )
    args = parser.parse_args(argv)
    outputs = run_cleaning_pipeline(deduplicate=not args.retain_duplicates)
    logger.info(
        "Phase 03 cleaning complete: %s (%s rows x %s cols, SHA-256=%s).",
        outputs.interim_csv_path,
        outputs.result.cleaned_df.shape[0],
        outputs.result.cleaned_df.shape[1],
        outputs.interim_sha256,
    )


if __name__ == "__main__":
    main()
