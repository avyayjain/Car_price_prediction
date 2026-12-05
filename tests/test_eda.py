"""Unit tests for read-only EDA helper functions in cardekho.eda."""

from __future__ import annotations

import pandas as pd
import pytest

from cardekho.eda import (
    classify_feature_types,
    compute_bivariate_correlations,
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_grouped_target_summary,
    compute_numeric_summary,
    inspect_duplicate_candidates,
)


@pytest.fixture
def synthetic_eda_df() -> pd.DataFrame:
    """Create a small synthetic dataset mirroring CarDekho column roles."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4, 5],
            "brand": ["Maruti", "Maruti", "Hyundai", "Hyundai", "BMW", "Maruti"],
            "vehicle_age": [2, 4, 6, 8, 1, 2],
            "km_driven": [20000, 40000, 60000, 80000, 10000, 20000],
            "selling_price": [600000, 450000, 350000, 250000, 3000000, 600000],
        }
    )


def test_classify_feature_types(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify numerical and categorical feature classification excludes target and IDs."""
    num_cols, cat_cols = classify_feature_types(
        synthetic_eda_df, target_col="selling_price", id_cols=("Unnamed: 0",)
    )
    assert num_cols == ["vehicle_age", "km_driven"]
    assert cat_cols == ["brand"]


def test_compute_numeric_summary(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify summary stats match exact values and leave input unchanged."""
    snapshot = synthetic_eda_df.copy(deep=True)
    summary = compute_numeric_summary(synthetic_eda_df, ["vehicle_age", "selling_price"])
    assert list(summary.index) == ["vehicle_age", "selling_price"]
    assert summary.loc["vehicle_age", "count"] == 6
    assert summary.loc["vehicle_age", "min"] == 1.0
    assert summary.loc["vehicle_age", "max"] == 8.0
    assert summary.loc["selling_price", "median"] == pytest.approx(525000.0)
    pd.testing.assert_frame_equal(synthetic_eda_df, snapshot)


def test_compute_categorical_summary_and_rare_flag(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify category counts, proportions, and rare category flagging."""
    summary = compute_categorical_summary(synthetic_eda_df, "brand", rare_threshold=0.25)
    assert summary.iloc[0]["category"] == "Maruti"
    assert summary.iloc[0]["count"] == 3
    bmw_row = summary[summary["category"] == "BMW"].iloc[0]
    assert bool(bmw_row["is_rare"]) is True


def test_compute_bivariate_correlations(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify Pearson and Spearman correlation computation."""
    corr_df = compute_bivariate_correlations(
        synthetic_eda_df, features=["vehicle_age", "km_driven"], target_col="selling_price"
    )
    assert set(corr_df["feature"]) == {"vehicle_age", "km_driven"}
    assert (corr_df["spearman_rho"] < 0).all()


def test_compute_grouped_target_summary(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify grouped target summary calculates median, IQR, and small-group flags."""
    grouped = compute_grouped_target_summary(
        synthetic_eda_df, group_col="brand", target_col="selling_price", min_group_size=3
    )
    assert grouped.iloc[0]["brand"] == "BMW"
    assert bool(grouped.iloc[0]["small_group_warning"]) is True
    maruti = grouped[grouped["brand"] == "Maruti"].iloc[0]
    assert bool(maruti["small_group_warning"]) is False


def test_compute_correlation_matrix_and_validation(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify correlation matrix symmetry and invalid method handling."""
    mat = compute_correlation_matrix(
        synthetic_eda_df, ["vehicle_age", "km_driven", "selling_price"], method="spearman"
    )
    assert mat.shape == (3, 3)
    assert mat.loc["vehicle_age", "km_driven"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Unsupported correlation method"):
        compute_correlation_matrix(synthetic_eda_df, ["vehicle_age"], method="kendall")


def test_inspect_duplicate_candidates(synthetic_eda_df: pd.DataFrame) -> None:
    """Verify exact vs identifier-excluded duplicate candidate counting."""
    dup_info = inspect_duplicate_candidates(synthetic_eda_df, exclude_cols=("Unnamed: 0",))
    assert dup_info["total_rows"] == 6
    assert dup_info["exact_duplicate_rows"] == 0
    assert dup_info["subset_excess_duplicates"] == 1
    assert dup_info["subset_rows_in_duplicate_groups"] == 2
    assert dup_info["subset_duplicate_group_count"] == 1
