"""Read-only exploratory data analysis (EDA) utilities for the cardekho package.

All functions in this module compute descriptive statistics and summary tables
without mutating, cleaning, filtering, encoding, scaling, or splitting the input DataFrame.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from cardekho.logging_config import get_logger
from cardekho.validation import validate_dataframe_non_empty, validate_required_columns

logger = get_logger(__name__)


def classify_feature_types(
    df: pd.DataFrame,
    target_col: str = "selling_price",
    id_cols: Sequence[str] = ("Unnamed: 0",),
) -> tuple[list[str], list[str]]:
    """Classify predictor columns into numerical and categorical lists.

    Args:
        df: Input DataFrame.
        target_col: Name of the target column to exclude from predictor lists.
        id_cols: Identifier columns to exclude from predictor lists.

    Returns:
        Tuple of ``(numeric_features, categorical_features)``.
    """
    validate_dataframe_non_empty(df, name="eda_dataframe")
    excluded = set(id_cols) | {target_col}
    predictor_cols = [col for col in df.columns if col not in excluded]

    numeric_cols = [col for col in predictor_cols if pd.api.types.is_numeric_dtype(df[col])]
    categorical_cols = [col for col in predictor_cols if col not in numeric_cols]
    logger.debug(
        "Classified predictors: %d numeric, %d categorical (excluded=%s).",
        len(numeric_cols),
        len(categorical_cols),
        sorted(excluded & set(df.columns)),
    )
    return numeric_cols, categorical_cols


def compute_numeric_summary(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Compute comprehensive univariate statistics for numerical columns.

    Args:
        df: Input DataFrame.
        columns: Numerical columns to summarize.

    Returns:
        DataFrame indexed by column name with distributional statistics.
    """
    validate_required_columns(df, columns)
    rows: list[dict[str, object]] = []
    for col in columns:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(f"Column '{col}' must be numeric, got dtype {series.dtype}.")
        non_null = series.dropna().astype(float)
        q25 = float(non_null.quantile(0.25))
        q75 = float(non_null.quantile(0.75))
        rows.append(
            {
                "column": col,
                "count": int(non_null.count()),
                "missing": int(series.isna().sum()),
                "nunique": int(series.nunique(dropna=True)),
                "mean": float(non_null.mean()),
                "std": float(non_null.std(ddof=1)),
                "min": float(non_null.min()),
                "p01": float(non_null.quantile(0.01)),
                "p05": float(non_null.quantile(0.05)),
                "q25": q25,
                "median": float(non_null.median()),
                "q75": q75,
                "p95": float(non_null.quantile(0.95)),
                "p99": float(non_null.quantile(0.99)),
                "max": float(non_null.max()),
                "iqr": q75 - q25,
                "skewness": float(non_null.skew()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def compute_categorical_summary(
    df: pd.DataFrame,
    column: str,
    rare_threshold: float = 0.01,
) -> pd.DataFrame:
    """Compute frequency, proportion, and rarity summary for a categorical column.

    Args:
        df: Input DataFrame.
        column: Categorical column name.
        rare_threshold: Proportion threshold below which a category is flagged as rare.

    Returns:
        DataFrame sorted by descending frequency.
    """
    validate_required_columns(df, [column])
    if not (0.0 < rare_threshold < 1.0):
        raise ValueError(f"rare_threshold must be between 0 and 1, got {rare_threshold}.")

    counts = df[column].value_counts(dropna=False)
    total = len(df)
    proportions = counts / total
    summary = pd.DataFrame(
        {
            "category": counts.index.astype(str),
            "count": counts.to_numpy(dtype=int),
            "proportion": proportions.to_numpy(dtype=float),
            "percentage": (proportions * 100.0).round(3).to_numpy(dtype=float),
            "cumulative_pct": (proportions.cumsum() * 100.0).round(3).to_numpy(dtype=float),
            "is_rare": (proportions < rare_threshold).to_numpy(dtype=bool),
        }
    )
    return summary.reset_index(drop=True)


def compute_bivariate_correlations(
    df: pd.DataFrame,
    features: Sequence[str],
    target_col: str = "selling_price",
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations between numerical features and target.

    Args:
        df: Input DataFrame.
        features: Numerical predictor column names.
        target_col: Continuous target column name.

    Returns:
        DataFrame with Pearson r, Pearson p-value, Spearman rho, and Spearman p-value.
    """
    validate_required_columns(df, [*list(features), target_col])
    target_series = df[target_col].astype(float)

    records: list[dict[str, object]] = []
    for col in features:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Feature '{col}' must be numeric for correlation analysis.")
        pair = df[[col, target_col]].dropna()
        x = pair[col].to_numpy(dtype=float)
        y = pair[target_col].to_numpy(dtype=float)
        if np.std(x) == 0 or np.std(y) == 0:
            pearson_r, pearson_p = float("nan"), float("nan")
            spearman_r, spearman_p = float("nan"), float("nan")
        else:
            pearson_res = stats.pearsonr(x, y)
            spearman_res = stats.spearmanr(x, y)
            pearson_r = float(pearson_res.statistic)
            pearson_p = float(pearson_res.pvalue)
            spearman_r = float(spearman_res.statistic)
            spearman_p = float(spearman_res.pvalue)

        records.append(
            {
                "feature": col,
                "n_obs": len(pair),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "abs_pearson_r": abs(pearson_r) if not np.isnan(pearson_r) else float("nan"),
                "spearman_rho": spearman_r,
                "spearman_p": spearman_p,
                "abs_spearman_rho": (abs(spearman_r) if not np.isnan(spearman_r) else float("nan")),
            }
        )

    _ = target_series  # explicit check completed via validate_required_columns
    result = pd.DataFrame(records).sort_values("abs_spearman_rho", ascending=False)
    return result.reset_index(drop=True)


def compute_grouped_target_summary(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "selling_price",
    min_group_size: int = 30,
) -> pd.DataFrame:
    """Compute grouped target statistics by category without altering data.

    Args:
        df: Input DataFrame.
        group_col: Grouping column name.
        target_col: Target column name.
        min_group_size: Threshold below which ``small_group_warning`` is True.

    Returns:
        DataFrame with group counts, median, mean, std, quartiles, IQR, min, max.
    """
    validate_required_columns(df, [group_col, target_col])
    grouped = (
        df.groupby(group_col, dropna=False)[target_col]
        .agg(
            count="count",
            mean="mean",
            std="std",
            min="min",
            q25=lambda s: float(s.quantile(0.25)),
            median="median",
            q75=lambda s: float(s.quantile(0.75)),
            max="max",
        )
        .reset_index()
    )
    grouped["iqr"] = grouped["q75"] - grouped["q25"]
    grouped["proportion_pct"] = (grouped["count"] / len(df) * 100.0).round(3)
    grouped["small_group_warning"] = grouped["count"] < min_group_size
    return grouped.sort_values("median", ascending=False).reset_index(drop=True)


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Sequence[str],
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute a pairwise correlation matrix for specified numerical columns.

    Args:
        df: Input DataFrame.
        columns: Numerical columns to correlate.
        method: Correlation method (``'pearson'`` or ``'spearman'``).

    Returns:
        Square correlation matrix DataFrame.
    """
    validate_required_columns(df, columns)
    if method not in {"pearson", "spearman"}:
        raise ValueError(f"Unsupported correlation method: {method!r}")
    return df[list(columns)].corr(method=method)


def inspect_duplicate_candidates(
    df: pd.DataFrame,
    exclude_cols: Sequence[str] = ("Unnamed: 0",),
) -> dict[str, int]:
    """Inspect exact and identifier-excluded duplicate counts without removing rows.

    Args:
        df: Input DataFrame.
        exclude_cols: Identifier columns to exclude when checking feature duplicates.

    Returns:
        Dictionary summarizing exact and subset duplicate counts.
    """
    validate_dataframe_non_empty(df, name="duplicate_check_dataframe")
    subset_cols = [col for col in df.columns if col not in set(exclude_cols)]
    exact_dups = int(df.duplicated().sum())
    subset_excess = int(df.duplicated(subset=subset_cols, keep="first").sum())
    subset_all = int(df.duplicated(subset=subset_cols, keep=False).sum())
    subset_groups = (
        int(df[df.duplicated(subset=subset_cols, keep=False)].groupby(subset_cols).ngroups)
        if subset_all > 0
        else 0
    )
    return {
        "total_rows": len(df),
        "exact_duplicate_rows": exact_dups,
        "subset_excess_duplicates": subset_excess,
        "subset_rows_in_duplicate_groups": subset_all,
        "subset_duplicate_group_count": subset_groups,
    }
