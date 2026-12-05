"""Leakage-safe domain feature engineering for the CarDekho dataset (Phase 05)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    is_diagnostic_column,
)
from cardekho.logging_config import get_logger
from cardekho.validation import validate_dataframe_non_empty, validate_required_columns

logger = get_logger(__name__)

BASE_NUMERIC_FEATURES: tuple[str, ...] = (
    "vehicle_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats",
)

BASE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "brand",
    "model",
    "seller_type",
    "fuel_type",
    "transmission_type",
)

NON_NEGATIVE_NUMERIC_FEATURES: tuple[str, ...] = BASE_NUMERIC_FEATURES

ENGINEERED_FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "km_per_year": {
        "formula": "km_driven / vehicle_age (NaN when vehicle_age == 0)",
        "rationale": "Normalizes cumulative odometer usage by vehicle age.",
        "limitation": (
            "Cross-sectional listing snapshot: exact registration month/year is unavailable, "
            "and vehicle_age == 0 listings yield NaN to avoid division-by-zero or invented values."
        ),
    },
    "log1p_km_driven": {
        "formula": "np.log1p(km_driven)",
        "rationale": (
            "Compresses extreme right-skew in odometer readings while preserving raw feature."
        ),
        "limitation": "Requires non-negative km_driven; interpreted on log scale.",
    },
    "log1p_engine": {
        "formula": "np.log1p(engine)",
        "rationale": (
            "Compresses right-skew in engine displacement (cc) while preserving raw feature."
        ),
        "limitation": "Requires non-negative engine displacement.",
    },
    "log1p_max_power": {
        "formula": "np.log1p(max_power)",
        "rationale": "Compresses right-skew in engine power (BHP) while preserving raw feature.",
        "limitation": "Requires non-negative max_power.",
    },
    "age_x_km": {
        "formula": "vehicle_age * km_driven",
        "rationale": "Captures joint wear from both age and cumulative odometer mileage.",
        "limitation": (
            "Sensitive to extreme odometer outliers unless paired with robust/clipped scaling."
        ),
    },
    "power_to_engine_ratio": {
        "formula": "max_power / engine (NaN when engine <= 0)",
        "rationale": (
            "Measures specific engine output (BHP per cc), distinguishing turbocharged/performance "
            "powertrains from naturally aspirated engines."
        ),
        "limitation": "Yields NaN if engine <= 0 or either input is missing.",
    },
}

ALL_ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = tuple(ENGINEERED_FEATURE_SPECS.keys())


def validate_feature_engineering_input(
    df: pd.DataFrame,
    *,
    required_columns: tuple[str, ...] = DOMAIN_FEATURE_COLUMNS,
) -> None:
    """Validate approved predictor inputs before feature engineering.

    Rejects target, diagnostic flags, raw/record IDs, empty DataFrames, missing required
    columns, non-finite numeric values (while allowing ``NaN`` propagation), and negative
    numeric measurements.
    """
    validate_dataframe_non_empty(df, name="feature_engineering_input")

    forbidden = [
        col
        for col in df.columns
        if col in {TARGET_COLUMN, RAW_INDEX_COLUMN, REDUNDANT_NAME_COLUMN, RECORD_ID_COLUMN}
        or is_diagnostic_column(col)
    ]
    if forbidden:
        raise ValueError(
            f"Forbidden non-predictor column(s) passed to feature engineering: {forbidden}."
        )

    assert_no_diagnostic_or_target_leakage(list(df.columns))
    validate_required_columns(df, required_columns)

    for col in NON_NEGATIVE_NUMERIC_FEATURES:
        if col not in df.columns:
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(f"Feature '{col}' must have numeric dtype, got {series.dtype}.")
        non_null = series.dropna().to_numpy(dtype=float)
        if not np.isfinite(non_null).all():
            raise ValueError(f"Feature '{col}' contains non-finite (inf/-inf) values.")
        if (non_null < 0).any():
            neg_count = int((non_null < 0).sum())
            raise ValueError(
                f"Feature '{col}' must be non-negative (>= 0); found {neg_count} negative rows."
            )


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-safe sklearn transformer creating domain CarDekho features without mutating inputs.

    Note:
        This transformer is purely deterministic (row-wise domain transformations) and never
        inspects ``y`` (``selling_price``). Original columns are retained alongside engineered
        columns when ``keep_original_features=True``.
    """

    def __init__(
        self,
        *,
        include_km_per_year: bool = True,
        include_log_features: bool = True,
        include_age_km_interaction: bool = True,
        include_power_to_engine_ratio: bool = True,
        keep_original_features: bool = True,
    ) -> None:
        self.include_km_per_year = include_km_per_year
        self.include_log_features = include_log_features
        self.include_age_km_interaction = include_age_km_interaction
        self.include_power_to_engine_ratio = include_power_to_engine_ratio
        self.keep_original_features = keep_original_features

    def _required_input_columns(self) -> tuple[str, ...]:
        if self.keep_original_features:
            return DOMAIN_FEATURE_COLUMNS
        needed: list[str] = []
        if self.include_km_per_year or self.include_age_km_interaction:
            needed.extend(["vehicle_age", "km_driven"])
        if self.include_log_features:
            needed.extend(["km_driven", "engine", "max_power"])
        if self.include_power_to_engine_ratio:
            needed.extend(["max_power", "engine"])
        # Preserve deterministic ordering without duplicates
        return tuple(dict.fromkeys(needed))

    def _engineered_column_names(self) -> list[str]:
        names: list[str] = []
        if self.include_km_per_year:
            names.append("km_per_year")
        if self.include_log_features:
            names.extend(["log1p_km_driven", "log1p_engine", "log1p_max_power"])
        if self.include_age_km_interaction:
            names.append("age_x_km")
        if self.include_power_to_engine_ratio:
            names.append("power_to_engine_ratio")
        return names

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803
        y: pd.Series | np.ndarray | None = None,
    ) -> DomainFeatureEngineer:
        """Validate schema and record deterministic input/output feature names (ignores ``y``)."""
        del y  # Strictly unused: feature engineering must never depend on target values.
        validate_feature_engineering_input(X, required_columns=self._required_input_columns())
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = int(X.shape[1])
        self.engineered_feature_names_ = self._engineered_column_names()

        if self.keep_original_features:
            out_cols = [*list(X.columns), *self.engineered_feature_names_]
        else:
            out_cols = list(self.engineered_feature_names_)
        self.output_feature_names_ = np.asarray(out_cols, dtype=object)
        logger.debug(
            "Fitted DomainFeatureEngineer on %d input features -> %d output features.",
            self.n_features_in_,
            len(self.output_feature_names_),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Apply deterministic domain transformations to a deep copy of ``X``."""
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("DomainFeatureEngineer must be fitted before calling transform().")

        validate_feature_engineering_input(X, required_columns=self._required_input_columns())
        expected_cols = list(self.feature_names_in_)
        if list(X.columns) != expected_cols:
            raise ValueError(
                "Input columns during transform() do not match fit() columns: "
                f"expected {expected_cols}, got {list(X.columns)}."
            )

        work = X.copy(deep=True)
        engineered = pd.DataFrame(index=work.index)

        if self.include_km_per_year:
            age = work["vehicle_age"].astype("float64")
            km = work["km_driven"].astype("float64")
            valid_age = age.notna() & km.notna() & (age > 0.0)
            km_per_year = pd.Series(np.nan, index=work.index, dtype="float64")
            km_per_year.loc[valid_age] = km.loc[valid_age] / age.loc[valid_age]
            engineered["km_per_year"] = km_per_year

        if self.include_log_features:
            for source_col, out_col in (
                ("km_driven", "log1p_km_driven"),
                ("engine", "log1p_engine"),
                ("max_power", "log1p_max_power"),
            ):
                vals = work[source_col].astype("float64")
                out_series = pd.Series(np.nan, index=work.index, dtype="float64")
                non_null = vals.notna()
                out_series.loc[non_null] = np.log1p(vals.loc[non_null])
                engineered[out_col] = out_series

        if self.include_age_km_interaction:
            age = work["vehicle_age"].astype("float64")
            km = work["km_driven"].astype("float64")
            engineered["age_x_km"] = age * km

        if self.include_power_to_engine_ratio:
            power = work["max_power"].astype("float64")
            engine = work["engine"].astype("float64")
            valid_engine = power.notna() & engine.notna() & (engine > 0.0)
            ratio = pd.Series(np.nan, index=work.index, dtype="float64")
            ratio.loc[valid_engine] = power.loc[valid_engine] / engine.loc[valid_engine]
            engineered["power_to_engine_ratio"] = ratio

        if self.keep_original_features:
            return pd.concat([work, engineered], axis=1)
        return engineered

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return output feature names for sklearn Pipeline / ColumnTransformer integration."""
        del input_features
        if not hasattr(self, "output_feature_names_"):
            raise RuntimeError(
                "DomainFeatureEngineer must be fitted before calling get_feature_names_out()."
            )
        return self.output_feature_names_.copy()


def engineer_domain_features(
    df: pd.DataFrame,
    *,
    include_km_per_year: bool = True,
    include_log_features: bool = True,
    include_age_km_interaction: bool = True,
    include_power_to_engine_ratio: bool = True,
    keep_original_features: bool = True,
) -> pd.DataFrame:
    """Apply ``DomainFeatureEngineer`` to an approved predictor DataFrame without mutating it."""
    transformer = DomainFeatureEngineer(
        include_km_per_year=include_km_per_year,
        include_log_features=include_log_features,
        include_age_km_interaction=include_age_km_interaction,
        include_power_to_engine_ratio=include_power_to_engine_ratio,
        keep_original_features=keep_original_features,
    )
    return transformer.fit_transform(df)


def summarize_engineered_features(
    engineered_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute distribution, missingness, and skewness on numeric features (`train` only)."""
    numeric_cols = [
        col
        for col in [*BASE_NUMERIC_FEATURES, *ALL_ENGINEERED_FEATURE_COLUMNS]
        if col in engineered_df.columns
    ]
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        series = engineered_df[col]
        rows.append(
            {
                "feature": col,
                "is_engineered": col in ENGINEERED_FEATURE_SPECS,
                "non_null_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
                "min": float(series.min()),
                "median": float(series.median()),
                "mean": float(series.mean()),
                "max": float(series.max()),
                "std": float(series.std(ddof=1)),
                "skewness": float(series.skew()),
            }
        )
    return pd.DataFrame(rows)


def _format_md_table(df: pd.DataFrame, float_digits: int = 3) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        cells: list[str] = []
        for val in row:
            if isinstance(val, bool | np.bool_):
                cells.append(str(bool(val)))
            elif isinstance(val, int | np.integer):
                cells.append(f"{int(val):,}")
            elif isinstance(val, float | np.floating):
                cells.append(f"{float(val):,.{float_digits}f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_feature_engineering_report(
    train_df: pd.DataFrame,
    engineered_train_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> str:
    """Render `reports/feature_engineering_report.md` strictly from `train.csv` statistics."""
    zero_age_count = int((train_df["vehicle_age"] == 0).sum())
    seats_missing = int(train_df["seats"].isna().sum())
    km_per_year_missing = int(engineered_train_df["km_per_year"].isna().sum())

    km_raw_skew = float(engineered_train_df["km_driven"].skew())
    km_log_skew = float(engineered_train_df["log1p_km_driven"].skew())
    eng_raw_skew = float(engineered_train_df["engine"].skew())
    eng_log_skew = float(engineered_train_df["log1p_engine"].skew())
    pow_raw_skew = float(engineered_train_df["max_power"].skew())
    pow_log_skew = float(engineered_train_df["log1p_max_power"].skew())

    spec_rows = pd.DataFrame(
        [
            {
                "feature": name,
                "formula": spec["formula"],
                "rationale": spec["rationale"],
                "limitation": spec["limitation"],
            }
            for name, spec in ENGINEERED_FEATURE_SPECS.items()
        ]
    )

    lines = [
        "# Phase 05 Feature Engineering Report — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing",
        (
            f"- **Fitting & Inspection Scope:** `data/processed/train.csv` ONLY "
            f"(`{len(train_df):,}` rows)"
        ),
        "- **Holdout Isolation:** `validation.csv` and `test.csv` were never touched or inspected.",
        (
            "- **Target Leakage Guard:** `selling_price`, `record_id`, `Unnamed: 0`, "
            "`car_name`, and all five `dq_flag_*` columns are strictly barred from entering "
            "feature engineering."
        ),
        "",
        "---",
        "",
        "## 1. Engineered Feature Catalog & Domain Rationale",
        "",
        _format_md_table(spec_rows),
        "",
        "---",
        "",
        "## 2. Training-Partition Distribution & Skewness Comparison",
        "",
        _format_md_table(summary_df, float_digits=4),
        "",
        "### Observed Skewness & Missingness Impacts (`train.csv` Only)",
        "",
        f"- **`km_per_year` & zero-age handling:** `{zero_age_count}` training rows have "
        f"`vehicle_age == 0` and produce `NaN` in `km_per_year` (`{km_per_year_missing}` missing "
        "total) without zero-division or invented `vehicle_age` values. Missing values are "
        "deferred cleanly to fold-level numeric median imputation.",
        (
            f"- **Log transformations (`log1p`):** `km_driven` skewness drops from "
            f"`{km_raw_skew:.4f}` to `{km_log_skew:.4f}`; `engine` drops from "
            f"`{eng_raw_skew:.4f}` to `{eng_log_skew:.4f}`; `max_power` drops from "
            f"`{pow_raw_skew:.4f}` to `{pow_log_skew:.4f}`. Original unlogged columns are "
            "retained alongside `log1p_*` columns for controlled Phase 06 model comparisons."
        ),
        (
            f"- **Pre-existing missingness preserved:** `seats` retains `{seats_missing}` `NaN` "
            "values (`0` global imputation performed)."
        ),
        "",
        "---",
        "",
        "## 3. Cross-Sectional & Methodological Limitations",
        "",
        "- **Cross-sectional snapshot bias (`km_per_year`):** Listings record vehicle age in "
        "integer years rather than exact registration month; `km_driven / vehicle_age` overstates "
        "annualized usage for cars nearing their next integer age anniversary and returns `NaN` "
        "when `vehicle_age == 0`.",
        "- **No indiscriminate polynomial expansion:** Interactions are limited to "
        "`age_x_km` (`vehicle_age * km_driven`) and `power_to_engine_ratio` "
        "(`max_power / engine`).",
        "- **Model-family suitability:** `log1p_*` and interaction features are retained as "
        "experimental candidates in `DomainFeatureEngineer` so Phase 06 can evaluate linear/SVR "
        "vs. tree-based pipelines empirically on `validation.csv` rather than assuming superiority "
        "from `train.csv` distributions alone.",
        "",
    ]
    return "\n".join(lines)
