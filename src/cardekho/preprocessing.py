"""Leakage-safe numeric, categorical, outlier-clipping, and combined preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    extract_model_predictors,
    is_diagnostic_column,
)
from cardekho.feature_engineering import (
    ALL_ENGINEERED_FEATURE_COLUMNS,
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    DomainFeatureEngineer,
)
from cardekho.logging_config import get_logger
from cardekho.validation import validate_dataframe_non_empty

logger = get_logger(__name__)

DEFAULT_CLIP_COLUMNS: tuple[str, ...] = (
    "vehicle_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
)


@dataclass(frozen=True)
class PreprocessingConfigSpec:
    """Declarative specification for a Phase 05 preprocessing configuration."""

    config_id: str
    label: str
    hypothesis: str
    numeric_scaler: str
    add_missing_indicator: bool
    categorical_impute: str
    ohe_min_frequency: int | float | None
    clip_quantiles: tuple[float, float] | None
    include_feature_engineering: bool
    decision: str
    limitation: str


PREPROCESSING_CONFIG_SPECS: dict[str, PreprocessingConfigSpec] = {
    "config_a_baseline": PreprocessingConfigSpec(
        config_id="EXP-PRE-A",
        label="Baseline (Median + Most-Frequent + OHE ignore, No Scaling)",
        hypothesis=(
            "Establishes reference unscaled dimensionality and imputation behavior "
            "suitable for tree-based pipelines."
        ),
        numeric_scaler="none",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Retain (baseline for tree ensembles)",
        limitation=(
            "Unscaled numeric ranges and high-cardinality model OHE unsuitable for SVR/Linear."
        ),
    ),
    "config_b_standard": PreprocessingConfigSpec(
        config_id="EXP-PRE-B",
        label="StandardScaled (Median + StandardScaler + Most-Frequent + OHE ignore)",
        hypothesis=(
            "Zero-mean unit-variance scaling stabilizes distance/gradient-based learners "
            "(Linear Regression, SVR, PCA)."
        ),
        numeric_scaler="standard",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Retain (baseline for Linear/SVR/PCA)",
        limitation="Mean/std in StandardScaler are sensitive to extreme odometer outliers.",
    ),
    "config_c_robust": PreprocessingConfigSpec(
        config_id="EXP-PRE-C",
        label="RobustScaled (Median + RobustScaler + Most-Frequent + OHE ignore)",
        hypothesis=(
            "Median/IQR scaling reduces distortion from extreme right-skewed km_driven "
            "and engine values without deleting records."
        ),
        numeric_scaler="robust",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Retain (evaluate vs StandardScaler in Phase 06)",
        limitation="Does not bound extreme values strictly without clipping or log transform.",
    ),
    "config_d_missing_indicator": PreprocessingConfigSpec(
        config_id="EXP-PRE-D",
        label="Missingness Indicator (Median + Indicator + Most-Frequent + OHE ignore)",
        hypothesis=(
            "Appending missingness indicators flags imputed seats (or future km_per_year NaNs) "
            "explicitly for downstream estimators."
        ),
        numeric_scaler="none",
        add_missing_indicator=True,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Investigate further",
        limitation="Only 2 seats NaNs exist in train.csv (~0.02%), yielding very sparse indicator.",
    ),
    "config_e_constant_unknown": PreprocessingConfigSpec(
        config_id="EXP-PRE-E",
        label="Constant Unknown (Median + Constant 'Unknown' + OHE ignore)",
        hypothesis=(
            "Imputing unseen/missing categoricals as explicit 'Unknown' avoids distorting "
            "most-frequent brand/model modes if production inputs omit fields."
        ),
        numeric_scaler="none",
        add_missing_indicator=False,
        categorical_impute="constant",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Retain (robust inference fallback)",
        limitation=(
            "Training data has zero categorical nulls, so 'Unknown' column appears only on nulls."
        ),
    ),
    "config_f_rare_grouped_ohe": PreprocessingConfigSpec(
        config_id="EXP-PRE-F",
        label="Rare-Category Grouped OHE (Median + Most-Frequent + OHE min_frequency=20)",
        hypothesis=(
            "Grouping rare brands/models (<20 fold observations) reduces sparse OHE columns "
            "and maps unseen holdout categories into an infrequent bucket."
        ),
        numeric_scaler="none",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=20,
        clip_quantiles=None,
        include_feature_engineering=False,
        decision="Investigate further",
        limitation="May merge distinct rare luxury brands (e.g. Ferrari/Rolls-Royce) into one bin.",
    ),
    "config_g_clipped_standard": PreprocessingConfigSpec(
        config_id="EXP-PRE-G",
        label="Clipped StandardScaled (1%-99% Clip + Median + StandardScaler + OHE)",
        hypothesis=(
            "Fold-fitted 1%-99% quantile clipping dampens extreme km_driven/power spikes "
            "before StandardScaler while preserving all records."
        ),
        numeric_scaler="standard",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=(0.01, 0.99),
        include_feature_engineering=False,
        decision="Investigate further",
        limitation="Capping upper-tail displacement/power may underpredict luxury exotic cars.",
    ),
    "config_h_clipped_robust": PreprocessingConfigSpec(
        config_id="EXP-PRE-H",
        label="Clipped RobustScaled (1%-99% Clip + Median + RobustScaler + OHE)",
        hypothesis=(
            "Combines fold-fitted 1%-99% winsorization with RobustScaler for heavy-tail resistance."
        ),
        numeric_scaler="robust",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=(0.01, 0.99),
        include_feature_engineering=False,
        decision="Investigate further",
        limitation=(
            "Dual dampening (clipping + IQR scaling) requires Phase 06 validation comparison."
        ),
    ),
    "config_i_engineered_standard": PreprocessingConfigSpec(
        config_id="EXP-PRE-I",
        label="Engineered + StandardScaled (DomainFeatures + Median + StandardScaler + OHE)",
        hypothesis=(
            "Adds km_per_year, log1p_* transforms, age_x_km, and power_to_engine_ratio "
            "inside fold-safe Pipeline with StandardScaler."
        ),
        numeric_scaler="standard",
        add_missing_indicator=False,
        categorical_impute="most_frequent",
        ohe_min_frequency=None,
        clip_quantiles=None,
        include_feature_engineering=True,
        decision="Retain (primary engineered candidate for Phase 06)",
        limitation="Retains both raw and log1p numeric variants (collinear for unregularized OLS).",
    ),
    "config_j_engineered_rare_unknown": PreprocessingConfigSpec(
        config_id="EXP-PRE-J",
        label="Engineered + Robust + Constant Unknown + Rare OHE (min_freq=20)",
        hypothesis=(
            "Combines engineered features, RobustScaler, constant 'Unknown' fallback, and "
            "rare-category grouping for compact high-cardinality representation."
        ),
        numeric_scaler="robust",
        add_missing_indicator=True,
        categorical_impute="constant",
        ohe_min_frequency=20,
        clip_quantiles=None,
        include_feature_engineering=True,
        decision="Investigate further",
        limitation=(
            "Combines multiple mechanisms; evaluate individually vs simpler configs in Phase 06."
        ),
    ),
}


class StrictColumnValidator(BaseEstimator, TransformerMixin):
    """Stateless sklearn transformer enforcing strict approved predictor schema without dropping."""

    def __init__(
        self,
        expected_columns: tuple[str, ...] = DOMAIN_FEATURE_COLUMNS,
    ) -> None:
        self.expected_columns = expected_columns

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803
        y: pd.Series | np.ndarray | None = None,
    ) -> StrictColumnValidator:
        """Validate schema of ``X``, rejecting missing, unexpected, or forbidden columns."""
        del y
        self._validate_frame(X, check_fit_match=False)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = int(X.shape[1])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Validate ``X`` matches ``fit()`` columns strictly and return a deep copy."""
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("StrictColumnValidator must be fitted before transform().")
        self._validate_frame(X, check_fit_match=True)
        return X.copy(deep=True)

    def _validate_frame(self, X: pd.DataFrame, *, check_fit_match: bool) -> None:  # noqa: N803
        validate_dataframe_non_empty(X, name="predictor_frame")
        cols = list(X.columns)

        forbidden = [
            c
            for c in cols
            if c in {TARGET_COLUMN, RAW_INDEX_COLUMN, REDUNDANT_NAME_COLUMN, RECORD_ID_COLUMN}
            or is_diagnostic_column(c)
        ]
        if forbidden:
            raise ValueError(f"Forbidden non-predictor column(s) detected: {forbidden}.")
        assert_no_diagnostic_or_target_leakage(cols)

        expected = list(self.expected_columns)
        missing = [c for c in expected if c not in cols]
        unexpected = [c for c in cols if c not in expected]
        if missing:
            raise ValueError(f"Missing required predictor column(s): {missing}.")
        if unexpected:
            raise ValueError(
                f"Unexpected column(s) refused (never silently dropped): {unexpected}."
            )
        if check_fit_match and cols != list(self.feature_names_in_):
            raise ValueError(
                f"Column order mismatch: expected {list(self.feature_names_in_)}, got {cols}."
            )

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return validated input feature names."""
        del input_features
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("StrictColumnValidator must be fitted first.")
        return self.feature_names_in_.copy()


class QuantileOutlierClipper(BaseEstimator, TransformerMixin):
    """Training-fold quantile clipper (winsorizer) preserving NaNs and never dropping rows."""

    def __init__(
        self,
        *,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        columns: tuple[str, ...] | None = None,
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.columns = columns

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,  # noqa: N803
        y: pd.Series | np.ndarray | None = None,
    ) -> QuantileOutlierClipper:
        """Learn lower/upper quantile bounds from training-fold ``X`` only (ignores ``y``)."""
        del y  # Target must never influence predictor clipping thresholds.
        if not (0.0 <= float(self.lower_quantile) < float(self.upper_quantile) <= 1.0):
            raise ValueError(
                "Clip quantiles must satisfy 0.0 <= lower < upper <= 1.0, "
                f"got ({self.lower_quantile}, {self.upper_quantile})."
            )

        if isinstance(X, pd.DataFrame):
            validate_dataframe_non_empty(X, name="outlier_clipper_fit_df")
            col_names = list(X.columns)
            work = X.copy(deep=True)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim != 2 or arr.shape[0] == 0:
                raise ValueError("Expected non-empty 2D array for QuantileOutlierClipper.")
            col_names = [f"x{i}" for i in range(arr.shape[1])]
            work = pd.DataFrame(arr, columns=col_names)

        target_cols = list(self.columns) if self.columns is not None else col_names
        missing_target = [c for c in target_cols if c not in col_names]
        if missing_target:
            raise ValueError(f"Clipper columns missing from input DataFrame: {missing_target}.")

        lower_bounds: dict[str, float] = {}
        upper_bounds: dict[str, float] = {}
        for col in target_cols:
            vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
            non_null = vals[~np.isnan(vals)]
            if non_null.size == 0:
                logger.warning(
                    "Column '%s' is all-NaN in training fold; clipping bounds set to NaN.",
                    col,
                )
                lower_bounds[col] = float("nan")
                upper_bounds[col] = float("nan")
            else:
                if not np.isfinite(non_null).all():
                    raise ValueError(f"Column '{col}' contains non-finite values.")
                lower_bounds[col] = float(np.quantile(non_null, self.lower_quantile))
                upper_bounds[col] = float(np.quantile(non_null, self.upper_quantile))

        self.feature_names_in_ = np.asarray(col_names, dtype=object)
        self.n_features_in_ = int(len(col_names))
        self.clipped_columns_ = tuple(target_cols)
        self.lower_bounds_ = lower_bounds
        self.upper_bounds_ = upper_bounds
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:  # noqa: N803
        """Clip values to fitted bounds on a deep copy without modifying ``X``."""
        if not hasattr(self, "lower_bounds_"):
            raise RuntimeError("QuantileOutlierClipper must be fitted before transform().")

        was_df = isinstance(X, pd.DataFrame)
        if was_df:
            work = X.copy(deep=True)
            if list(work.columns) != list(self.feature_names_in_):
                raise ValueError(
                    "Columns during QuantileOutlierClipper.transform() do not match fit(): "
                    f"expected {list(self.feature_names_in_)}, got {list(work.columns)}."
                )
        else:
            arr = np.asarray(X, dtype=float)
            if arr.shape[1] != self.n_features_in_:
                raise ValueError(f"Expected {self.n_features_in_} columns, got {arr.shape[1]}.")
            work = pd.DataFrame(arr, columns=list(self.feature_names_in_))

        for col in self.clipped_columns_:
            lo = self.lower_bounds_[col]
            hi = self.upper_bounds_[col]
            if np.isnan(lo) or np.isnan(hi):
                continue
            series = work[col].astype("float64")
            non_null = series.notna()
            series.loc[non_null] = np.clip(series.loc[non_null], lo, hi)
            work[col] = series

        return work if was_df else work.to_numpy(dtype=float)

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Preserve input feature names after clipping."""
        del input_features
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("QuantileOutlierClipper must be fitted first.")
        return self.feature_names_in_.copy()


def build_numeric_pipeline(
    *,
    add_missing_indicator: bool = False,
    scaler: str = "none",
    clip_quantiles: tuple[float, float] | None = None,
    clip_columns: tuple[str, ...] | None = None,
) -> Pipeline:
    """Create a cloneable numeric preprocessing ``Pipeline``."""
    if scaler not in {"none", "standard", "robust"}:
        raise ValueError(f"Unsupported numeric scaler '{scaler}'. Use none/standard/robust.")

    steps: list[tuple[str, Any]] = []
    if clip_quantiles is not None:
        steps.append(
            (
                "outlier_clipper",
                QuantileOutlierClipper(
                    lower_quantile=clip_quantiles[0],
                    upper_quantile=clip_quantiles[1],
                    columns=clip_columns,
                ),
            )
        )

    steps.append(
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=add_missing_indicator,
                keep_empty_features=True,
            ),
        )
    )

    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler == "robust":
        steps.append(("scaler", RobustScaler()))

    return Pipeline(steps=steps)


def build_categorical_pipeline(
    *,
    impute_strategy: str = "most_frequent",
    fill_value: str = "Unknown",
    ohe_handle_unknown: str = "ignore",
    min_frequency: int | float | None = None,
) -> Pipeline:
    """Create a cloneable categorical preprocessing ``Pipeline``."""
    if impute_strategy not in {"most_frequent", "constant"}:
        raise ValueError(
            f"Unsupported categorical impute strategy '{impute_strategy}'. "
            "Use 'most_frequent' or 'constant'."
        )

    imputer = SimpleImputer(
        strategy=impute_strategy,
        fill_value=fill_value if impute_strategy == "constant" else None,
        keep_empty_features=True,
    )

    if min_frequency is not None:
        resolved_unknown = (
            "infrequent_if_exist" if ohe_handle_unknown == "ignore" else ohe_handle_unknown
        )
        encoder = OneHotEncoder(
            min_frequency=min_frequency,
            handle_unknown=resolved_unknown,
            sparse_output=False,
            dtype=np.float64,
        )
    else:
        encoder = OneHotEncoder(
            handle_unknown=ohe_handle_unknown,
            sparse_output=False,
            dtype=np.float64,
        )

    return Pipeline(steps=[("imputer", imputer), ("encoder", encoder)])


def build_preprocessing_pipeline(
    *,
    numeric_scaler: str = "none",
    add_missing_indicator: bool = False,
    categorical_impute: str = "most_frequent",
    ohe_handle_unknown: str = "ignore",
    ohe_min_frequency: int | float | None = None,
    clip_quantiles: tuple[float, float] | None = None,
    include_feature_engineering: bool = False,
) -> Pipeline:
    """Build a complete, cloneable Phase 05 preprocessing ``Pipeline`` with leakage guards."""
    numeric_cols = list(BASE_NUMERIC_FEATURES)
    if include_feature_engineering:
        numeric_cols.extend(ALL_ENGINEERED_FEATURE_COLUMNS)
    categorical_cols = list(BASE_CATEGORICAL_FEATURES)

    clip_cols: tuple[str, ...] | None = None
    if clip_quantiles is not None:
        clip_cols = tuple(numeric_cols) if include_feature_engineering else DEFAULT_CLIP_COLUMNS

    numeric_pipe = build_numeric_pipeline(
        add_missing_indicator=add_missing_indicator,
        scaler=numeric_scaler,
        clip_quantiles=clip_quantiles,
        clip_columns=clip_cols,
    )
    categorical_pipe = build_categorical_pipeline(
        impute_strategy=categorical_impute,
        fill_value="Unknown",
        ohe_handle_unknown=ohe_handle_unknown,
        min_frequency=ohe_min_frequency,
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_cols),
            ("categorical", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, Any]] = [
        ("validator", StrictColumnValidator(expected_columns=DOMAIN_FEATURE_COLUMNS)),
    ]
    if include_feature_engineering:
        steps.append(("feature_engineer", DomainFeatureEngineer()))
    steps.append(("preprocessor", column_transformer))

    return Pipeline(steps=steps)


def build_named_preprocessing_pipeline(config_name: str) -> Pipeline:
    """Instantiate one of the documented Phase 05 configs from ``PREPROCESSING_CONFIG_SPECS``."""
    if config_name not in PREPROCESSING_CONFIG_SPECS:
        raise ValueError(
            f"Unknown preprocessing config '{config_name}'. "
            f"Available: {sorted(PREPROCESSING_CONFIG_SPECS.keys())}"
        )
    spec = PREPROCESSING_CONFIG_SPECS[config_name]
    return build_preprocessing_pipeline(
        numeric_scaler=spec.numeric_scaler,
        add_missing_indicator=spec.add_missing_indicator,
        categorical_impute=spec.categorical_impute,
        ohe_handle_unknown="ignore",
        ohe_min_frequency=spec.ohe_min_frequency,
        clip_quantiles=spec.clip_quantiles,
        include_feature_engineering=spec.include_feature_engineering,
    )


def analyze_categorical_cardinality(train_df: pd.DataFrame) -> pd.DataFrame:
    """Inspect training-set categorical cardinalities and rare-level counts (`train` only)."""
    x_train = extract_model_predictors(train_df)
    rows: list[dict[str, Any]] = []
    for col in BASE_CATEGORICAL_FEATURES:
        vc = x_train[col].value_counts()
        top_label = str(vc.index[0])
        top_count = int(vc.iloc[0])
        rows.append(
            {
                "column": col,
                "unique_count": int(len(vc)),
                "top_category": top_label,
                "top_count": top_count,
                "top_share_pct": float(top_count / len(x_train) * 100.0),
                "levels_lt_5": int((vc < 5).sum()),
                "levels_lt_20": int((vc < 20).sum()),
                "singleton_levels": int((vc == 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_preprocessing_experiments(
    train_df: pd.DataFrame,
    *,
    cv_splitter: KFold | None = None,
    config_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate preprocessing configs strictly inside training CV folds (never validation/test)."""
    x_train = extract_model_predictors(train_df)
    splitter = cv_splitter or KFold(n_splits=5, shuffle=True, random_state=42)
    selected_configs = config_names or tuple(PREPROCESSING_CONFIG_SPECS.keys())

    experiment_rows: list[dict[str, Any]] = []
    fold_parameter_rows: list[dict[str, Any]] = []
    clipping_impact_rows: list[dict[str, Any]] = []

    for config_name in selected_configs:
        spec = PREPROCESSING_CONFIG_SPECS[config_name]
        template = build_named_preprocessing_pipeline(config_name)

        fold_dims: list[int] = []
        unseen_brand_rates: list[float] = []
        unseen_model_rates: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x_train), start=1):
            x_tr = x_train.iloc[tr_idx].copy(deep=True)
            x_va = x_train.iloc[va_idx].copy(deep=True)

            pipe = clone(template)
            pipe.fit(x_tr)
            transformed_tr = pipe.transform(x_tr)
            transformed_va = pipe.transform(x_va)

            if transformed_tr.shape[1] != transformed_va.shape[1]:
                raise AssertionError("Train/val transformed feature count mismatch.")
            if np.isnan(transformed_tr).any() or np.isnan(transformed_va).any():
                raise AssertionError(f"Unexpected NaNs after preprocessing in {config_name}.")

            fold_dims.append(int(transformed_tr.shape[1]))

            seen_brands = set(x_tr["brand"].unique())
            seen_models = set(x_tr["model"].unique())
            unseen_brand_rates.append(float((~x_va["brand"].isin(seen_brands)).mean() * 100.0))
            unseen_model_rates.append(float((~x_va["model"].isin(seen_models)).mean() * 100.0))

            preprocessor: ColumnTransformer = pipe.named_steps["preprocessor"]
            num_pipe: Pipeline = preprocessor.named_transformers_["numeric"]
            imputer: SimpleImputer = num_pipe.named_steps["imputer"]

            num_names = list(
                BASE_NUMERIC_FEATURES
                if not spec.include_feature_engineering
                else (*BASE_NUMERIC_FEATURES, *ALL_ENGINEERED_FEATURE_COLUMNS)
            )
            seats_idx = num_names.index("seats")
            km_idx = num_names.index("km_driven")

            fold_row: dict[str, Any] = {
                "config_name": config_name,
                "fold": fold_idx,
                "n_train_rows": int(len(x_tr)),
                "n_val_rows": int(len(x_va)),
                "n_features_out": int(transformed_tr.shape[1]),
                "seats_median_imputed": float(imputer.statistics_[seats_idx]),
                "km_driven_median": float(imputer.statistics_[km_idx]),
            }
            if "scaler" in num_pipe.named_steps:
                scaler_step = num_pipe.named_steps["scaler"]
                if isinstance(scaler_step, StandardScaler):
                    fold_row["km_center"] = float(scaler_step.mean_[km_idx])
                    fold_row["km_scale"] = float(scaler_step.scale_[km_idx])
                elif isinstance(scaler_step, RobustScaler):
                    fold_row["km_center"] = float(scaler_step.center_[km_idx])
                    fold_row["km_scale"] = float(scaler_step.scale_[km_idx])
            else:
                fold_row["km_center"] = float("nan")
                fold_row["km_scale"] = float("nan")
            fold_parameter_rows.append(fold_row)

            if "outlier_clipper" in num_pipe.named_steps:
                clipper: QuantileOutlierClipper = num_pipe.named_steps["outlier_clipper"]
                for col in clipper.clipped_columns_:
                    lo = clipper.lower_bounds_[col]
                    hi = clipper.upper_bounds_[col]
                    tr_vals = x_tr[col] if col in x_tr.columns else pd.Series(dtype=float)
                    if not tr_vals.empty and not (np.isnan(lo) or np.isnan(hi)):
                        clip_frac = float(((tr_vals < lo) | (tr_vals > hi)).mean() * 100.0)
                        clipping_impact_rows.append(
                            {
                                "config_name": config_name,
                                "fold": fold_idx,
                                "feature": col,
                                "lower_bound": float(lo),
                                "upper_bound": float(hi),
                                "fold_train_clipped_pct": clip_frac,
                            }
                        )

        experiment_rows.append(
            {
                "experiment_id": spec.config_id,
                "config_name": config_name,
                "label": spec.label,
                "hypothesis": spec.hypothesis,
                "fitting_boundary": "5-fold CV training slices of train.csv only",
                "output_dim_min": int(min(fold_dims)),
                "output_dim_max": int(max(fold_dims)),
                "output_dim_mean": float(np.mean(fold_dims)),
                "mean_unseen_brand_val_pct": float(np.mean(unseen_brand_rates)),
                "mean_unseen_model_val_pct": float(np.mean(unseen_model_rates)),
                "limitation": spec.limitation,
                "decision": spec.decision,
            }
        )

    cardinality_df = analyze_categorical_cardinality(train_df)
    experiments_df = pd.DataFrame(experiment_rows)
    fold_params_df = pd.DataFrame(fold_parameter_rows)
    clipping_df = pd.DataFrame(clipping_impact_rows)

    logger.info(
        "Completed %d preprocessing experiments across %d training folds.",
        len(experiments_df),
        splitter.get_n_splits(),
    )
    return {
        "experiments_df": experiments_df,
        "fold_parameters_df": fold_params_df,
        "clipping_impact_df": clipping_df,
        "categorical_cardinality_df": cardinality_df,
    }


def _format_md_table(df: pd.DataFrame, float_digits: int = 3) -> str:
    if df.empty:
        return "_No records._"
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
                cells.append("NaN" if np.isnan(val) else f"{float(val):,.{float_digits}f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_preprocessing_report(results: dict[str, Any], n_train_rows: int) -> str:
    """Render `reports/preprocessing_experiments.md` from verified fold-isolated outputs."""
    experiments_df = results["experiments_df"]
    fold_params_df = results["fold_parameters_df"]
    clipping_df = results["clipping_impact_df"]
    cardinality_df = results["categorical_cardinality_df"]

    register_cols = [
        "experiment_id",
        "config_name",
        "hypothesis",
        "fitting_boundary",
        "output_dim_min",
        "output_dim_max",
        "limitation",
        "decision",
    ]
    register_table = _format_md_table(experiments_df[register_cols], float_digits=2)

    scaler_sample = fold_params_df.loc[
        fold_params_df["config_name"].isin(
            ["config_a_baseline", "config_b_standard", "config_c_robust"]
        )
    ]

    clip_summary = pd.DataFrame()
    if not clipping_df.empty:
        clip_summary = (
            clipping_df.loc[clipping_df["config_name"] == "config_g_clipped_standard"]
            .groupby("feature", sort=False)
            .agg(
                mean_lower_bound=("lower_bound", "mean"),
                mean_upper_bound=("upper_bound", "mean"),
                mean_clipped_pct=("fold_train_clipped_pct", "mean"),
            )
            .reset_index()
        )

    model_row = cardinality_df.loc[cardinality_df["column"] == "model"].iloc[0]
    brand_row = cardinality_df.loc[cardinality_df["column"] == "brand"].iloc[0]
    base_dim_row = experiments_df.loc[experiments_df["config_name"] == "config_a_baseline"]
    rare_dim_row = experiments_df.loc[experiments_df["config_name"] == "config_f_rare_grouped_ohe"]
    dim_note = ""
    if not base_dim_row.empty and not rare_dim_row.empty:
        dim_note = (
            f" Rare-category grouping (`min_frequency=20`) reduces output dimensionality "
            f"from `{base_dim_row.iloc[0]['output_dim_mean']:.1f}` to "
            f"`{rare_dim_row.iloc[0]['output_dim_mean']:.1f}` features across training folds, "
            "while `handle_unknown='ignore'` prevents unseen categories from failing."
        )

    lines = [
        "# Phase 05 Preprocessing & Outlier Experiments — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing",
        f"- **Source Partition:** `data/processed/train.csv` ONLY (`{n_train_rows:,}` rows)",
        (
            "- **CV Strategy:** `KFold(n_splits=5, shuffle=True, random_state=42)` strictly "
            "on `train`."
        ),
        "- **Holdout Policy:** `validation.csv` and `test.csv` were never touched; no fitted "
        "transformer was persisted on the full dataset, and no final model was trained.",
        "",
        "---",
        "",
        "## 1. Experiment Register (Preprocessing & Outlier Configurations)",
        "",
        register_table,
        "",
        "---",
        "",
        "## 2. Categorical High-Cardinality Analysis (`train.csv` Only)",
        "",
        _format_md_table(cardinality_df, float_digits=2),
        "",
        (
            f"- **Observation:** `model` has `{int(model_row['unique_count'])}` unique levels in "
            f"`train.csv` (`{int(model_row['levels_lt_20'])}` with `<20` occurrences) and "
            f"`brand` has `{int(brand_row['unique_count'])}` levels "
            f"(`{int(brand_row['levels_lt_20'])}` with `<20` occurrences)." + dim_note
        ),
        "- **Target Encoding:** Intentionally postponed (not applied in Phase 05).",
        "",
        "---",
        "",
        "## 3. Fold-Isolated Imputer & Scaler Verification",
        "",
        _format_md_table(scaler_sample, float_digits=2),
        "",
        "- **Scaler Suitability Summary (No Universal Winner Declared):** Unscaled median "
        "imputation (`config_a`) fits tree-based estimators cleanly; `StandardScaler` "
        "(`config_b`) normalizes mean/variance for Linear/SVR/PCA pipelines but has higher "
        "variance sensitivity on `km_driven` than `RobustScaler` (`config_c`). Downstream "
        "validation performance in Phase 06 will determine the optimal pairing per algorithm "
        "family.",
        "",
        "---",
        "",
        "## 4. Outlier Clipping Experiment (1%–99% Quantiles, No Row Deletion)",
        "",
        _format_md_table(clip_summary, float_digits=2),
        "",
        "- **Result:** All clipping thresholds are learned strictly from training-fold predictor "
        "distributions (zero use of `selling_price`, zero rows dropped). Observed fold-mean "
        "clipped percentages are tabulated above, with the unclipped baseline preserved.",
        "",
    ]
    return "\n".join(lines)
