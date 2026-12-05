"""Model-pipeline composition reusing Phase 05 transformers and target wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS
from cardekho.feature_engineering import (
    ALL_ENGINEERED_FEATURE_COLUMNS,
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    DomainFeatureEngineer,
)
from cardekho.logging_config import get_logger
from cardekho.model_registry import (
    RANDOM_STATE,
    ModelExperimentSpec,
    build_estimator_from_spec,
)
from cardekho.preprocessing import (
    PREPROCESSING_CONFIG_SPECS,
    StrictColumnValidator,
    build_categorical_pipeline,
    build_named_preprocessing_pipeline,
    build_numeric_pipeline,
    build_preprocessing_pipeline,
)

logger = get_logger(__name__)

NO_LOG_ENGINEERED_FEATURES: tuple[str, ...] = (
    "km_per_year",
    "age_x_km",
    "power_to_engine_ratio",
)


class NativeCategoricalPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe preprocessor emitting a clean DataFrame for native CatBoost categoricals.

    Reuses Phase 05 ``StrictColumnValidator``, optional ``DomainFeatureEngineer``, and
    median/mode ``SimpleImputer`` strictly inside training folds without OHE or leakage.
    """

    def __init__(
        self,
        *,
        include_feature_engineering: bool = False,
        include_log_features: bool = True,
        categorical_impute: str = "most_frequent",
    ) -> None:
        self.include_feature_engineering = include_feature_engineering
        self.include_log_features = include_log_features
        self.categorical_impute = categorical_impute

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803
        y: pd.Series | np.ndarray | None = None,
    ) -> NativeCategoricalPreprocessor:
        """Fit validator, optional domain feature engineering, and fold-level imputers."""
        del y
        self.validator_ = StrictColumnValidator(expected_columns=DOMAIN_FEATURE_COLUMNS)
        work = self.validator_.fit_transform(X)

        if self.include_feature_engineering:
            self.feature_engineer_: DomainFeatureEngineer | None = DomainFeatureEngineer(
                include_log_features=self.include_log_features,
            )
            work = self.feature_engineer_.fit_transform(work)
        else:
            self.feature_engineer_ = None

        numeric_cols = list(BASE_NUMERIC_FEATURES)
        if self.include_feature_engineering:
            extra_cols = (
                ALL_ENGINEERED_FEATURE_COLUMNS
                if self.include_log_features
                else NO_LOG_ENGINEERED_FEATURES
            )
            numeric_cols.extend(extra_cols)

        self.numeric_columns_ = tuple(numeric_cols)
        self.categorical_columns_ = tuple(BASE_CATEGORICAL_FEATURES)

        self.numeric_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.numeric_imputer_.fit(work.loc[:, list(self.numeric_columns_)])

        fill_val = "Unknown" if self.categorical_impute == "constant" else None
        self.categorical_imputer_ = SimpleImputer(
            strategy=self.categorical_impute,
            fill_value=fill_val,
            keep_empty_features=True,
        )
        self.categorical_imputer_.fit(work.loc[:, list(self.categorical_columns_)])

        self.output_feature_names_ = np.asarray(
            [*self.numeric_columns_, *self.categorical_columns_],
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Transform approved predictors into a clean typed DataFrame for CatBoost."""
        if not hasattr(self, "validator_"):
            raise RuntimeError(
                "NativeCategoricalPreprocessor must be fitted before calling transform()."
            )
        work = self.validator_.transform(X)
        if self.feature_engineer_ is not None:
            work = self.feature_engineer_.transform(work)

        num_arr = np.asarray(
            self.numeric_imputer_.transform(work.loc[:, list(self.numeric_columns_)]),
            dtype=float,
        )
        cat_arr = self.categorical_imputer_.transform(work.loc[:, list(self.categorical_columns_)])

        out_df = pd.DataFrame(num_arr, columns=list(self.numeric_columns_), index=work.index)
        for idx, col in enumerate(self.categorical_columns_):
            out_df[col] = pd.Series(cat_arr[:, idx], index=work.index).astype(str)
        return out_df

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return output column order."""
        del input_features
        if not hasattr(self, "output_feature_names_"):
            raise RuntimeError("NativeCategoricalPreprocessor must be fitted first.")
        return self.output_feature_names_.copy()


def _build_engineered_pipeline(
    *,
    numeric_scaler: str,
    include_log_features: bool,
) -> Pipeline:
    """Compose Phase 05 blocks for engineered features with toggleable ``log1p_*`` ablation."""
    extra_cols = (
        ALL_ENGINEERED_FEATURE_COLUMNS if include_log_features else NO_LOG_ENGINEERED_FEATURES
    )
    numeric_cols = [*BASE_NUMERIC_FEATURES, *extra_cols]
    categorical_cols = list(BASE_CATEGORICAL_FEATURES)

    numeric_pipe = build_numeric_pipeline(
        add_missing_indicator=False,
        scaler=numeric_scaler,
    )
    categorical_pipe = build_categorical_pipeline(
        impute_strategy="most_frequent",
        ohe_handle_unknown="ignore",
        min_frequency=None,
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_cols),
            ("categorical", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("validator", StrictColumnValidator(expected_columns=DOMAIN_FEATURE_COLUMNS)),
            (
                "feature_engineer",
                DomainFeatureEngineer(include_log_features=include_log_features),
            ),
            ("preprocessor", column_transformer),
        ]
    )


def _build_pca95_plus_ohe_pipeline() -> Pipeline:
    """Build experimental Phase 05 numeric PCA (95% variance) + OHE categorical pipeline."""
    numeric_pca_branch = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
        ]
    )
    categorical_pipe = build_categorical_pipeline(
        impute_strategy="most_frequent",
        ohe_handle_unknown="ignore",
        min_frequency=None,
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric_pca", numeric_pca_branch, list(BASE_NUMERIC_FEATURES)),
            ("categorical", categorical_pipe, list(BASE_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("validator", StrictColumnValidator(expected_columns=DOMAIN_FEATURE_COLUMNS)),
            ("preprocessor", column_transformer),
        ]
    )


def build_preprocessing_for_mode(mode_name: str) -> Pipeline | NativeCategoricalPreprocessor:
    """Build a cloneable Phase 05-backed preprocessing pipeline for ``mode_name``."""
    if mode_name in PREPROCESSING_CONFIG_SPECS:
        return build_named_preprocessing_pipeline(mode_name)
    if mode_name == "rare_grouped_standard":
        return build_preprocessing_pipeline(
            numeric_scaler="standard",
            add_missing_indicator=False,
            categorical_impute="most_frequent",
            ohe_handle_unknown="ignore",
            ohe_min_frequency=20,
            clip_quantiles=None,
            include_feature_engineering=False,
        )
    if mode_name == "engineered_no_log1p_standard":
        return _build_engineered_pipeline(
            numeric_scaler="standard",
            include_log_features=False,
        )
    if mode_name == "engineered_no_log1p_unscaled":
        return _build_engineered_pipeline(
            numeric_scaler="none",
            include_log_features=False,
        )
    if mode_name == "engineered_all_unscaled":
        return _build_engineered_pipeline(
            numeric_scaler="none",
            include_log_features=True,
        )
    if mode_name == "pca_numeric_95_plus_ohe":
        return _build_pca95_plus_ohe_pipeline()
    if mode_name == "native_catboost_base":
        return NativeCategoricalPreprocessor(
            include_feature_engineering=False,
            include_log_features=False,
        )
    if mode_name == "native_catboost_engineered_no_log1p":
        return NativeCategoricalPreprocessor(
            include_feature_engineering=True,
            include_log_features=False,
        )
    if mode_name == "native_catboost_engineered_all":
        return NativeCategoricalPreprocessor(
            include_feature_engineering=True,
            include_log_features=True,
        )
    raise ValueError(f"Unknown preprocessing_mode '{mode_name}'.")


def build_model_pipeline(spec: ModelExperimentSpec) -> Pipeline | TransformedTargetRegressor:
    """Construct a cloneable end-to-end modeling pipeline for ``spec``.

    When ``spec.target_transform == 'log1p'``, wraps the pipeline in
    ``TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`` so target
    transformations and inverse INR transformations remain leakage-safe and self-contained.
    """
    if spec.target_transform not in {"raw", "log1p"}:
        raise ValueError(
            f"Unsupported target_transform '{spec.target_transform}'; expected 'raw' or 'log1p'."
        )

    prep = build_preprocessing_for_mode(spec.preprocessing_mode)
    estimator = build_estimator_from_spec(spec)
    inner_pipeline = Pipeline(steps=[("prep", prep), ("regressor", estimator)])

    if spec.target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=inner_pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return inner_pipeline


def extract_fitted_feature_names(
    fitted_model: Pipeline | TransformedTargetRegressor,
) -> list[str]:
    """Extract post-preprocessing feature names from a fitted Phase 06 pipeline."""
    inner: Any = (
        fitted_model.regressor_
        if isinstance(fitted_model, TransformedTargetRegressor)
        else fitted_model
    )
    prep = inner.named_steps["prep"]
    if isinstance(prep, NativeCategoricalPreprocessor):
        return [str(c) for c in prep.get_feature_names_out()]
    if isinstance(prep, Pipeline) and "preprocessor" in prep.named_steps:
        return [str(c) for c in prep.named_steps["preprocessor"].get_feature_names_out()]
    return []
