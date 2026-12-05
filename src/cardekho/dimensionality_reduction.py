"""Training-fold-only numerical PCA dimensionality reduction experiments (Phase 05)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cardekho.cleaning_rules import (
    CATEGORICAL_DOMAIN_COLUMNS,
    DOMAIN_FEATURE_COLUMNS,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    extract_model_predictors,
    is_diagnostic_column,
)
from cardekho.feature_engineering import (
    ALL_ENGINEERED_FEATURE_COLUMNS,
    BASE_NUMERIC_FEATURES,
    DomainFeatureEngineer,
)
from cardekho.logging_config import get_logger
from cardekho.preprocessing import StrictColumnValidator
from cardekho.validation import validate_dataframe_non_empty

logger = get_logger(__name__)


def _validate_pca_numeric_columns(numeric_features: tuple[str, ...] | list[str]) -> list[str]:
    """Ensure initial PCA experiments strictly use approved numerical features only."""
    cols = list(numeric_features)
    if not cols:
        raise ValueError("PCA experiment requires at least one numerical feature.")

    forbidden_categoricals = [c for c in cols if c in CATEGORICAL_DOMAIN_COLUMNS]
    if forbidden_categoricals:
        raise ValueError(
            "Initial PCA experiments must operate on numerical features ONLY; "
            f"categorical columns rejected: {forbidden_categoricals}."
        )

    forbidden_leakage = [
        c
        for c in cols
        if c in {TARGET_COLUMN, RAW_INDEX_COLUMN, REDUNDANT_NAME_COLUMN, RECORD_ID_COLUMN}
        or is_diagnostic_column(c)
    ]
    if forbidden_leakage:
        raise ValueError(
            f"Forbidden non-predictor/target columns rejected from PCA: {forbidden_leakage}."
        )
    return cols


def build_numerical_pca_pipeline(
    *,
    n_components: float | int | None = None,
    include_feature_engineering: bool = False,
    random_state: int = 42,
) -> Pipeline:
    """Build a cloneable numerical-only PCA ``Pipeline`` (or ``no_pca`` baseline when ``None``).

    Args:
        n_components: Variance ratio in ``(0, 1)``, integer component count, or ``None`` for
            the ``no_pca`` scaled-numerical baseline.
        include_feature_engineering: When ``True``, applies ``DomainFeatureEngineer`` first and
            runs PCA over the 12 numerical features; when ``False``, uses the 6 base numericals.
        random_state: Deterministic seed passed to ``PCA``.

    Returns:
        Cloneable sklearn ``Pipeline`` accepting approved 11-column predictor frames, excluding
        all categorical, diagnostic, ID, and target columns.
    """
    if isinstance(n_components, bool):
        raise TypeError("n_components cannot be boolean.")
    if isinstance(n_components, float) and not (0.0 < n_components <= 1.0):
        raise ValueError(
            f"Float variance-threshold n_components must be in (0.0, 1.0], got {n_components}."
        )
    if isinstance(n_components, int) and n_components < 1:
        raise ValueError(f"Integer n_components must be >= 1, got {n_components}.")

    numeric_cols = list(BASE_NUMERIC_FEATURES)
    if include_feature_engineering:
        numeric_cols.extend(ALL_ENGINEERED_FEATURE_COLUMNS)
    validated_numeric = _validate_pca_numeric_columns(numeric_cols)

    numeric_branch = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    selector = ColumnTransformer(
        transformers=[("numeric_only", numeric_branch, validated_numeric)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, Any]] = [
        ("validator", StrictColumnValidator(expected_columns=DOMAIN_FEATURE_COLUMNS)),
    ]
    if include_feature_engineering:
        steps.append(("feature_engineer", DomainFeatureEngineer()))
    steps.append(("numeric_prep", selector))
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=random_state)))

    return Pipeline(steps=steps)


def run_pca_experiments(
    train_df: pd.DataFrame,
    *,
    cv_splitter: KFold | None = None,
    variance_thresholds: tuple[float, ...] = (0.90, 0.95, 0.99),
    include_engineered_options: tuple[bool, ...] = (False, True),
    random_state: int = 42,
) -> dict[str, Any]:
    """Run fold-isolated numerical-only PCA experiments strictly inside ``train_df`` CV folds.

    Every imputer, scaler, and PCA instance is fitted strictly on each training CV fold without
    ever touching ``selling_price``, categorical columns, ``validation.csv``, or ``test.csv``.
    """
    validate_dataframe_non_empty(train_df, name="pca_train_df")
    x_train = extract_model_predictors(train_df)
    splitter = cv_splitter or KFold(n_splits=5, shuffle=True, random_state=random_state)
    n_folds = splitter.get_n_splits()

    experiment_rows: list[dict[str, Any]] = []
    fold_variance_rows: list[dict[str, Any]] = []
    loading_rows: list[dict[str, Any]] = []

    for include_eng in include_engineered_options:
        space_label = "engineered_12_numeric" if include_eng else "base_6_numeric"
        numeric_cols = (
            [*BASE_NUMERIC_FEATURES, *ALL_ENGINEERED_FEATURE_COLUMNS]
            if include_eng
            else list(BASE_NUMERIC_FEATURES)
        )
        n_input_numeric = len(numeric_cols)

        # Baseline (no PCA) + full-component diagnostic fit inside each fold
        full_template = build_numerical_pca_pipeline(
            n_components=n_input_numeric,
            include_feature_engineering=include_eng,
            random_state=random_state,
        )
        baseline_template = build_numerical_pca_pipeline(
            n_components=None,
            include_feature_engineering=include_eng,
            random_state=random_state,
        )

        baseline_dims: list[int] = []
        fold_full_evr: list[np.ndarray] = []
        fold_abs_loadings: list[np.ndarray] = []
        fold1_loadings: np.ndarray | None = None

        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x_train), start=1):
            x_tr = x_train.iloc[tr_idx].copy(deep=True)
            x_va = x_train.iloc[va_idx].copy(deep=True)

            base_pipe = clone(baseline_template)
            base_pipe.fit(x_tr)
            z_tr = base_pipe.transform(x_tr)
            z_va = base_pipe.transform(x_va)
            if z_tr.shape[1] != n_input_numeric or z_va.shape[1] != n_input_numeric:
                raise AssertionError("Unexpected numerical baseline dimension.")
            baseline_dims.append(int(z_tr.shape[1]))

            full_pipe = clone(full_template)
            full_pipe.fit(x_tr)
            pca_step: PCA = full_pipe.named_steps["pca"]
            evr = np.asarray(pca_step.explained_variance_ratio_, dtype=float)
            cum_evr = np.cumsum(evr)
            fold_full_evr.append(evr)
            fold_abs_loadings.append(np.abs(pca_step.components_))
            if fold_idx == 1:
                fold1_loadings = pca_step.components_.copy()

            for comp_idx in range(len(evr)):
                fold_variance_rows.append(
                    {
                        "feature_space": space_label,
                        "fold": fold_idx,
                        "component": f"PC{comp_idx + 1}",
                        "component_index": comp_idx + 1,
                        "explained_variance_ratio": float(evr[comp_idx]),
                        "cumulative_explained_variance": float(cum_evr[comp_idx]),
                    }
                )

        # Record baseline row (no_pca)
        experiment_rows.append(
            {
                "experiment_id": f"EXP-PCA-{space_label.upper()}-NONE",
                "feature_space": space_label,
                "config": "no_pca",
                "hypothesis": (
                    "Preserve original scaled numerical features as interpretable unprojected "
                    "baseline."
                ),
                "fitting_boundary": "5-fold CV training slices of train.csv (X numeric only)",
                "input_numeric_dim": n_input_numeric,
                "components_min": int(min(baseline_dims)),
                "components_max": int(max(baseline_dims)),
                "components_mean": float(np.mean(baseline_dims)),
                "dim_reduction_pct": 0.0,
                "mean_cum_variance": 1.0,
                "decision": "Retain as primary interpretable baseline",
                "limitation": (
                    "Preserves collinearity (e.g., engine vs max_power) for unregularized OLS."
                ),
            }
        )

        # Evaluate each variance threshold inside the exact same 5 CV training folds
        for thresh in variance_thresholds:
            pca_template = build_numerical_pca_pipeline(
                n_components=thresh,
                include_feature_engineering=include_eng,
                random_state=random_state,
            )
            comp_counts: list[int] = []
            cum_variances: list[float] = []

            for _fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x_train), start=1):
                x_tr = x_train.iloc[tr_idx].copy(deep=True)
                x_va = x_train.iloc[va_idx].copy(deep=True)
                pipe = clone(pca_template)
                pipe.fit(x_tr)
                z_tr = pipe.transform(x_tr)
                z_va = pipe.transform(x_va)
                if z_tr.shape[1] != z_va.shape[1]:
                    raise AssertionError("PCA train/val component count mismatch.")
                pca_fitted: PCA = pipe.named_steps["pca"]
                comp_counts.append(int(pca_fitted.n_components_))
                cum_variances.append(float(np.sum(pca_fitted.explained_variance_ratio_)))

            mean_comps = float(np.mean(comp_counts))
            reduction_pct = float((1.0 - mean_comps / n_input_numeric) * 100.0)
            experiment_rows.append(
                {
                    "experiment_id": f"EXP-PCA-{space_label.upper()}-{int(round(thresh * 100))}",
                    "feature_space": space_label,
                    "config": f"pca_var_{thresh:.2f}",
                    "hypothesis": (
                        f"Retain {thresh * 100:.0f}% numerical variance to measure effective "
                        f"compression vs interpretability loss across {n_input_numeric} features."
                    ),
                    "fitting_boundary": "5-fold CV training slices of train.csv (X numeric only)",
                    "input_numeric_dim": n_input_numeric,
                    "components_min": int(min(comp_counts)),
                    "components_max": int(max(comp_counts)),
                    "components_mean": mean_comps,
                    "dim_reduction_pct": reduction_pct,
                    "mean_cum_variance": float(np.mean(cum_variances)),
                    "decision": (
                        "Experimental only; do not mandate globally (preserve raw features)"
                    ),
                    "limitation": (
                        "Linear combinations obscure vehicle_age/km_driven/max_power units "
                        "needed for business interpretation and Phase 09 UI."
                    ),
                }
            )

        # Summarize loadings for PC1..PC3 using Fold-1 signed loadings + 5-fold mean |loading|
        mean_abs_loadings = np.mean(np.stack(fold_abs_loadings, axis=0), axis=0)
        n_show_pcs = min(3, n_input_numeric)
        if fold1_loadings is None:
            raise AssertionError("Expected fold1_loadings to be populated.")
        for pc_idx in range(n_show_pcs):
            for feat_idx, feat_name in enumerate(numeric_cols):
                loading_rows.append(
                    {
                        "feature_space": space_label,
                        "component": f"PC{pc_idx + 1}",
                        "feature": feat_name,
                        "fold1_loading": float(fold1_loadings[pc_idx, feat_idx]),
                        "mean_abs_loading_5fold": float(mean_abs_loadings[pc_idx, feat_idx]),
                    }
                )

    fold_var_df = pd.DataFrame(fold_variance_rows)
    component_summary_df = (
        fold_var_df.groupby(["feature_space", "component_index", "component"], sort=False)
        .agg(
            mean_explained_variance_ratio=("explained_variance_ratio", "mean"),
            std_explained_variance_ratio=("explained_variance_ratio", "std"),
            mean_cumulative_variance=("cumulative_explained_variance", "mean"),
        )
        .reset_index()
    )

    experiments_df = pd.DataFrame(experiment_rows)
    loadings_df = (
        pd.DataFrame(loading_rows)
        .sort_values(
            ["feature_space", "component", "mean_abs_loading_5fold"],
            ascending=[True, True, False],
        )
        .reset_index(drop=True)
    )

    logger.info(
        "Completed %d PCA experiments across %d training folds.",
        len(experiments_df),
        n_folds,
    )
    return {
        "n_folds": n_folds,
        "experiments_df": experiments_df,
        "component_summary_df": component_summary_df,
        "fold_variance_df": fold_var_df,
        "loadings_df": loadings_df,
    }


def _format_md_table(df: pd.DataFrame, float_digits: int = 4) -> str:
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
                cells.append(f"{float(val):,.{float_digits}f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_dimensionality_reduction_report(results: dict[str, Any], n_train_rows: int) -> str:
    """Render `reports/dimensionality_reduction_report.md` from numerical-only CV PCA runs."""
    exp_df = results["experiments_df"]
    comp_df = results["component_summary_df"]
    loadings_df = results["loadings_df"]

    base_comp = comp_df.loc[comp_df["feature_space"] == "base_6_numeric"]
    eng_comp = comp_df.loc[comp_df["feature_space"] == "engineered_12_numeric"]

    top_base_load = loadings_df.loc[loadings_df["feature_space"] == "base_6_numeric"].head(12)
    top_eng_load = loadings_df.loc[
        (loadings_df["feature_space"] == "engineered_12_numeric")
        & (loadings_df["component"].isin(["PC1", "PC2"]))
    ].head(12)

    base_95 = exp_df.loc[
        (exp_df["feature_space"] == "base_6_numeric") & (exp_df["config"] == "pca_var_0.95")
    ]
    eng_95 = exp_df.loc[
        (exp_df["feature_space"] == "engineered_12_numeric") & (exp_df["config"] == "pca_var_0.95")
    ]
    base_95_note = (
        f"On the 6 base numerical features, retaining 95% variance keeps "
        f"`{base_95.iloc[0]['components_mean']:.1f}` of `6` components "
        f"({base_95.iloc[0]['dim_reduction_pct']:.1f}% reduction)."
        if not base_95.empty
        else ""
    )
    eng_95_note = (
        f"On the 12 engineered numerical features, retaining 95% variance keeps "
        f"`{eng_95.iloc[0]['components_mean']:.1f}` of `12` components "
        f"({eng_95.iloc[0]['dim_reduction_pct']:.1f}% reduction)."
        if not eng_95.empty
        else ""
    )

    base_95_comps_text = (
        f"{base_95.iloc[0]['components_mean']:.1f}/6" if not base_95.empty else "evaluated"
    )
    lines = [
        "# Phase 05 Dimensionality Reduction (PCA) Report — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing",
        f"- **Training Source:** `data/processed/train.csv` ONLY (`{n_train_rows:,}` rows)",
        "- **Scope Rules Enforced:**",
        "  - Numerical features ONLY (all categorical OHE features excluded from initial PCA).",
        "  - Target `selling_price`, IDs, and all `dq_flag_*` columns strictly excluded.",
        "  - `SimpleImputer(median)` + `StandardScaler` + `PCA` fitted inside each 5-fold CV "
        "training split (`KFold(n_splits=5, shuffle=True, random_state=42)`).",
        "  - `validation.csv` and `test.csv` never touched.",
        "",
        "---",
        "",
        "## 1. Experiment Register (`no_pca` Baseline vs Variance Thresholds)",
        "",
        _format_md_table(
            exp_df[
                [
                    "experiment_id",
                    "feature_space",
                    "config",
                    "input_numeric_dim",
                    "components_min",
                    "components_max",
                    "components_mean",
                    "dim_reduction_pct",
                    "mean_cum_variance",
                    "decision",
                ]
            ],
            float_digits=3,
        ),
        "",
        "---",
        "",
        "## 2. Explained Variance Profile Across 5 Training Folds",
        "",
        "### Base Numerical Features (6 columns)",
        "",
        _format_md_table(base_comp, float_digits=4),
        "",
        "### Engineered Numerical Features (12 columns)",
        "",
        _format_md_table(eng_comp, float_digits=4),
        "",
        "---",
        "",
        "## 3. Principal Component Loadings (Fold 1 Signed & 5-Fold Mean |Loading|)",
        "",
        "### Base 6 Numerical Features (PC1–PC3)",
        "",
        _format_md_table(top_base_load, float_digits=4),
        "",
        "### Engineered 12 Numerical Features (PC1–PC2 Top Weights)",
        "",
        _format_md_table(top_eng_load, float_digits=4),
        "",
        "---",
        "",
        "## 4. Assessment: Does PCA Meaningfully Reduce the Numerical Space?",
        "",
        f"- {base_95_note}",
        f"- {eng_95_note}",
        "- **Critical Evaluation:** The base numerical space already has only **6** domain "
        "features (`vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`). "
        f"At 95% variance on base features (`{base_95_comps_text}` components retained), "
        "PCA provides limited compression while obscuring direct unit interpretability "
        "(years, km, cc, BHP) needed for explainability and pricing intelligence. "
        "On the 12-feature engineered space (where `log1p_*` and raw features share linear "
        "variance), PCA yields stronger relative reduction, but remains strictly "
        "**experimental** (optionally tested for linear/SVR collinearity in Phase 06) and is "
        "**not** mandated globally.",
        "",
    ]
    return "\n".join(lines)
