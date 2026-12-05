"""Training-fold-only regression feature selection and stability experiments (Phase 05)."""

from __future__ import annotations

from functools import partial
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_regression,
    mutual_info_regression,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import TARGET_COLUMN, extract_model_predictors
from cardekho.logging_config import get_logger
from cardekho.preprocessing import build_named_preprocessing_pipeline
from cardekho.validation import validate_dataframe_non_empty, validate_target_series

logger = get_logger(__name__)


def deterministic_mutual_info_regression(
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    *,
    random_state: int = 42,
) -> np.ndarray:
    """Deterministic wrapper around ``mutual_info_regression`` fixing ``random_state``."""
    return mutual_info_regression(X, y, random_state=random_state)


def compute_pairwise_jaccard(feature_sets: list[set[str]]) -> float:
    """Compute mean pairwise Jaccard similarity across fold-selected feature sets."""
    if len(feature_sets) < 2:
        return 1.0
    similarities: list[float] = []
    for set_a, set_b in combinations(feature_sets, 2):
        union = set_a | set_b
        if not union:
            similarities.append(1.0)
        else:
            similarities.append(float(len(set_a & set_b) / len(union)))
    return float(np.mean(similarities))


def build_feature_selection_pipeline(
    *,
    preprocessing_config: str = "config_i_engineered_standard",
    selector_method: str = "f_regression",
    k: int = 25,
    variance_threshold: float = 0.0,
    random_state: int = 42,
) -> Pipeline:
    """Build a cloneable preprocessing + regression-feature-selection ``Pipeline``."""
    if k < 1:
        raise ValueError(f"SelectKBest k must be >= 1, got {k}.")
    if variance_threshold < 0.0:
        raise ValueError(f"variance_threshold must be >= 0.0, got {variance_threshold}.")

    base_pipe = build_named_preprocessing_pipeline(preprocessing_config)
    steps = list(base_pipe.steps)

    if selector_method == "variance_threshold":
        steps.append(("selector", VarianceThreshold(threshold=variance_threshold)))
    elif selector_method == "f_regression":
        steps.append(("selector", SelectKBest(score_func=f_regression, k=k)))
    elif selector_method == "mutual_info_regression":
        mi_func = partial(deterministic_mutual_info_regression, random_state=random_state)
        steps.append(("selector", SelectKBest(score_func=mi_func, k=k)))
    else:
        raise ValueError(
            f"Unsupported selector_method '{selector_method}'. "
            "Use 'variance_threshold', 'f_regression', or 'mutual_info_regression'."
        )
    return Pipeline(steps=steps)


def run_feature_selection_experiments(
    train_df: pd.DataFrame,
    *,
    cv_splitter: KFold | None = None,
    preprocessing_config: str = "config_i_engineered_standard",
    variance_thresholds: tuple[float, ...] = (0.0, 0.001, 0.01),
    k_values: tuple[int, ...] = (10, 25, 50, 100),
    random_state: int = 42,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Run fold-isolated VarianceThreshold, f_regression, and mutual_info stability checks.

    All preprocessing and feature selection steps are fitted strictly inside each training fold
    of ``train_df`` (never globally across all training rows, and never on validation or test).
    """
    validate_dataframe_non_empty(train_df, name="feature_selection_train_df")
    x_train = extract_model_predictors(train_df, target_col=target_col)
    validate_target_series(train_df[target_col], name=target_col)
    if (train_df[target_col] <= 0).any():
        raise ValueError("Target values must remain strictly positive INR.")
    y_train = train_df[target_col].to_numpy(dtype=float)

    splitter = cv_splitter or KFold(n_splits=5, shuffle=True, random_state=random_state)
    n_folds = splitter.get_n_splits()
    base_template = build_named_preprocessing_pipeline(preprocessing_config)

    # Fit preprocessing strictly inside each training fold ONCE per fold and cache transformed mats
    fold_cache: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, _va_idx) in enumerate(splitter.split(x_train), start=1):
        x_tr = x_train.iloc[tr_idx].copy(deep=True)
        y_tr = y_train[tr_idx]

        pre_pipe = clone(base_template)
        pre_pipe.fit(x_tr)
        x_tr_mat = np.asarray(pre_pipe.transform(x_tr), dtype=float)
        raw_names = pre_pipe.named_steps["preprocessor"].get_feature_names_out()
        feature_names = [str(name) for name in raw_names]

        f_scores, f_pvals = f_regression(x_tr_mat, y_tr)
        # Clean potential NaNs in f_regression for constant columns
        f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0, neginf=0.0)
        f_pvals = np.nan_to_num(f_pvals, nan=1.0)
        mi_scores = mutual_info_regression(x_tr_mat, y_tr, random_state=random_state)

        fold_cache.append(
            {
                "fold": fold_idx,
                "n_train": int(len(x_tr)),
                "x_tr_mat": x_tr_mat,
                "y_tr": y_tr,
                "feature_names": feature_names,
                "f_scores": f_scores,
                "f_pvals": f_pvals,
                "mi_scores": mi_scores,
            }
        )

    # 1. VarianceThreshold experiments across folds
    variance_rows: list[dict[str, Any]] = []
    variance_stability_rows: list[dict[str, Any]] = []
    for thresh in variance_thresholds:
        fold_sets: list[set[str]] = []
        retained_counts: list[int] = []
        dropped_counts: list[int] = []
        input_counts: list[int] = []
        for fc in fold_cache:
            vt = VarianceThreshold(threshold=thresh)
            vt.fit(fc["x_tr_mat"])
            mask = vt.get_support()
            selected = {name for name, keep in zip(fc["feature_names"], mask, strict=True) if keep}
            fold_sets.append(selected)
            input_counts.append(len(fc["feature_names"]))
            retained_counts.append(int(np.sum(mask)))
            dropped_counts.append(int(len(fc["feature_names"]) - int(np.sum(mask))))
            variance_rows.append(
                {
                    "threshold": float(thresh),
                    "fold": fc["fold"],
                    "n_input_features": int(len(fc["feature_names"])),
                    "n_retained": int(np.sum(mask)),
                    "n_dropped": int(len(fc["feature_names"]) - int(np.sum(mask))),
                }
            )
        variance_stability_rows.append(
            {
                "experiment_id": f"EXP-FS-VT-{thresh}",
                "method": "VarianceThreshold",
                "parameter": f"threshold={thresh}",
                "mean_input_dim": float(np.mean(input_counts)),
                "mean_selected_dim": float(np.mean(retained_counts)),
                "mean_dropped_dim": float(np.mean(dropped_counts)),
                "mean_jaccard_stability": compute_pairwise_jaccard(fold_sets),
                "core_5of5_features": len(set.intersection(*fold_sets)) if fold_sets else 0,
            }
        )

    # 2. SelectKBest (f_regression and mutual_info_regression) across folds & k values
    kbest_summary_rows: list[dict[str, Any]] = []
    feature_frequency_rows: list[dict[str, Any]] = []

    for method_label, score_key in (
        ("f_regression", "f_scores"),
        ("mutual_info_regression", "mi_scores"),
    ):
        for k in k_values:
            if k < 1:
                raise ValueError(f"k must be >= 1, got {k}.")
            fold_sets = []
            bounded_ks: list[int] = []
            input_dims: list[int] = []
            feature_counts: dict[str, int] = {}
            feature_score_sums: dict[str, float] = {}

            for fc in fold_cache:
                names = fc["feature_names"]
                scores = fc[score_key]
                n_avail = len(names)
                eff_k = min(int(k), n_avail)
                bounded_ks.append(eff_k)
                input_dims.append(n_avail)

                # Deterministic argsort descending (tie-break by name index cleanly)
                top_idx = np.argsort(-scores, kind="mergesort")[:eff_k]
                selected = {names[i] for i in top_idx}
                fold_sets.append(selected)

                for name, sc in zip(names, scores, strict=True):
                    feature_score_sums[name] = feature_score_sums.get(name, 0.0) + float(sc)
                for name in selected:
                    feature_counts[name] = feature_counts.get(name, 0) + 1

            core_count = sum(1 for c in feature_counts.values() if c == n_folds)
            kbest_summary_rows.append(
                {
                    "experiment_id": f"EXP-FS-{method_label.upper()}-K{k}",
                    "method": method_label,
                    "requested_k": int(k),
                    "effective_k_min": int(min(bounded_ks)),
                    "effective_k_max": int(max(bounded_ks)),
                    "mean_input_dim": float(np.mean(input_dims)),
                    "mean_jaccard_stability": compute_pairwise_jaccard(fold_sets),
                    "core_5of5_features": int(core_count),
                    "ever_selected_features": int(len(feature_counts)),
                }
            )

            for feat_name, sel_count in feature_counts.items():
                feature_frequency_rows.append(
                    {
                        "method": method_label,
                        "requested_k": int(k),
                        "feature": feat_name,
                        "selected_folds": int(sel_count),
                        "n_folds": int(n_folds),
                        "selection_frequency": float(sel_count / n_folds),
                        "mean_fold_score": float(feature_score_sums[feat_name] / n_folds),
                    }
                )

    freq_df = (
        pd.DataFrame(feature_frequency_rows)
        .sort_values(
            ["method", "requested_k", "selected_folds", "mean_fold_score"],
            ascending=[True, True, False, False],
        )
        .reset_index(drop=True)
    )

    logger.info(
        "Completed fold-isolated feature selection experiments across %d folds (%s).",
        n_folds,
        preprocessing_config,
    )
    return {
        "preprocessing_config": preprocessing_config,
        "n_folds": n_folds,
        "variance_fold_df": pd.DataFrame(variance_rows),
        "variance_stability_df": pd.DataFrame(variance_stability_rows),
        "kbest_summary_df": pd.DataFrame(kbest_summary_rows),
        "feature_frequency_df": freq_df,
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


def build_feature_selection_report(results: dict[str, Any], n_train_rows: int) -> str:
    """Render `reports/feature_selection_report.md` from fold-isolated selection outputs."""
    var_stab = results["variance_stability_df"]
    kbest_sum = results["kbest_summary_df"]
    freq_df = results["feature_frequency_df"]

    available_ks = sorted(freq_df["requested_k"].unique().tolist())
    display_k = 25 if 25 in available_ks else (available_ks[-1] if available_ks else 25)
    top_f25 = freq_df.loc[
        (freq_df["method"] == "f_regression") & (freq_df["requested_k"] == display_k)
    ].head(15)
    top_mi25 = freq_df.loc[
        (freq_df["method"] == "mutual_info_regression") & (freq_df["requested_k"] == display_k)
    ].head(15)

    exp_reg_rows = []
    for row in var_stab.itertuples(index=False):
        exp_reg_rows.append(
            {
                "experiment_id": row.experiment_id,
                "hypothesis": "Remove constant/near-constant OHE features via fold variance.",
                "fitting_boundary": "5-fold CV training slices of train.csv",
                "output_dim": f"{row.mean_selected_dim:.1f} / {row.mean_input_dim:.1f}",
                "stability_jaccard": row.mean_jaccard_stability,
                "decision": "Investigate further (low OHE variance != low predictive value)",
            }
        )
    for row in kbest_sum.itertuples(index=False):
        exp_reg_rows.append(
            {
                "experiment_id": row.experiment_id,
                "hypothesis": f"Top-{row.requested_k} univariate {row.method} selection.",
                "fitting_boundary": "5-fold CV training slices of train.csv",
                "output_dim": f"{row.effective_k_max} / {row.mean_input_dim:.1f}",
                "stability_jaccard": row.mean_jaccard_stability,
                "decision": "Retain as Phase 06 selection candidate (never pre-filter test/val)",
            }
        )

    lines = [
        "# Phase 05 Feature Selection & Stability Report — CarDekho Used-Car Price Intelligence",
        "",
        "- **Phase:** Phase 05 — Feature Engineering and Leakage-Safe Preprocessing",
        f"- **Training Source:** `data/processed/train.csv` ONLY (`{n_train_rows:,}` rows)",
        f"- **Preprocessing Pipeline Used:** `{results['preprocessing_config']}` "
        "(fitted strictly inside each training fold)",
        "- **CV Strategy:** `KFold(n_splits=5, shuffle=True, random_state=42)` (no global "
        "pre-CV ranking; `validation.csv` and `test.csv` untouched).",
        "- **Scope Boundaries:** Regression-only selectors (`VarianceThreshold`, `f_regression`, "
        "`mutual_info_regression` with `random_state=42`). No causal claims; permutation "
        "importance is deferred to Phase 06–08 model development/explainability.",
        "",
        "---",
        "",
        "## 1. Experiment Register",
        "",
        _format_md_table(pd.DataFrame(exp_reg_rows), float_digits=4),
        "",
        "---",
        "",
        "## 2. VarianceThreshold Results",
        "",
        _format_md_table(var_stab, float_digits=4),
        "",
        "> **Important Methodological Caution:** In sparse one-hot encoded matrices, rare vehicle "
        "brands/models (such as Ferrari, Rolls-Royce, Porsche, or rare luxury trims) naturally "
        "exhibit tiny Bernoulli variance $p(1-p)$ even though they strongly impact "
        "`selling_price`. Low variance does **not** imply low predictive value; aggressive "
        "variance thresholding (`>= 0.01`) drops informative luxury indicators and must only be "
        "applied if validated.",
        "",
        "---",
        "",
        "## 3. SelectKBest Stability Across 5 Folds (`f_regression` & `mutual_info_regression`)",
        "",
        _format_md_table(kbest_sum, float_digits=4),
        "",
        "### Top Stable Features — `f_regression` (k=25 or max available)",
        "",
        _format_md_table(top_f25, float_digits=4),
        "",
        "### Top Stable Features — `mutual_info_regression` (k=25 or max, random_state=42)",
        "",
        _format_md_table(top_mi25, float_digits=4),
        "",
        "- **Caveat:** Univariate `f_regression` and `mutual_info_regression` reflect statistical "
        "association on training folds, **not** causal effects, and do not capture multi-feature "
        "interactions evaluated later by tree ensembles and SHAP/permutation importance.",
        "",
    ]
    return "\n".join(lines)
