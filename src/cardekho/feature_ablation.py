"""Phase 08 Workstream 3: Controlled feature-group ablation on train CV and validation."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
)
from cardekho.explainability import load_non_test_partitions
from cardekho.feature_engineering import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES
from cardekho.logging_config import get_logger
from cardekho.model_artifacts import MODEL_SELECTION_LOCK_FILENAME, load_selection_lock
from cardekho.model_evaluation import (
    compute_regression_metrics,
    verify_train_validation_disjoint,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec, build_estimator_from_spec
from cardekho.preprocessing import (
    StrictColumnValidator,
    build_categorical_pipeline,
    build_numeric_pipeline,
)
from cardekho.splitting import create_training_cv_splitter
from cardekho.utils import dataframe_to_markdown, ensure_directory, get_project_root
from cardekho.validation import validate_dataframe_non_empty, validate_target_series

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

ABLATION_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "vehicle_identity": ("brand", "model"),
    "usage": ("vehicle_age", "km_driven", "mileage"),
    "mechanical_specs": ("engine", "max_power", "seats"),
    "transaction": ("seller_type", "fuel_type", "transmission_type"),
}


@dataclass(frozen=True)
class AblationExperimentSpec:
    """Immutable specification for one controlled Phase 08 ablation run."""

    experiment_id: str
    label: str
    removed_group: str | None
    removed_features: tuple[str, ...]
    included_features: tuple[str, ...]
    rationale: str


def build_ablation_experiment_matrix() -> tuple[AblationExperimentSpec, ...]:
    """Construct the 5 controlled Phase 08 feature-group ablation experiments."""
    all_groups_flat = [feat for feats in ABLATION_FEATURE_GROUPS.values() for feat in feats]
    if sorted(all_groups_flat) != sorted(DOMAIN_FEATURE_COLUMNS):
        raise ValueError(
            "Ablation feature groups do not form an exact partition of the 11 predictors."
        )

    specs: list[AblationExperimentSpec] = [
        AblationExperimentSpec(
            experiment_id="P08-ABL-ALL11",
            label="All 11 Approved Predictors (Reference)",
            removed_group="none",
            removed_features=(),
            included_features=tuple(DOMAIN_FEATURE_COLUMNS),
            rationale="Full 11-predictor reference matching locked Phase 07 model configuration.",
        )
    ]

    group_meta = {
        "vehicle_identity": (
            "P08-ABL-NO-IDENTITY",
            "Without Vehicle Identity (brand, model)",
            "Quantifies incremental value of brand/model identifiers beyond mechanical specs.",
        ),
        "usage": (
            "P08-ABL-NO-USAGE",
            "Without Usage (vehicle_age, km_driven, mileage)",
            "Quantifies loss when age, odometer usage, and fuel economy are withheld.",
        ),
        "mechanical_specs": (
            "P08-ABL-NO-MECH",
            "Without Mechanical Specs (engine, max_power, seats)",
            "Tests how well brand/model proxies substitute for displacement, BHP, and seating.",
        ),
        "transaction": (
            "P08-ABL-NO-TRANS",
            "Without Transaction Traits (seller_type, fuel_type, transmission_type)",
            "Evaluates price sensitivity to channel, powertrain fuel, and transmission type.",
        ),
    }

    for group_name, group_cols in ABLATION_FEATURE_GROUPS.items():
        exp_id, label, rationale = group_meta[group_name]
        remaining = tuple(col for col in DOMAIN_FEATURE_COLUMNS if col not in group_cols)
        specs.append(
            AblationExperimentSpec(
                experiment_id=exp_id,
                label=label,
                removed_group=group_name,
                removed_features=tuple(group_cols),
                included_features=remaining,
                rationale=rationale,
            )
        )
    return tuple(specs)


def build_ablation_pipeline(
    included_features: Sequence[str],
    lock_payload: Mapping[str, Any],
) -> TransformedTargetRegressor:
    """Build a cloneable fold-isolated pipeline matching locked Phase 07 estimator/target rules."""
    cols = tuple(included_features)
    if not cols:
        raise ValueError("Ablation experiment must retain at least 1 approved predictor.")
    unknown = [c for c in cols if c not in DOMAIN_FEATURE_COLUMNS]
    if unknown:
        raise ValueError(f"Invalid ablation predictor(s): {unknown}")
    assert_no_diagnostic_or_target_leakage(list(cols))

    numeric_cols = [c for c in BASE_NUMERIC_FEATURES if c in cols]
    cat_cols = [c for c in BASE_CATEGORICAL_FEATURES if c in cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                build_numeric_pipeline(add_missing_indicator=False, scaler="none"),
                numeric_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "categorical",
                build_categorical_pipeline(
                    impute_strategy="most_frequent",
                    ohe_handle_unknown="ignore",
                    min_frequency=None,
                ),
                cat_cols,
            )
        )

    col_tx = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    prep_pipe = Pipeline(
        steps=[
            ("validator", StrictColumnValidator(expected_columns=cols)),
            ("preprocessor", col_tx),
        ]
    )

    spec = ModelExperimentSpec(
        experiment_id=str(lock_payload["selected_experiment_id"]),
        model_family=str(lock_payload["model_family"]),
        model_variant=str(lock_payload.get("model_variant", lock_payload["model_family"])),
        preprocessing_mode=str(lock_payload["preprocessing_configuration"]["preprocessing_mode"]),
        target_transform=str(lock_payload["target_transformation"]),
        estimator_params=tuple(sorted(dict(lock_payload["hyperparameters"]).items())),
        rationale="Controlled Phase 08 ablation estimator with locked Phase 07 config.",
    )
    estimator = build_estimator_from_spec(spec)
    inner = Pipeline(steps=[("prep", prep_pipe), ("regressor", estimator)])
    return TransformedTargetRegressor(
        regressor=inner,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _prepare_subset_xy(
    df: pd.DataFrame,
    included_features: Sequence[str],
    *,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    validate_dataframe_non_empty(df, name="ablation_df")
    assert_no_diagnostic_or_target_leakage(list(included_features), target_col=target_col)
    x_df = df.loc[:, list(included_features)].copy(deep=True).reset_index(drop=True)
    y_series = df[target_col].copy(deep=True).reset_index(drop=True)
    validate_target_series(y_series, name=target_col)
    if (y_series <= 0).any():
        raise ValueError(f"Target '{target_col}' must be strictly positive INR.")
    return x_df, y_series


def run_single_ablation_experiment(
    ablation_spec: AblationExperimentSpec,
    lock_payload: Mapping[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run training-only K-fold CV then validation evaluation for one ablation subset."""
    verify_train_validation_disjoint(train_df, val_df)
    x_train, y_train = _prepare_subset_xy(train_df, ablation_spec.included_features)
    x_val, y_val = _prepare_subset_xy(val_df, ablation_spec.included_features)

    cv_splitter = create_training_cv_splitter(
        train_df, n_splits=cv_splits, random_state=random_state
    )
    base_pipeline = build_ablation_pipeline(ablation_spec.included_features, lock_payload)

    fold_maes: list[float] = []
    fold_rmses: list[float] = []
    fold_r2s: list[float] = []
    fold_mdapes: list[float] = []
    t0 = time.perf_counter()

    for tr_idx, va_idx in cv_splitter.split(x_train):
        fold_pipe = clone(base_pipeline)
        fold_pipe.fit(x_train.iloc[tr_idx], y_train.iloc[tr_idx])
        fold_preds = np.asarray(fold_pipe.predict(x_train.iloc[va_idx]), dtype=np.float64)
        metrics = compute_regression_metrics(
            y_train.iloc[va_idx],
            fold_preds,
            context=f"{ablation_spec.experiment_id}_cv_fold",
        )
        fold_maes.append(float(metrics["mae"]))
        fold_rmses.append(float(metrics["rmse"]))
        fold_r2s.append(float(metrics["r2"]))
        fold_mdapes.append(float(metrics["mdape"]))

    # Fit on full train_df only and evaluate once on validation.csv AFTER CV
    val_pipe = clone(base_pipeline)
    val_pipe.fit(x_train, y_train)
    val_preds = np.asarray(val_pipe.predict(x_val), dtype=np.float64)
    val_metrics = compute_regression_metrics(
        y_val,
        val_preds,
        context=f"{ablation_spec.experiment_id}_validation",
    )
    elapsed_sec = time.perf_counter() - t0

    return {
        "experiment_id": ablation_spec.experiment_id,
        "label": ablation_spec.label,
        "removed_group": ablation_spec.removed_group,
        "removed_features": ", ".join(ablation_spec.removed_features) or "none",
        "included_features": ", ".join(ablation_spec.included_features),
        "n_included_features": len(ablation_spec.included_features),
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes, ddof=1)),
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_r2_mean": float(np.mean(fold_r2s)),
        "cv_mdape_mean": float(np.mean(fold_mdapes)),
        "val_mae": float(val_metrics["mae"]),
        "val_rmse": float(val_metrics["rmse"]),
        "val_r2": float(val_metrics["r2"]),
        "val_mdape": float(val_metrics["mdape"]),
        "val_negative_pred_count": int(val_metrics["negative_pred_count"]),
        "runtime_sec": float(elapsed_sec),
        "rationale": ablation_spec.rationale,
    }


def run_feature_ablation_experiments(
    *,
    project_root: Path | None = None,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute all 5 controlled feature-ablation experiments and persist CSV, report & figure."""
    root = project_root or get_project_root()
    reports_dir = ensure_directory(root / "reports")
    figures_dir = ensure_directory(reports_dir / "figures")
    lock_payload = load_selection_lock(root / "models" / MODEL_SELECTION_LOCK_FILENAME)
    data_bundle = load_non_test_partitions(root)
    train_df = data_bundle["train_df"]
    val_df = data_bundle["validation_df"]

    specs = build_ablation_experiment_matrix()
    rows = [
        run_single_ablation_experiment(
            spec,
            lock_payload,
            train_df,
            val_df,
            cv_splits=cv_splits,
            random_state=random_state,
        )
        for spec in specs
    ]
    results_df = pd.DataFrame(rows)

    ref_row = results_df.loc[results_df["experiment_id"] == "P08-ABL-ALL11"].iloc[0]
    ref_cv_mae = float(ref_row["cv_mae_mean"])
    ref_val_mae = float(ref_row["val_mae"])
    ref_val_r2 = float(ref_row["val_r2"])

    results_df["delta_cv_mae_inr"] = results_df["cv_mae_mean"] - ref_cv_mae
    results_df["delta_val_mae_inr"] = results_df["val_mae"] - ref_val_mae
    results_df["delta_val_mae_pct"] = results_df["delta_val_mae_inr"] / ref_val_mae * 100.0
    results_df["delta_val_r2"] = results_df["val_r2"] - ref_val_r2

    csv_path = reports_dir / "feature_ablation_results.csv"
    results_df.to_csv(csv_path, index=False)

    # Visualization
    fig_path = figures_dir / "feature_ablation_comparison.png"
    plot_df = results_df.sort_values("val_mae", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = [
        "#2ca02c" if eid == "P08-ABL-ALL11" else "#1f77b4" for eid in plot_df["experiment_id"]
    ]
    axes[0].barh(plot_df["label"], plot_df["val_mae"], color=colors)
    axes[0].axvline(ref_val_mae, color="#d62728", linestyle="--", linewidth=1.1)
    axes[0].set_xlabel("Validation MAE (INR)")
    axes[0].set_title("Validation MAE Across Feature-Group Ablations")

    axes[1].barh(
        plot_df["label"],
        plot_df["cv_mae_mean"],
        xerr=plot_df["cv_mae_std"],
        color=colors,
        capsize=4,
    )
    axes[1].axvline(ref_cv_mae, color="#d62728", linestyle="--", linewidth=1.1)
    axes[1].set_xlabel("5-Fold Training CV MAE (INR)")
    axes[1].set_title("Training 5-Fold CV MAE ± Std (seed=42)")

    fig.suptitle(
        f"Controlled Feature-Group Ablation ({lock_payload['selected_experiment_id']} Config; "
        f"Train=10,670, Val=2,287; test.csv Untouched)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    report_md = build_feature_ablation_report(results_df, lock_payload)
    report_path = reports_dir / "feature_ablation_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "results_df": results_df,
        "csv_path": csv_path,
        "report_path": report_path,
        "figure_path": fig_path,
    }


def build_feature_ablation_report(
    results_df: pd.DataFrame,
    lock_payload: Mapping[str, Any],
) -> str:
    """Render ``reports/feature_ablation_report.md`` summarizing ablation results and caveats."""
    ref = results_df.loc[results_df["experiment_id"] == "P08-ABL-ALL11"].iloc[0]
    ablations_only = results_df.loc[results_df["experiment_id"] != "P08-ABL-ALL11"].sort_values(
        "delta_val_mae_inr", ascending=False
    )
    most_critical = ablations_only.iloc[0]
    least_loss = ablations_only.iloc[-1]

    lines = [
        "# Phase 08 Controlled Feature-Group Ablation Report",
        "",
        "## 1. Experimental Protocol & Safeguards",
        (
            f"- **Model Configuration:** Locked Phase 07 architecture "
            f"(`{lock_payload['selected_experiment_id']}` | `{lock_payload['model_family']}` | "
            "`log1p` target) fitted cleanly from scratch per experiment without touching "
            "`models/final_model.joblib` or `data/processed/test.csv`."
        ),
        (
            f"- **Cross-Validation:** Identical `KFold(n_splits=5, shuffle=True, "
            f"random_state={RANDOM_STATE})` on `train.csv` (`10,670` rows) with "
            "fold-isolated preprocessing."
        ),
        (
            "- **Holdout Check:** Fitted once on full `train.csv` and scored on "
            "`validation.csv` (`2,287` rows) after CV."
        ),
        "",
        "## 2. Quantitative Ablation Comparison",
        "",
        dataframe_to_markdown(
            results_df[
                [
                    "experiment_id",
                    "removed_group",
                    "removed_features",
                    "n_included_features",
                    "cv_mae_mean",
                    "cv_mae_std",
                    "val_mae",
                    "delta_val_mae_inr",
                    "delta_val_mae_pct",
                    "val_rmse",
                    "val_r2",
                    "val_mdape",
                ]
            ],
            floatfmt=".2f",
        ),
        "",
        "## 3. Exact Feature Membership Log",
        "",
    ]
    for row in results_df.itertuples(index=False):
        lines.append(
            f"- **`{row.experiment_id}`** (`n={row.n_included_features}`): "
            f"Removed=`{row.removed_features}` | Included=`{row.included_features}`."
        )

    lines.extend(
        [
            "",
            "## 4. Key Analytical Findings",
            (
                f"- **Full 11-Predictor Reference (`P08-ABL-ALL11`):** CV MAE = "
                f"`{ref['cv_mae_mean']:,.2f}` ± `{ref['cv_mae_std']:,.2f} INR`; "
                f"Validation MAE = `{ref['val_mae']:,.2f} INR`, RMSE = "
                f"`{ref['val_rmse']:,.2f} INR`, R² = `{ref['val_r2']:.4f}`, "
                f"MdAPE = `{ref['val_mdape']:.2f}%`."
            ),
            (
                f"- **Largest Validation Degradation:** Removing "
                f"**`{most_critical['removed_group']}`** (`{most_critical['removed_features']}`) "
                f"degrades validation MAE by **`{most_critical['delta_val_mae_inr']:+,.2f} INR` "
                f"(`{most_critical['delta_val_mae_pct']:+.2f}%`)**, confirming non-redundant "
                "predictive signal."
            ),
            (
                f"- **Smallest Validation Degradation:** Removing "
                f"**`{least_loss['removed_group']}`** (`{least_loss['removed_features']}`) "
                f"changes validation MAE by **`{least_loss['delta_val_mae_inr']:+,.2f} INR` "
                f"(`{least_loss['delta_val_mae_pct']:+.2f}%`)**."
            ),
            "",
            "## 5. Collinearity & Methodological Limitations",
            (
                "- **Cross-group redundancy:** `brand` and `model` correlate strongly with "
                "`engine`, `max_power`, and `seats` (a specific model name largely encodes its "
                "typical displacement, body class, and powertrain), so removing *only* "
                "`vehicle_identity` or *only* `mechanical_specs` understates the joint "
                "importance of vehicle tier because the remaining group acts as a proxy."
            ),
            (
                "- **Unequal group cardinality:** Groups contain either 2 features "
                "(`vehicle_identity`) or 3 features (`usage`, `mechanical_specs`, `transaction`), "
                "meaning error shifts reflect group-level removal rather than equal per-feature "
                "marginal effects."
            ),
            (
                "- **Fixed Phase 07 hyperparameters:** Hyperparameters tuned for all 11 predictors "
                "were held constant so differences reflect information loss cleanly without "
                "re-tuning noise."
            ),
            "",
            "## 6. Visualization",
            "- `reports/figures/feature_ablation_comparison.png`",
        ]
    )
    return "\n".join(lines) + "\n"
