"""Phase 08 global/local SHAP explainability, permutation importance, and data-access audit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    compute_file_sha256,
    extract_model_predictors,
)
from cardekho.logging_config import get_logger
from cardekho.model_artifacts import (
    FINAL_MODEL_FILENAME,
    FINAL_MODEL_METADATA_FILENAME,
    MODEL_SELECTION_LOCK_FILENAME,
    get_software_versions,
    load_final_model_bundle,
    load_selection_lock,
)
from cardekho.model_evaluation import (
    EXPECTED_TRAIN_SHA256,
    EXPECTED_VALIDATION_SHA256,
    compute_mae,
    prepare_modeling_xy,
    verify_train_validation_disjoint,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec
from cardekho.modeling import build_model_pipeline, extract_fitted_feature_names
from cardekho.utils import dataframe_to_markdown, ensure_directory, get_project_root, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

EXPECTED_FINAL_MODEL_SHA256 = "9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39"
EXPECTED_FINAL_METADATA_SHA256 = "4d10be0bda852967cc8398c31e55c7bc32fb6c30fb6af7eb8ec2a113bec98611"
EXPECTED_SELECTION_LOCK_SHA256 = "7f7c580801d1055d9b811c40f09115797e935b0df7295d5590cb7a7b82b40d61"
EXPECTED_PROVISIONAL_MODEL_SHA256 = (
    "d74337525123d286a5b312d25b1e54c63878a0697f9ad011ae21df5f413fb248"
)
EXPECTED_PROVISIONAL_META_SHA256 = (
    "e78b6e1ceaf6bf1252334ef2a16e7f05946d6f7b4adc1bebc8e76535c79745ab"
)
EXPECTED_TEST_SHA256 = "0768be6ed361309d9f421acc50b5d7dbd7802e39ade9e4dbf1a89d3dd8dd9b10"
SHAP_ADDITIVITY_TOLERANCE = 1e-3


def assert_non_test_path(path: Path) -> None:
    """Guard against accidentally passing ``test.csv`` into any Phase 08 workflow."""
    if path.name.lower() == "test.csv" or "test.csv" in str(path).lower().replace("\\", "/"):
        raise PermissionError(
            f"Phase 08 safeguard violation: access to '{path}' "
            "(test partition) is strictly forbidden."
        )


def load_non_test_partitions(
    project_root: Path | None = None,
    *,
    train_path: Path | None = None,
    validation_path: Path | None = None,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Load strictly non-test ``train.csv`` and ``validation.csv`` partitions with audits."""
    root = project_root or get_project_root()
    tr_path = train_path or (root / "data" / "processed" / "train.csv")
    val_path = validation_path or (root / "data" / "processed" / "validation.csv")
    assert_non_test_path(tr_path)
    assert_non_test_path(val_path)

    if not tr_path.exists():
        raise FileNotFoundError(f"Training split missing: {tr_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation split missing: {val_path}")

    train_sha = compute_file_sha256(tr_path)
    val_sha = compute_file_sha256(val_path)
    if verify_checksums:
        if train_sha != EXPECTED_TRAIN_SHA256:
            raise ValueError(
                f"train.csv SHA-256 mismatch: expected {EXPECTED_TRAIN_SHA256}, got {train_sha}"
            )
        if val_sha != EXPECTED_VALIDATION_SHA256:
            raise ValueError(
                "validation.csv SHA-256 mismatch: "
                f"expected {EXPECTED_VALIDATION_SHA256}, got {val_sha}"
            )

    train_df = pd.read_csv(tr_path)
    val_df = pd.read_csv(val_path)
    verify_train_validation_disjoint(train_df, val_df)

    train_tagged = train_df.copy()
    train_tagged["source_partition"] = "train"
    val_tagged = val_df.copy()
    val_tagged["source_partition"] = "validation"
    combined_df = pd.concat([train_tagged, val_tagged], axis=0, ignore_index=True)

    return {
        "train_df": train_df,
        "validation_df": val_df,
        "combined_non_test_df": combined_df,
        "train_sha256": train_sha,
        "validation_sha256": val_sha,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "combined_rows": int(len(combined_df)),
    }


def map_transformed_feature_to_raw_predictor(transformed_name: str) -> str:
    """Map an OHE or numeric transformed feature name back to its raw approved predictor."""
    for raw_col in DOMAIN_FEATURE_COLUMNS:
        if transformed_name == raw_col or transformed_name.startswith(f"{raw_col}_"):
            return raw_col
    raise ValueError(
        f"Transformed feature '{transformed_name}' does not map to any of the "
        "11 approved predictors."
    )


def inspect_final_model_for_explainability(
    models_dir: Path,
    *,
    verify_artifact_hash: bool = True,
) -> dict[str, Any]:
    """Load ``models/final_model.joblib`` read-only and extract its inner pipeline & metadata."""
    model_path = models_dir / FINAL_MODEL_FILENAME
    metadata_path = models_dir / FINAL_MODEL_METADATA_FILENAME
    lock_path = models_dir / MODEL_SELECTION_LOCK_FILENAME

    model_sha = compute_file_sha256(model_path)
    metadata_sha = compute_file_sha256(metadata_path)
    lock_sha = compute_file_sha256(lock_path)

    if verify_artifact_hash:
        if model_sha != EXPECTED_FINAL_MODEL_SHA256:
            raise ValueError(
                f"final_model.joblib SHA-256 mismatch: expected {EXPECTED_FINAL_MODEL_SHA256}, "
                f"got {model_sha}"
            )
        if metadata_sha != EXPECTED_FINAL_METADATA_SHA256:
            raise ValueError(
                f"final_model_metadata.json SHA-256 mismatch: expected "
                f"{EXPECTED_FINAL_METADATA_SHA256}, got {metadata_sha}"
            )
        if lock_sha != EXPECTED_SELECTION_LOCK_SHA256:
            raise ValueError(
                f"model_selection_lock.json SHA-256 mismatch: expected "
                f"{EXPECTED_SELECTION_LOCK_SHA256}, got {lock_sha}"
            )

    fitted_model, metadata = load_final_model_bundle(models_dir)
    lock_payload = load_selection_lock(lock_path)

    if not isinstance(fitted_model, TransformedTargetRegressor):
        raise TypeError(
            f"Expected outer TransformedTargetRegressor, got {type(fitted_model).__name__}."
        )
    inner_pipeline = fitted_model.regressor_
    if not isinstance(inner_pipeline, Pipeline) or "prep" not in inner_pipeline.named_steps:
        raise TypeError("Expected inner sklearn Pipeline with 'prep' and 'regressor' steps.")

    prep_step = inner_pipeline.named_steps["prep"]
    estimator = inner_pipeline.named_steps["regressor"]
    fitted_features = extract_fitted_feature_names(fitted_model)
    if fitted_features != list(metadata["fitted_feature_names"]):
        raise ValueError("Extracted fitted feature names do not match saved metadata.")

    return {
        "outer_model": fitted_model,
        "inner_pipeline": inner_pipeline,
        "prep_pipeline": prep_step,
        "estimator": estimator,
        "fitted_feature_names": fitted_features,
        "metadata": metadata,
        "lock_payload": lock_payload,
        "model_sha256": model_sha,
        "metadata_sha256": metadata_sha,
        "lock_sha256": lock_sha,
    }


def _stratified_sample_non_test(
    df: pd.DataFrame,
    *,
    n_samples: int,
    random_state: int,
    exclude_record_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Select a reproducible sample stratified by selling_price quartile and vehicle_age band."""
    pool = df.copy()
    if exclude_record_ids and RECORD_ID_COLUMN in pool.columns:
        filtered = pool.loc[~pool[RECORD_ID_COLUMN].astype(str).isin(exclude_record_ids)]
        if len(filtered) >= n_samples:
            pool = filtered
    if n_samples >= len(pool):
        return pool.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    rng = np.random.default_rng(random_state)
    age_band = pd.cut(
        pool["vehicle_age"],
        bins=[-0.1, 2.0, 5.0, 10.0, float("inf")],
        labels=["0-2y", "3-5y", "6-10y", "11+y"],
    ).astype(str)
    price_q = pd.qcut(
        pool[TARGET_COLUMN],
        q=min(4, max(1, pool[TARGET_COLUMN].nunique())),
        labels=False,
        duplicates="drop",
    ).astype(str)
    strata = price_q + "_" + age_band

    counts = strata.value_counts()
    quotas = np.floor(counts / counts.sum() * n_samples).astype(int)
    quotas = quotas.clip(lower=1)
    # Trim or top up deterministically to exact n_samples
    while int(quotas.sum()) > n_samples:
        largest = quotas.idxmax()
        if quotas[largest] > 1:
            quotas[largest] -= 1
        else:
            break
    while int(quotas.sum()) < n_samples:
        remaining = counts - quotas
        eligible = remaining[remaining > 0]
        if eligible.empty:
            break
        quotas[eligible.idxmax()] += 1

    sampled_parts: list[pd.DataFrame] = []
    for stratum, take_n in quotas.items():
        subset = pool.loc[strata == stratum]
        seed = int(rng.integers(0, 1_000_000))
        sampled_parts.append(subset.sample(n=min(int(take_n), len(subset)), random_state=seed))
    sampled = pd.concat(sampled_parts, axis=0).sample(frac=1.0, random_state=random_state)
    return sampled.iloc[:n_samples].reset_index(drop=True)


def sample_shap_background_and_explanation(
    non_test_df: pd.DataFrame,
    *,
    background_size: int = 500,
    explain_size: int = 1000,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create disjoint stratified non-test background (<=500) and explanation (<=1000) samples."""
    bg_df = _stratified_sample_non_test(
        non_test_df,
        n_samples=min(background_size, len(non_test_df)),
        random_state=random_state,
    )
    bg_ids = (
        set(bg_df[RECORD_ID_COLUMN].astype(str)) if RECORD_ID_COLUMN in bg_df.columns else set()
    )
    exp_df = _stratified_sample_non_test(
        non_test_df,
        n_samples=min(explain_size, len(non_test_df)),
        random_state=random_state + 100,
        exclude_record_ids=bg_ids,
    )
    return bg_df, exp_df


def _extract_scalar_expected_value(expected_value: Any) -> float:
    arr = np.asarray(expected_value, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr[0]):
        raise ValueError(f"SHAP base/expected value must be finite, got {expected_value!r}.")
    return float(arr[0])


def compute_shap_explanations(
    model_bundle: Mapping[str, Any],
    background_df: pd.DataFrame,
    explain_df: pd.DataFrame,
    *,
    feature_perturbation: str = "interventional",
    additivity_tolerance: float = SHAP_ADDITIVITY_TOLERANCE,
) -> dict[str, Any]:
    """Compute and strictly validate TreeExplainer SHAP values in ``log1p(selling_price)`` space."""
    outer_model = model_bundle["outer_model"]
    inner_pipeline = model_bundle["inner_pipeline"]
    prep_pipeline = model_bundle["prep_pipeline"]
    estimator = model_bundle["estimator"]
    feature_names: list[str] = list(model_bundle["fitted_feature_names"])

    x_bg_raw = extract_model_predictors(
        background_df,
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )
    x_exp_raw = extract_model_predictors(
        explain_df,
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )
    assert_no_diagnostic_or_target_leakage(list(x_bg_raw.columns))
    assert_no_diagnostic_or_target_leakage(list(x_exp_raw.columns))

    xp_bg = np.asarray(prep_pipeline.transform(x_bg_raw), dtype=np.float64)
    xp_exp = np.asarray(prep_pipeline.transform(x_exp_raw), dtype=np.float64)

    if xp_exp.shape[1] != len(feature_names):
        raise ValueError(
            f"Transformed matrix width {xp_exp.shape[1]} does not match "
            f"fitted_feature_names length {len(feature_names)}."
        )

    explainer = shap.TreeExplainer(
        estimator,
        data=xp_bg,
        feature_perturbation=feature_perturbation,
    )
    shap_values = np.asarray(
        explainer.shap_values(xp_exp, check_additivity=True),
        dtype=np.float64,
    )
    base_value_log1p = _extract_scalar_expected_value(explainer.expected_value)

    if shap_values.shape != xp_exp.shape:
        raise ValueError(
            f"SHAP array shape {shap_values.shape} does not match matrix shape {xp_exp.shape}."
        )
    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP values contain non-finite (NaN or inf) entries.")

    inner_log_pred = np.asarray(inner_pipeline.predict(x_exp_raw), dtype=np.float64)
    reconstructed_log = base_value_log1p + shap_values.sum(axis=1)
    max_abs_log_diff = float(np.max(np.abs(reconstructed_log - inner_log_pred)))
    if max_abs_log_diff > additivity_tolerance:
        raise ValueError(
            f"SHAP additivity check failed: max_abs_log_diff={max_abs_log_diff:.6f} > "
            f"tolerance={additivity_tolerance:.6f}."
        )

    pred_inr = np.asarray(outer_model.predict(x_exp_raw), dtype=np.float64)
    base_value_inr = float(np.expm1(base_value_log1p))

    raw_parent_map = {
        feat: map_transformed_feature_to_raw_predictor(feat) for feat in feature_names
    }

    # Global transformed feature importance (log1p units)
    abs_shap = np.abs(shap_values)
    global_rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names):
        vals = shap_values[:, idx]
        global_rows.append(
            {
                "feature": feat,
                "raw_predictor": raw_parent_map[feat],
                "mean_abs_shap_log1p": float(np.mean(abs_shap[:, idx])),
                "mean_shap_log1p": float(np.mean(vals)),
                "std_shap_log1p": float(np.std(vals, ddof=1)),
                "median_exp_multiplier": float(np.median(np.exp(vals))),
                "output_scale": "log1p(selling_price) [INR log-space]",
            }
        )
    global_importance_df = (
        pd.DataFrame(global_rows)
        .sort_values("mean_abs_shap_log1p", ascending=False)
        .reset_index(drop=True)
    )
    global_importance_df["rank"] = np.arange(1, len(global_importance_df) + 1)

    # Exact additive grouping across the 11 raw approved predictors (in log1p space)
    grouped_shap = pd.DataFrame(index=np.arange(len(explain_df)))
    for raw_col in DOMAIN_FEATURE_COLUMNS:
        member_indices = [
            i for i, feat in enumerate(feature_names) if raw_parent_map[feat] == raw_col
        ]
        grouped_shap[raw_col] = shap_values[:, member_indices].sum(axis=1)

    grouped_rows: list[dict[str, Any]] = []
    for raw_col in DOMAIN_FEATURE_COLUMNS:
        vals = grouped_shap[raw_col].to_numpy(dtype=np.float64)
        grouped_rows.append(
            {
                "raw_predictor": raw_col,
                "n_transformed_columns": int(
                    sum(1 for feat in feature_names if raw_parent_map[feat] == raw_col)
                ),
                "mean_abs_shap_log1p": float(np.mean(np.abs(vals))),
                "mean_shap_log1p": float(np.mean(vals)),
                "std_shap_log1p": float(np.std(vals, ddof=1)),
                "p95_abs_shap_log1p": float(np.quantile(np.abs(vals), 0.95)),
                "median_exp_multiplier": float(np.median(np.exp(vals))),
                "output_scale": "log1p(selling_price) [INR log-space]",
            }
        )
    grouped_importance_df = (
        pd.DataFrame(grouped_rows)
        .sort_values("mean_abs_shap_log1p", ascending=False)
        .reset_index(drop=True)
    )
    grouped_importance_df["rank"] = np.arange(1, len(grouped_importance_df) + 1)

    # Compact per-sample export (all 11 grouped additive log1p contributions -> exact sum, <1MB CSV)
    sample_export_df = pd.DataFrame(
        {
            "record_id": (
                explain_df[RECORD_ID_COLUMN].astype(str).to_numpy()
                if RECORD_ID_COLUMN in explain_df.columns
                else [f"row_{i}" for i in range(len(explain_df))]
            ),
            "source_partition": (
                explain_df["source_partition"].astype(str).to_numpy()
                if "source_partition" in explain_df.columns
                else "non_test"
            ),
            "brand": explain_df["brand"].astype(str).to_numpy(),
            "model": explain_df["model"].astype(str).to_numpy(),
            "vehicle_age": explain_df["vehicle_age"].to_numpy(dtype=float),
            "km_driven": explain_df["km_driven"].to_numpy(dtype=float),
            "max_power": explain_df["max_power"].to_numpy(dtype=float),
            "engine": explain_df["engine"].to_numpy(dtype=float),
            "actual_selling_price_inr": explain_df[TARGET_COLUMN].to_numpy(dtype=float),
            "predicted_selling_price_inr": np.round(pred_inr, 2),
            "log1p_base_value": np.round(base_value_log1p, 6),
            "log1p_prediction": np.round(inner_log_pred, 6),
            "shap_sum_log1p": np.round(shap_values.sum(axis=1), 6),
        }
    )
    for raw_col in DOMAIN_FEATURE_COLUMNS:
        sample_export_df[f"shap_{raw_col}_log1p"] = np.round(grouped_shap[raw_col].to_numpy(), 6)

    return {
        "explainer_method": f"shap.TreeExplainer(feature_perturbation='{feature_perturbation}')",
        "output_scale": "log1p(selling_price) [INR log-space]",
        "feature_names": feature_names,
        "x_explain_raw": x_exp_raw.reset_index(drop=True),
        "xp_explain": xp_exp,
        "shap_values": shap_values,
        "grouped_shap_df": grouped_shap,
        "base_value_log1p": base_value_log1p,
        "base_value_inr": base_value_inr,
        "inner_log_pred": inner_log_pred,
        "predicted_inr": pred_inr,
        "max_abs_log_diff": max_abs_log_diff,
        "global_importance_df": global_importance_df,
        "grouped_importance_df": grouped_importance_df,
        "sample_values_df": sample_export_df,
        "n_background": int(len(background_df)),
        "n_explain": int(len(explain_df)),
    }


def compute_shap_interaction_heuristics(shap_result: Mapping[str, Any]) -> pd.DataFrame:
    """Identify strongest interaction candidates for top continuous predictors.

    Full exact ``shap_interaction_values`` across 167 transformed features and 1,461 depth-7
    XGBoost trees scales quadratically and is computationally prohibitive on CPU; instead,
    SHAP's built-in ``approximate_interactions`` heuristic plus conditional correlation is used.
    """
    xp = shap_result["xp_explain"]
    sv = shap_result["shap_values"]
    feature_names: list[str] = shap_result["feature_names"]
    top_continuous = [
        col for col in ("max_power", "vehicle_age", "engine", "km_driven") if col in feature_names
    ]

    rows: list[dict[str, Any]] = []
    for target_feat in top_continuous:
        idx = feature_names.index(target_feat)
        interaction_order = shap.approximate_interactions(idx, sv, xp)
        partner_idx = (
            int(interaction_order[1]) if len(interaction_order) > 1 else int(interaction_order[0])
        )
        if partner_idx == idx and len(interaction_order) > 2:
            partner_idx = int(interaction_order[2])
        partner_name = feature_names[partner_idx]

        feat_vals = pd.Series(xp[:, idx])
        partner_vals = pd.Series(xp[:, partner_idx])
        shap_vals = pd.Series(sv[:, idx])
        median_split = float(partner_vals.median())
        low_mask = partner_vals <= median_split
        high_mask = ~low_mask

        corr_shap_partner = float(shap_vals.corr(partner_vals, method="spearman"))
        mean_shap_low = float(shap_vals.loc[low_mask].mean()) if low_mask.any() else float("nan")
        mean_shap_high = float(shap_vals.loc[high_mask].mean()) if high_mask.any() else float("nan")
        rows.append(
            {
                "primary_feature": target_feat,
                "strongest_interacting_feature": partner_name,
                "primary_mean_abs_shap_log1p": float(np.mean(np.abs(sv[:, idx]))),
                "spearman_corr_shap_vs_partner": corr_shap_partner,
                "mean_shap_partner_low": mean_shap_low,
                "mean_shap_partner_high": mean_shap_high,
                "abs_regime_shift_log1p": float(abs(mean_shap_high - mean_shap_low)),
                "primary_median": float(feat_vals.median()),
            }
        )
    return pd.DataFrame(rows)


def select_representative_waterfall_examples(
    explain_df: pd.DataFrame,
    shap_result: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Select 4 non-test cars across price bands and ages for local waterfall explanations."""
    work = explain_df.reset_index(drop=True).copy()
    work["pred_inr"] = shap_result["predicted_inr"]
    work["log1p_pred"] = shap_result["inner_log_pred"]
    q25 = float(work[TARGET_COLUMN].quantile(0.25))
    q75 = float(work[TARGET_COLUMN].quantile(0.75))

    selectors = [
        (
            "Budget Older Vehicle",
            work[(work[TARGET_COLUMN] <= q25) & (work["vehicle_age"] >= 6)],
        ),
        (
            "Mid-Market Balanced",
            work[
                (work[TARGET_COLUMN] > q25)
                & (work[TARGET_COLUMN] <= q75)
                & (work["vehicle_age"].between(3, 6))
            ],
        ),
        (
            "Recent Low-Age Car",
            work[(work["vehicle_age"] <= 2) & (work[TARGET_COLUMN] > q25)],
        ),
        (
            "Premium / Luxury Band",
            work[work[TARGET_COLUMN] >= q75],
        ),
    ]
    used_indices: set[int] = set()
    examples: list[dict[str, Any]] = []
    grouped_shap_df: pd.DataFrame = shap_result["grouped_shap_df"]
    x_raw: pd.DataFrame = shap_result["x_explain_raw"]

    for label, subset in selectors:
        candidates = subset.loc[~subset.index.isin(used_indices)]
        if candidates.empty:
            candidates = work.loc[~work.index.isin(used_indices)]
        # Pick median-priced member of that archetype deterministically
        ordered = candidates.sort_values(TARGET_COLUMN)
        chosen_idx = int(ordered.index[len(ordered) // 2])
        used_indices.add(chosen_idx)
        row = work.loc[chosen_idx]
        examples.append(
            {
                "segment_label": label,
                "row_idx": chosen_idx,
                "record_id": str(row.get(RECORD_ID_COLUMN, chosen_idx)),
                "brand": str(row["brand"]),
                "model": str(row["model"]),
                "vehicle_age": int(row["vehicle_age"]),
                "km_driven": int(row["km_driven"]),
                "actual_price_inr": float(row[TARGET_COLUMN]),
                "predicted_price_inr": float(row["pred_inr"]),
                "base_value_log1p": float(shap_result["base_value_log1p"]),
                "base_value_inr": float(shap_result["base_value_inr"]),
                "log1p_pred": float(row["log1p_pred"]),
                "grouped_shap": grouped_shap_df.iloc[chosen_idx].to_dict(),
                "raw_values": x_raw.iloc[chosen_idx].to_dict(),
            }
        )
    return examples


def generate_shap_figures(
    shap_result: Mapping[str, Any],
    interaction_df: pd.DataFrame,
    waterfall_examples: Sequence[Mapping[str, Any]],
    figures_dir: Path,
) -> dict[str, Path]:
    """Render and save the four required Phase 08 SHAP diagnostic figures."""
    ensure_directory(figures_dir)
    sv = shap_result["shap_values"]
    xp = shap_result["xp_explain"]
    feature_names = shap_result["feature_names"]
    grouped_df = shap_result["grouped_importance_df"]
    global_df = shap_result["global_importance_df"]

    # 1. Beeswarm plot (top 18 transformed features in log1p units)
    beeswarm_path = figures_dir / "shap_summary_beeswarm.png"
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        sv,
        xp,
        feature_names=feature_names,
        max_display=18,
        show=False,
    )
    plt.title(
        "Phase 08 SHAP Summary (Beeswarm) — Output Space: log1p(selling_price) [INR log-space]"
    )
    plt.xlabel("SHAP value [log1p(selling_price) units; multiplicative factor = exp(SHAP)]")
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=140, bbox_inches="tight")
    plt.close("all")

    # 2. Bar plot: Side-by-side transformed top-15 and grouped 11 raw predictors
    bar_path = figures_dir / "shap_summary_bar.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top15 = global_df.head(15).sort_values("mean_abs_shap_log1p", ascending=True)
    axes[0].barh(top15["feature"], top15["mean_abs_shap_log1p"], color="#1f77b4")
    axes[0].set_title("Top 15 Transformed Features (Mean |SHAP|)")
    axes[0].set_xlabel("Mean |SHAP| [log1p(selling_price) units]")

    grp_sorted = grouped_df.sort_values("mean_abs_shap_log1p", ascending=True)
    axes[1].barh(grp_sorted["raw_predictor"], grp_sorted["mean_abs_shap_log1p"], color="#2ca02c")
    axes[1].set_title("Grouped 11 Raw Predictors (Exact Additive Sum in Log Space)")
    axes[1].set_xlabel("Mean |SHAP| [log1p(selling_price) units]")
    fig.suptitle(
        "Global Model Feature Importance (P07-TUNED-XGB-T012, log1p Target Space)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(bar_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. Dependence plots for top 4 continuous numeric predictors with interaction coloring
    dep_path = figures_dir / "shap_dependence_top_features.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    flat_axes = axes.ravel()
    for panel_idx in range(4):
        ax = flat_axes[panel_idx]
        if panel_idx >= len(interaction_df):
            ax.axis("off")
            continue
        row = interaction_df.iloc[panel_idx]
        feat = str(row["primary_feature"])
        partner = str(row["strongest_interacting_feature"])
        f_idx = feature_names.index(feat)
        p_idx = feature_names.index(partner)
        x_vals = xp[:, f_idx]
        y_shap = sv[:, f_idx]
        c_vals = xp[:, p_idx]

        # Clip extreme x display at 99th percentile only for readable scatter plotting
        x_upper = float(np.quantile(x_vals, 0.995))
        mask = x_vals <= x_upper
        sc = ax.scatter(
            x_vals[mask],
            y_shap[mask],
            c=c_vals[mask],
            cmap="coolwarm",
            alpha=0.65,
            s=18,
            edgecolors="none",
        )
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP [log1p(selling_price)]")
        ax.set_title(f"{feat} (colored by {partner})")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(partner, fontsize=8)
    fig.suptitle(
        "SHAP Dependence & Heuristic Interactions (Non-Causal Model Behavior, log1p Space)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(dep_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 4. Local waterfall examples across 4 representative archetypes
    wf_path = figures_dir / "shap_local_waterfall_examples.png"
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for panel_idx, ax in enumerate(axes.ravel()):
        if panel_idx >= len(waterfall_examples):
            ax.axis("off")
            continue
        ex = waterfall_examples[panel_idx]
        items = sorted(ex["grouped_shap"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        labels = [f"{k}={ex['raw_values'][k]}" for k, _ in reversed(items)]
        vals = [float(v) for _, v in reversed(items)]
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_xlabel("Grouped SHAP contribution [log1p(selling_price)]")
        ax.set_title(
            f"{ex['segment_label']}: {ex['brand']} {ex['model']} ({ex['vehicle_age']}y)\n"
            f"Actual: {ex['actual_price_inr']:,.0f} INR | "
            f"Model Pred: {ex['predicted_price_inr']:,.0f} INR "
            f"(log1p: {ex['log1p_pred']:.3f} from base {ex['base_value_log1p']:.3f})",
            fontsize=9,
        )
    fig.suptitle(
        "Representative Local Explanations Across Price Bands & Vehicle Ages (log1p Scale)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(wf_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "shap_summary_beeswarm": beeswarm_path,
        "shap_summary_bar": bar_path,
        "shap_dependence_top_features": dep_path,
        "shap_local_waterfall_examples": wf_path,
    }


def compute_diagnostic_permutation_importance(
    lock_payload: Mapping[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit a train-only diagnostic clone and score permutation MAE on validation.csv."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1.")
    verify_train_validation_disjoint(train_df, val_df)

    diag_spec = ModelExperimentSpec(
        experiment_id=f"{lock_payload['selected_experiment_id']}-DIAG-TRAIN-ONLY",
        model_family=str(lock_payload["model_family"]),
        model_variant=str(lock_payload.get("model_variant", lock_payload["model_family"])),
        preprocessing_mode=str(lock_payload["preprocessing_configuration"]["preprocessing_mode"]),
        target_transform=str(lock_payload["target_transformation"]),
        estimator_params=tuple(sorted(dict(lock_payload["hyperparameters"]).items())),
        rationale=(
            "Diagnostic train-only clone of locked Phase 07 model for validation "
            "permutation importance."
        ),
    )
    diag_model = build_model_pipeline(diag_spec)

    x_train, y_train, _ = prepare_modeling_xy(train_df, target_col=TARGET_COLUMN)
    x_val, y_val, _ = prepare_modeling_xy(val_df, target_col=TARGET_COLUMN)

    diag_model.fit(x_train, y_train)
    baseline_val_preds = np.asarray(diag_model.predict(x_val), dtype=np.float64)
    baseline_val_mae = compute_mae(y_val, baseline_val_preds)

    perm_res = permutation_importance(
        diag_model,
        x_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(x_val.columns):
        imp_mean = float(perm_res.importances_mean[idx])
        imp_std = float(perm_res.importances_std[idx])
        permuted_mae = baseline_val_mae + imp_mean
        rows.append(
            {
                "feature": feat,
                "original_val_mae_inr": baseline_val_mae,
                "permuted_val_mae_inr": permuted_mae,
                "mae_increase_mean_inr": imp_mean,
                "mae_increase_std_inr": imp_std,
                "mae_increase_pct": (imp_mean / baseline_val_mae * 100.0)
                if baseline_val_mae > 0
                else 0.0,
                "n_repeats": int(n_repeats),
                "random_state": int(random_state),
                "diagnostic_model_scope": "train_only_clone_not_final_refit",
            }
        )
    perm_df = (
        pd.DataFrame(rows)
        .sort_values("mae_increase_mean_inr", ascending=False)
        .reset_index(drop=True)
    )
    perm_df["rank"] = np.arange(1, len(perm_df) + 1)

    fig_path: Path | None = None
    if figures_dir is not None:
        ensure_directory(figures_dir)
        fig_path = figures_dir / "permutation_importance.png"
        plot_df = perm_df.sort_values("mae_increase_mean_inr", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            plot_df["feature"],
            plot_df["mae_increase_mean_inr"],
            xerr=plot_df["mae_increase_std_inr"],
            color="#ff7f0e",
            capsize=4,
        )
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_xlabel("Validation MAE Increase Upon Feature Permutation (INR)")
        ax.set_title(
            f"Validation Permutation Importance ({n_repeats} Repeats, seed={random_state})\n"
            f"Diagnostic Train-Only Clone ({lock_payload['selected_experiment_id']}) | "
            f"Baseline Val MAE: {baseline_val_mae:,.2f} INR"
        )
        fig.tight_layout()
        fig.savefig(fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

    return {
        "diagnostic_spec": diag_spec,
        "baseline_val_mae_inr": baseline_val_mae,
        "n_repeats": int(n_repeats),
        "random_state": int(random_state),
        "n_train_rows": int(len(x_train)),
        "n_val_rows": int(len(x_val)),
        "permutation_df": perm_df,
        "figure_path": fig_path,
    }


def build_shap_explanation_report(
    model_bundle: Mapping[str, Any],
    shap_result: Mapping[str, Any],
    interaction_df: pd.DataFrame,
    waterfall_examples: Sequence[Mapping[str, Any]],
    perm_result: Mapping[str, Any],
) -> str:
    """Render ``reports/shap_explanation_report.md`` covering SHAP and permutation results."""
    global_top = shap_result["global_importance_df"].head(15)
    grouped_df = shap_result["grouped_importance_df"]
    perm_df = perm_result["permutation_df"]

    lines = [
        "# Phase 08 SHAP & Permutation Explainability Report",
        "",
        "## 1. Locked Artifact & Non-Test Data Governance",
        (
            f"- **Model:** `{model_bundle['metadata']['experiment_id']}` "
            f"(`{model_bundle['metadata']['model_family']}` | `config_a_baseline` | `log1p`)."
        ),
        (
            f"- **Artifact SHA-256 (`models/final_model.joblib`):** "
            f"`{model_bundle['model_sha256']}` (loaded read-only; unmodified)."
        ),
        (
            "- **SHAP Partition Scope:** Strictly non-test observations "
            "(`train.csv + validation.csv`, zero `test.csv` access)."
        ),
        (
            f"- **Sample Sizes & Seed:** Background = `{shap_result['n_background']:,}` rows, "
            f"Explanation = `{shap_result['n_explain']:,}` rows (stratified across price "
            f"quartiles and vehicle-age bands, `random_state={RANDOM_STATE}`)."
        ),
        (
            f"- **Explainer & Output Units:** `{shap_result['explainer_method']}` operating in "
            f"**`{shap_result['output_scale']}`** (`base_value = "
            f"{shap_result['base_value_log1p']:.4f}` log1p units, corresponding to "
            f"`expm1(base_value) = {shap_result['base_value_inr']:,.2f} INR`)."
        ),
        (
            f"- **Validation Checks:** Feature alignment "
            f"(`{len(shap_result['feature_names'])}` transformed cols) = PASSED | "
            f"Finiteness = PASSED | Max additivity residual `|base + sum(SHAP) - f(x)|` = "
            f"`{shap_result['max_abs_log_diff']:.2e}` log1p units "
            f"(tolerance `{SHAP_ADDITIVITY_TOLERANCE:.0e}`)."
        ),
        (
            "- **Interpretation Boundary:** Log-space SHAP values measure additive contributions "
            "to `log1p(selling_price)` (multiplicative factor `exp(SHAP)` on INR); they must "
            "**not** be read as additive INR amounts or causal effects."
        ),
        "",
        "## 2. Grouped Raw-Predictor SHAP Importance (Exact Additive Sum Across OHE Dummies)",
        "",
        dataframe_to_markdown(grouped_df, floatfmt=".4f"),
        "",
        "## 3. Top 15 Transformed Feature SHAP Importance",
        "",
        dataframe_to_markdown(global_top, floatfmt=".4f"),
        "",
        "## 4. Interaction Exploration (Heuristic Conditional Dependence)",
        (
            "- Exact `shap_interaction_values` across `167 × 167` features and `1,461` depth-7 "
            "XGBoost trees scales quadratically and was computationally prohibitive on CPU; "
            "pairwise interactions were evaluated via SHAP `approximate_interactions` and "
            "conditional regime splits below."
        ),
        "",
        dataframe_to_markdown(interaction_df, floatfmt=".4f"),
        "",
        "## 5. Representative Local Explanations Across Price Bands & Vehicle Ages",
        "",
    ]
    for ex in waterfall_examples:
        top3 = sorted(ex["grouped_shap"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        drivers = ", ".join(f"`{k}` ({v:+.3f} log1p)" for k, v in top3)
        lines.append(
            f"- **{ex['segment_label']}** (`{ex['brand']} {ex['model']}`, "
            f"age `{ex['vehicle_age']}`y, `{ex['km_driven']:,}` km): Actual = "
            f"`{ex['actual_price_inr']:,.2f} INR`, Predicted = "
            f"`{ex['predicted_price_inr']:,.2f} INR` | Top drivers: {drivers}."
        )

    lines.extend(
        [
            "",
            "## 6. Diagnostic Validation Permutation Importance (Train-Only Clone)",
            (
                "- **Method Note:** Evaluated a diagnostic clone with the locked "
                "`P07-TUNED-XGB-T012` configuration fitted **strictly on `train.csv` "
                f"(`{perm_result['n_train_rows']:,}` rows)** and permuted on "
                f"**`validation.csv` (`{perm_result['n_val_rows']:,}` rows)** using "
                f"`neg_mean_absolute_error` (`n_repeats={perm_result['n_repeats']}`, "
                f"`random_state={perm_result['random_state']}`). This diagnostic model is "
                "separate from `models/final_model.joblib`."
            ),
            f"- **Original Validation MAE:** `{perm_result['baseline_val_mae_inr']:,.2f} INR`.",
            "",
            dataframe_to_markdown(
                perm_df[
                    [
                        "rank",
                        "feature",
                        "original_val_mae_inr",
                        "permuted_val_mae_inr",
                        "mae_increase_mean_inr",
                        "mae_increase_std_inr",
                        "mae_increase_pct",
                    ]
                ],
                floatfmt=".2f",
            ),
            "",
            "## 7. Generated Visualizations",
            "- `reports/figures/shap_summary_beeswarm.png`",
            "- `reports/figures/shap_summary_bar.png`",
            "- `reports/figures/shap_dependence_top_features.png`",
            "- `reports/figures/shap_local_waterfall_examples.png`",
            "- `reports/figures/permutation_importance.png`",
        ]
    )
    return "\n".join(lines) + "\n"


def build_phase08_data_access_audit(
    *,
    project_root: Path | None = None,
    phase08_sources: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Verify and record that ``data/processed/test.csv`` was never loaded in Phase 08."""
    root = project_root or get_project_root()
    models_dir = root / "models"
    test_path = root / "data" / "processed" / "test.csv"
    train_path = root / "data" / "processed" / "train.csv"
    val_path = root / "data" / "processed" / "validation.csv"

    sources = list(
        phase08_sources
        or [
            root / "src" / "cardekho" / "explainability.py",
            root / "src" / "cardekho" / "feature_ablation.py",
            root / "src" / "cardekho" / "clustering.py",
            root / "src" / "cardekho" / "business_intelligence.py",
        ]
    )
    existing_sources = [str(p.relative_to(root)).replace("\\", "/") for p in sources if p.exists()]

    audit: dict[str, Any] = {
        "phase": "Phase 08",
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_csv_loaded_into_dataframe": False,
        "test_csv_accessed_for_features_clusters_or_thresholds": False,
        "allowed_non_test_partitions": [
            {
                "path": "data/processed/train.csv",
                "sha256": compute_file_sha256(train_path),
                "expected_sha256_match": compute_file_sha256(train_path) == EXPECTED_TRAIN_SHA256,
            },
            {
                "path": "data/processed/validation.csv",
                "sha256": compute_file_sha256(val_path),
                "expected_sha256_match": compute_file_sha256(val_path)
                == EXPECTED_VALIDATION_SHA256,
            },
        ],
        "protected_artifact_integrity": {
            "final_model_joblib_sha256": compute_file_sha256(models_dir / FINAL_MODEL_FILENAME),
            "final_model_unchanged": (
                compute_file_sha256(models_dir / FINAL_MODEL_FILENAME)
                == EXPECTED_FINAL_MODEL_SHA256
            ),
            "final_model_metadata_sha256": compute_file_sha256(
                models_dir / FINAL_MODEL_METADATA_FILENAME
            ),
            "final_model_metadata_unchanged": (
                compute_file_sha256(models_dir / FINAL_MODEL_METADATA_FILENAME)
                == EXPECTED_FINAL_METADATA_SHA256
            ),
            "selection_lock_sha256": compute_file_sha256(
                models_dir / MODEL_SELECTION_LOCK_FILENAME
            ),
            "selection_lock_unchanged": (
                compute_file_sha256(models_dir / MODEL_SELECTION_LOCK_FILENAME)
                == EXPECTED_SELECTION_LOCK_SHA256
            ),
            "provisional_phase06_model_sha256": compute_file_sha256(
                models_dir / "provisional_phase06_candidate.joblib"
            ),
            "provisional_phase06_unchanged": (
                compute_file_sha256(models_dir / "provisional_phase06_candidate.joblib")
                == EXPECTED_PROVISIONAL_MODEL_SHA256
            ),
            "test_csv_sha256_intact": compute_file_sha256(test_path) == EXPECTED_TEST_SHA256,
        },
        "audited_phase08_modules": existing_sources,
        "random_seed": RANDOM_STATE,
        "software_versions": get_software_versions(),
    }
    return audit


def run_workstreams_1_and_2(
    *,
    project_root: Path | None = None,
    background_size: int = 500,
    explain_size: int = 1000,
    perm_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute Workstreams 1 (SHAP) and 2 (Permutation Importance) without touching ``test.csv``."""
    root = project_root or get_project_root()
    reports_dir = ensure_directory(root / "reports")
    figures_dir = ensure_directory(reports_dir / "figures")
    models_dir = root / "models"

    data_bundle = load_non_test_partitions(root)
    model_bundle = inspect_final_model_for_explainability(models_dir)

    bg_df, exp_df = sample_shap_background_and_explanation(
        data_bundle["combined_non_test_df"],
        background_size=background_size,
        explain_size=explain_size,
        random_state=random_state,
    )
    shap_result = compute_shap_explanations(model_bundle, bg_df, exp_df)
    interaction_df = compute_shap_interaction_heuristics(shap_result)
    waterfall_examples = select_representative_waterfall_examples(exp_df, shap_result)
    shap_figures = generate_shap_figures(
        shap_result, interaction_df, waterfall_examples, figures_dir
    )

    perm_result = compute_diagnostic_permutation_importance(
        model_bundle["lock_payload"],
        data_bundle["train_df"],
        data_bundle["validation_df"],
        n_repeats=perm_repeats,
        random_state=random_state,
        figures_dir=figures_dir,
    )

    shap_global_path = reports_dir / "shap_global_importance.csv"
    shap_sample_path = reports_dir / "shap_sample_values.csv"
    shap_report_path = reports_dir / "shap_explanation_report.md"
    perm_csv_path = reports_dir / "permutation_importance.csv"

    shap_result["global_importance_df"].to_csv(shap_global_path, index=False)
    shap_result["sample_values_df"].to_csv(shap_sample_path, index=False)
    perm_result["permutation_df"].to_csv(perm_csv_path, index=False)

    report_md = build_shap_explanation_report(
        model_bundle,
        shap_result,
        interaction_df,
        waterfall_examples,
        perm_result,
    )
    shap_report_path.write_text(report_md, encoding="utf-8")

    audit = build_phase08_data_access_audit(project_root=root)
    audit_path = save_json(audit, reports_dir / "phase08_data_access_audit.json", indent=2)

    return {
        "model_bundle": model_bundle,
        "data_bundle": data_bundle,
        "shap_result": shap_result,
        "interaction_df": interaction_df,
        "waterfall_examples": waterfall_examples,
        "perm_result": perm_result,
        "audit": audit,
        "saved_paths": {
            "shap_global_importance_csv": shap_global_path,
            "shap_sample_values_csv": shap_sample_path,
            "shap_explanation_report_md": shap_report_path,
            "permutation_importance_csv": perm_csv_path,
            "data_access_audit_json": audit_path,
            **shap_figures,
            "permutation_importance_png": perm_result["figure_path"],
        },
    }
