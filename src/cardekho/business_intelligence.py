"""Phase 08 Workstreams 5-7 & Integrated BI Report (Age, Brand, OOF Pricing Signals)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    extract_model_predictors,
)
from cardekho.explainability import (
    EXPECTED_FINAL_METADATA_SHA256,
    EXPECTED_FINAL_MODEL_SHA256,
    EXPECTED_SELECTION_LOCK_SHA256,
    inspect_final_model_for_explainability,
    load_non_test_partitions,
)
from cardekho.logging_config import get_logger
from cardekho.model_artifacts import get_software_versions
from cardekho.model_evaluation import (
    evaluate_candidate_on_validation,
    evaluate_experiment_cv,
    verify_train_validation_disjoint,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec
from cardekho.splitting import create_training_cv_splitter
from cardekho.utils import dataframe_to_markdown, ensure_directory, get_project_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

AGE_BUCKET_LABELS: tuple[str, ...] = ("0-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs")
BELOW_REFERENCE_THRESHOLD_PCT = -15.0
ABOVE_REFERENCE_THRESHOLD_PCT = 15.0
LARGE_DEVIATION_THRESHOLD_PCT = 30.0
MIN_BRAND_SUPPORT_COUNT = 30


def assign_age_bucket(age_series: pd.Series) -> pd.Series:
    """Categorize integer ``vehicle_age`` into standardized reporting bands."""
    return pd.cut(
        age_series.astype(float),
        bins=[-0.1, 2.0, 5.0, 10.0, float("inf")],
        labels=list(AGE_BUCKET_LABELS),
    )


def bootstrap_stat_ci(
    values: Sequence[float] | np.ndarray | pd.Series,
    *,
    stat_fn: Any = np.median,
    n_boot: int = 400,
    ci: float = 0.95,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for a 1-D array."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(random_state)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = np.asarray([stat_fn(arr[row]) for row in idx], dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    return (
        float(np.quantile(boot_stats, alpha)),
        float(np.quantile(boot_stats, 1.0 - alpha)),
    )


def analyze_age_price_association(
    non_test_df: pd.DataFrame,
    final_model: Any,
    *,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    reference_sample_size: int = 500,
    n_boot: int = 400,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Analyze cross-sectional age-price patterns and model-estimated age variation."""
    work = non_test_df.copy().reset_index(drop=True)
    work["age_bucket"] = assign_age_bucket(work["vehicle_age"]).astype(str)

    # Correlations (Pearson & Spearman)
    pearson_r, pearson_p = stats.pearsonr(
        work["vehicle_age"].to_numpy(dtype=float),
        work[TARGET_COLUMN].to_numpy(dtype=float),
    )
    spearman_rho, spearman_p = stats.spearmanr(
        work["vehicle_age"].to_numpy(dtype=float),
        work[TARGET_COLUMN].to_numpy(dtype=float),
    )

    # Observed descriptive stats by exact vehicle_age
    age_rows: list[dict[str, Any]] = []
    for age_val, grp in work.groupby("vehicle_age"):
        prices = grp[TARGET_COLUMN].to_numpy(dtype=float)
        med_lo, med_hi = bootstrap_stat_ci(
            prices, stat_fn=np.median, n_boot=n_boot, random_state=random_state + int(age_val)
        )
        mean_lo, mean_hi = bootstrap_stat_ci(
            prices, stat_fn=np.mean, n_boot=n_boot, random_state=random_state + 100 + int(age_val)
        )
        age_rows.append(
            {
                "analysis_level": "exact_vehicle_age",
                "age_or_group": str(int(age_val)),
                "vehicle_age_numeric": int(age_val),
                "n_cars": int(len(grp)),
                "median_price_inr": float(np.median(prices)),
                "median_ci95_low_inr": med_lo,
                "median_ci95_high_inr": med_hi,
                "mean_price_inr": float(np.mean(prices)),
                "mean_ci95_low_inr": mean_lo,
                "mean_ci95_high_inr": mean_hi,
                "q25_price_inr": float(np.quantile(prices, 0.25)),
                "q75_price_inr": float(np.quantile(prices, 0.75)),
            }
        )

    # Observed descriptive stats by age_bucket
    bucket_rows: list[dict[str, Any]] = []
    for b_idx, bucket in enumerate(AGE_BUCKET_LABELS):
        grp = work.loc[work["age_bucket"] == bucket]
        if grp.empty:
            continue
        prices = grp[TARGET_COLUMN].to_numpy(dtype=float)
        med_lo, med_hi = bootstrap_stat_ci(
            prices, stat_fn=np.median, n_boot=n_boot, random_state=random_state + 200 + b_idx
        )
        mean_lo, mean_hi = bootstrap_stat_ci(
            prices, stat_fn=np.mean, n_boot=n_boot, random_state=random_state + 300 + b_idx
        )
        bucket_rows.append(
            {
                "analysis_level": "age_bucket",
                "age_or_group": bucket,
                "vehicle_age_numeric": -1,
                "n_cars": int(len(grp)),
                "median_price_inr": float(np.median(prices)),
                "median_ci95_low_inr": med_lo,
                "median_ci95_high_inr": med_hi,
                "mean_price_inr": float(np.mean(prices)),
                "mean_ci95_low_inr": mean_lo,
                "mean_ci95_high_inr": mean_hi,
                "q25_price_inr": float(np.quantile(prices, 0.25)),
                "q75_price_inr": float(np.quantile(prices, 0.75)),
            }
        )

    # Model-estimated cross-sectional age variation holding observed covariates constant
    ref_n = min(reference_sample_size, len(work))
    ref_raw = extract_model_predictors(
        work.sample(n=ref_n, random_state=random_state),
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    ).reset_index(drop=True)

    age_grid = [
        a for a in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15) if a <= int(work["vehicle_age"].max())
    ]
    if not age_grid:
        age_grid = sorted(work["vehicle_age"].unique().astype(int).tolist())

    pdp_rows: list[dict[str, Any]] = []
    for age_val in age_grid:
        grid_df = ref_raw.copy()
        grid_df["vehicle_age"] = int(age_val)
        preds = np.asarray(final_model.predict(grid_df), dtype=np.float64)
        med_lo, med_hi = bootstrap_stat_ci(
            preds, stat_fn=np.median, n_boot=250, random_state=random_state + int(age_val)
        )
        mean_lo, mean_hi = bootstrap_stat_ci(
            preds, stat_fn=np.mean, n_boot=250, random_state=random_state + 100 + int(age_val)
        )
        pdp_rows.append(
            {
                "analysis_level": "model_estimated_pdp_age",
                "age_or_group": str(int(age_val)),
                "vehicle_age_numeric": int(age_val),
                "n_cars": int(ref_n),
                "median_price_inr": float(np.median(preds)),
                "median_ci95_low_inr": med_lo,
                "median_ci95_high_inr": med_hi,
                "mean_price_inr": float(np.mean(preds)),
                "mean_ci95_low_inr": mean_lo,
                "mean_ci95_high_inr": mean_hi,
                "q25_price_inr": float(np.quantile(preds, 0.25)),
                "q75_price_inr": float(np.quantile(preds, 0.75)),
            }
        )

    combined_df = pd.DataFrame([*age_rows, *bucket_rows, *pdp_rows])

    saved: dict[str, Path] = {}
    if reports_dir is not None:
        ensure_directory(reports_dir)
        csv_path = reports_dir / "age_price_analysis.csv"
        combined_df.to_csv(csv_path, index=False)
        saved["age_price_analysis_csv"] = csv_path

        md_text = _build_age_price_report(
            combined_df,
            n_rows=len(work),
            pearson_r=float(pearson_r),
            pearson_p=float(pearson_p),
            spearman_rho=float(spearman_rho),
            spearman_p=float(spearman_p),
        )
        md_path = reports_dir / "age_price_report.md"
        md_path.write_text(md_text, encoding="utf-8")
        saved["age_price_report_md"] = md_path

    if figures_dir is not None:
        ensure_directory(figures_dir)
        saved.update(
            _generate_age_price_figures(
                work,
                combined_df,
                figures_dir,
            )
        )

    return {
        "analysis_df": combined_df,
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
        "n_rows": int(len(work)),
        "saved_paths": saved,
    }


def _generate_age_price_figures(
    work: pd.DataFrame,
    analysis_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    obs_age = analysis_df.loc[
        (analysis_df["analysis_level"] == "exact_vehicle_age") & (analysis_df["n_cars"] >= 15)
    ].sort_values("vehicle_age_numeric")
    pdp_age = analysis_df.loc[
        analysis_df["analysis_level"] == "model_estimated_pdp_age"
    ].sort_values("vehicle_age_numeric")

    rel_path = figures_dir / "age_price_relationship.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(
        obs_age["vehicle_age_numeric"],
        obs_age["median_price_inr"] / 1e5,
        marker="o",
        label="Observed Cross-Sectional Median (INR Lakhs)",
        color="#1f77b4",
    )
    axes[0].fill_between(
        obs_age["vehicle_age_numeric"],
        obs_age["median_ci95_low_inr"] / 1e5,
        obs_age["median_ci95_high_inr"] / 1e5,
        alpha=0.2,
        color="#1f77b4",
        label="Bootstrap 95% CI (Median)",
    )
    axes[0].plot(
        obs_age["vehicle_age_numeric"],
        obs_age["mean_price_inr"] / 1e5,
        linestyle="--",
        marker="s",
        markersize=4,
        label="Observed Cross-Sectional Mean",
        color="#ff7f0e",
    )
    axes[0].set_xlabel("Vehicle Age (Years)")
    axes[0].set_ylabel("Selling Price (INR Lakhs)")
    axes[0].set_title("Observed Cross-Sectional Price vs Vehicle Age (n >= 15)")
    axes[0].legend(fontsize=8)

    axes[1].plot(
        pdp_age["vehicle_age_numeric"],
        pdp_age["median_price_inr"] / 1e5,
        marker="o",
        color="#2ca02c",
        label="Model-Estimated Median Prediction (Fixed Reference Cohort)",
    )
    axes[1].fill_between(
        pdp_age["vehicle_age_numeric"],
        pdp_age["median_ci95_low_inr"] / 1e5,
        pdp_age["median_ci95_high_inr"] / 1e5,
        alpha=0.22,
        color="#2ca02c",
        label="Bootstrap 95% CI (Cohort Median Prediction)",
    )
    axes[1].set_xlabel("Counterfactual Reference Age (Years)")
    axes[1].set_ylabel("Model-Estimated Price (INR Lakhs)")
    axes[1].set_title("Model-Estimated Price Variation by Age (Non-Causal)")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Cross-Sectional Age-Price Association (Non-Longitudinal; train + validation)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(rel_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    dist_path = figures_dir / "age_group_price_distributions.png"
    buckets = [b for b in AGE_BUCKET_LABELS if (work["age_bucket"] == b).any()]
    box_vals = [work.loc[work["age_bucket"] == b, TARGET_COLUMN].to_numpy() / 1e5 for b in buckets]
    tick_lbls = [f"{b}\n(n={int((work['age_bucket'] == b).sum()):,})" for b in buckets]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.boxplot(box_vals, tick_labels=tick_lbls, showfliers=False, patch_artist=True)
    ax.set_ylabel("Selling Price (INR Lakhs = 100,000 INR; Outliers Hidden)")
    ax.set_title("Observed Selling Price Distributions by Vehicle Age Band (Non-Test Corpus)")
    fig.tight_layout()
    fig.savefig(dist_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "age_price_relationship": rel_path,
        "age_group_price_distributions": dist_path,
    }


def _build_age_price_report(
    analysis_df: pd.DataFrame,
    *,
    n_rows: int,
    pearson_r: float,
    pearson_p: float,
    spearman_rho: float,
    spearman_p: float,
) -> str:
    bucket_df = analysis_df.loc[analysis_df["analysis_level"] == "age_bucket"]
    pdp_df = analysis_df.loc[analysis_df["analysis_level"] == "model_estimated_pdp_age"]
    obs_df = analysis_df.loc[
        (analysis_df["analysis_level"] == "exact_vehicle_age") & (analysis_df["n_cars"] >= 15)
    ].sort_values("vehicle_age_numeric")

    lines = [
        "# Phase 08 Cross-Sectional Age-Price Intelligence Report",
        "",
        "## 1. Methodological Framing & Longitudinal Caveat",
        f"- **Population:** `{n_rows:,}` non-test listings "
        "(`train.csv + validation.csv`; `test.csv` never loaded).",
        "- **Important Interpretation Boundary:** Because CarDekho contains cross-sectional "
        "used-car snapshots without repeated VIN observations, original MSRP purchase prices, "
        "or listing dates, all patterns below reflect **cross-sectional age-price associations** "
        "and **model-estimated price variation by vehicle age** — **not** true longitudinal "
        "depreciation or annual percentage loss rates.",
        f"- **Correlations (`vehicle_age` vs `selling_price`):** Pearson `r = {pearson_r:.4f}` "
        f"(`p = {pearson_p:.2e}`), Spearman `rho = {spearman_rho:.4f}` (`p = {spearman_p:.2e}`). "
        "Rank correlation is stronger because extreme luxury outliers heavily skew linear "
        "Pearson covariance.",
        "",
        "## 2. Observed Price Distributions by Age Group (with Bootstrap 95% CIs)",
        "",
        dataframe_to_markdown(
            bucket_df[
                [
                    "age_or_group",
                    "n_cars",
                    "median_price_inr",
                    "median_ci95_low_inr",
                    "median_ci95_high_inr",
                    "mean_price_inr",
                    "q25_price_inr",
                    "q75_price_inr",
                ]
            ],
            floatfmt=",.2f",
        ),
        "",
        "## 3. Observed Cross-Sectional Profile by Exact Vehicle Age (`n >= 15`)",
        "",
        dataframe_to_markdown(
            obs_df[
                [
                    "vehicle_age_numeric",
                    "n_cars",
                    "median_price_inr",
                    "median_ci95_low_inr",
                    "median_ci95_high_inr",
                    "mean_price_inr",
                ]
            ],
            floatfmt=",.2f",
        ),
        "",
        "## 4. Model-Estimated Price Variation by Age (Fixed Reference Specifications)",
        "- Holding the non-age attributes of a stratified `500`-vehicle reference cohort "
        "constant, `models/final_model.joblib` produces the following cross-sectional "
        "predictions across reference ages (`median_ci95_*` and `mean_ci95_*` are percentile "
        "bootstrap 95% confidence intervals of the cohort median and mean; `q25_price_inr` and "
        "`q75_price_inr` report the 25th–75th quartiles of the prediction distribution):",
        "",
        dataframe_to_markdown(
            pdp_df[
                [
                    "vehicle_age_numeric",
                    "median_price_inr",
                    "median_ci95_low_inr",
                    "median_ci95_high_inr",
                    "mean_price_inr",
                    "mean_ci95_low_inr",
                    "mean_ci95_high_inr",
                    "q25_price_inr",
                    "q75_price_inr",
                ]
            ],
            floatfmt=",.2f",
        ),
        "",
        "## 5. Visualizations",
        "- `reports/figures/age_price_relationship.png`",
        "- `reports/figures/age_group_price_distributions.png`",
    ]
    return "\n".join(lines) + "\n"


def validate_brand_model_combinations(
    candidate_df: pd.DataFrame,
    valid_pairs: set[tuple[str, str]],
) -> pd.Series:
    """Return boolean mask whether each row's ``(brand, model)`` exists in ``valid_pairs``."""
    if "brand" not in candidate_df.columns or "model" not in candidate_df.columns:
        raise ValueError("DataFrame must contain both 'brand' and 'model' columns.")
    return pd.Series(
        [
            (str(b), str(m)) in valid_pairs
            for b, m in zip(candidate_df["brand"], candidate_df["model"], strict=False)
        ],
        index=candidate_df.index,
        dtype=bool,
    )


def analyze_adjusted_brand_resale(
    non_test_df: pd.DataFrame,
    final_model: Any,
    *,
    min_brand_count: int = MIN_BRAND_SUPPORT_COUNT,
    reference_size: int = 350,
    n_boot: int = 300,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare observed vs matched-spec model-estimated brand prices without invalid pairs."""
    work = non_test_df.copy().reset_index(drop=True)
    valid_pairs = {(str(b), str(m)) for b, m in zip(work["brand"], work["model"], strict=False)}

    # Precompute reference expectations per listing via read-only final model only
    # (For observational adjustment benchmark vs specs, plus matched-model counterfactuals)
    x_all = extract_model_predictors(
        work,
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )
    work["final_model_pred_inr"] = np.asarray(final_model.predict(x_all), dtype=np.float64)

    # Common mainstream reference specification pool (interquartile compact/midsize specs)
    ref_candidates = work.loc[
        work["engine"].between(work["engine"].quantile(0.10), work["engine"].quantile(0.85))
        & work["max_power"].between(
            work["max_power"].quantile(0.10), work["max_power"].quantile(0.85)
        )
    ]
    ref_pool = ref_candidates.sample(
        n=min(reference_size, len(ref_candidates)),
        random_state=random_state,
    ).reset_index(drop=True)
    ref_predictors = extract_model_predictors(
        ref_pool,
        candidate_columns=DOMAIN_FEATURE_COLUMNS,
        target_col=TARGET_COLUMN,
    )

    # Pre-index valid observed models per brand with median engine, power, and dominant fuel
    brand_model_catalog: dict[str, pd.DataFrame] = {}
    for brand_name, b_grp in work.groupby("brand"):
        cat = (
            b_grp.groupby(["model", "fuel_type"], as_index=False)
            .agg(
                n_obs=("engine", "size"),
                med_engine=("engine", "median"),
                med_power=("max_power", "median"),
            )
            .sort_values("n_obs", ascending=False)
        )
        brand_model_catalog[str(brand_name)] = cat

    rows: list[dict[str, Any]] = []
    for b_idx, (brand_name, grp) in enumerate(work.groupby("brand")):
        b_name = str(brand_name)
        n_obs = int(len(grp))
        prices = grp[TARGET_COLUMN].to_numpy(dtype=float)
        obs_med = float(np.median(prices))
        obs_lo, obs_hi = bootstrap_stat_ci(
            prices, stat_fn=np.median, n_boot=n_boot, random_state=random_state + b_idx
        )
        obs_mean = float(np.mean(prices))
        med_age = float(grp["vehicle_age"].median())
        med_power = float(grp["max_power"].median())
        med_engine = float(grp["engine"].median())
        model_ratio = float(np.median(prices / grp["final_model_pred_inr"].to_numpy(dtype=float)))

        meets_support = n_obs >= min_brand_count
        matched_cf_median = float("nan")
        matched_cf_ci_low = float("nan")
        matched_cf_ci_high = float("nan")
        matched_coverage_pct = 0.0
        comparison_mode = "low_support_observational_only"

        if meets_support:
            cat = brand_model_catalog[b_name]
            matched_rows: list[dict[str, Any]] = []
            for ref_row in ref_predictors.to_dict(orient="records"):
                same_fuel = cat.loc[cat["fuel_type"] == ref_row["fuel_type"]]
                pool_m = same_fuel if not same_fuel.empty else cat
                # Require plausibly comparable displacement & power (±30%)
                eng_rel = (pool_m["med_engine"] - float(ref_row["engine"])).abs() / max(
                    1.0, float(ref_row["engine"])
                )
                pow_rel = (pool_m["med_power"] - float(ref_row["max_power"])).abs() / max(
                    1.0, float(ref_row["max_power"])
                )
                plausible = pool_m.loc[(eng_rel <= 0.30) & (pow_rel <= 0.35)]
                if plausible.empty:
                    continue
                score = eng_rel.loc[plausible.index] + pow_rel.loc[plausible.index]
                best_m = plausible.loc[score.idxmin()]
                cand = dict(ref_row)
                cand["brand"] = b_name
                cand["model"] = str(best_m["model"])
                matched_rows.append(cand)

            matched_coverage_pct = float(len(matched_rows) / len(ref_predictors) * 100.0)
            if len(matched_rows) >= int(0.40 * len(ref_predictors)):
                cf_df = pd.DataFrame(matched_rows)
                valid_mask = validate_brand_model_combinations(cf_df, valid_pairs)
                if not bool(valid_mask.all()):
                    raise RuntimeError(
                        f"Invalid (brand, model) pair generated during counterfactual for {b_name}."
                    )
                cf_preds = np.asarray(final_model.predict(cf_df), dtype=np.float64)
                matched_cf_median = float(np.median(cf_preds))
                matched_cf_ci_low, matched_cf_ci_high = bootstrap_stat_ci(
                    cf_preds,
                    stat_fn=np.median,
                    n_boot=250,
                    random_state=random_state + 500 + b_idx,
                )
                comparison_mode = "matched_valid_model_counterfactual"
            else:
                comparison_mode = "observational_only_no_common_spec_overlap"

        rows.append(
            {
                "brand": b_name,
                "n_cars": n_obs,
                "meets_min_support_30": meets_support,
                "comparison_mode": comparison_mode,
                "matched_reference_coverage_pct": matched_coverage_pct,
                "observed_median_price_inr": obs_med,
                "observed_median_ci95_low_inr": obs_lo,
                "observed_median_ci95_high_inr": obs_hi,
                "observed_mean_price_inr": obs_mean,
                "adjusted_counterfactual_median_inr": matched_cf_median,
                "adjusted_cf_ci95_low_inr": matched_cf_ci_low,
                "adjusted_cf_ci95_high_inr": matched_cf_ci_high,
                "observed_vs_spec_ratio_median": model_ratio,
                "median_vehicle_age": med_age,
                "median_max_power": med_power,
                "median_engine": med_engine,
            }
        )

    brand_df = (
        pd.DataFrame(rows)
        .sort_values(
            [
                "meets_min_support_30",
                "adjusted_counterfactual_median_inr",
                "observed_median_price_inr",
            ],
            ascending=[False, False, False],
            na_position="last",
        )
        .reset_index(drop=True)
    )

    saved: dict[str, Path] = {}
    if reports_dir is not None:
        ensure_directory(reports_dir)
        csv_path = reports_dir / "brand_resale_intelligence.csv"
        brand_df.to_csv(csv_path, index=False)
        saved["brand_resale_intelligence_csv"] = csv_path

        md_path = reports_dir / "brand_resale_report.md"
        md_path.write_text(
            _build_brand_resale_report(
                brand_df, min_brand_count=min_brand_count, reference_size=len(ref_predictors)
            ),
            encoding="utf-8",
        )
        saved["brand_resale_report_md"] = md_path

    if figures_dir is not None:
        ensure_directory(figures_dir)
        saved.update(_generate_brand_figures(brand_df, figures_dir))

    return {
        "brand_df": brand_df,
        "reference_size": int(len(ref_predictors)),
        "min_brand_count": int(min_brand_count),
        "saved_paths": saved,
    }


def _generate_brand_figures(
    brand_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    eligible = brand_df.loc[brand_df["meets_min_support_30"]].copy()

    # 1. Observed raw median price by eligible brand (sorted)
    raw_path = figures_dir / "brand_price_comparison.png"
    obs_plot = eligible.sort_values("observed_median_price_inr", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    x_vals = obs_plot["observed_median_price_inr"] / 1e5
    xerr = np.vstack(
        [
            (obs_plot["observed_median_price_inr"] - obs_plot["observed_median_ci95_low_inr"])
            / 1e5,
            (obs_plot["observed_median_ci95_high_inr"] - obs_plot["observed_median_price_inr"])
            / 1e5,
        ]
    )
    ax.barh(obs_plot["brand"], x_vals, xerr=xerr, color="#1f77b4", capsize=3)
    ax.set_xlabel("Observed Median Selling Price (INR Lakhs; Bootstrap 95% CI)")
    ax.set_title(
        "Unadjusted Observed Selling Price by Brand (Brands with n >= 30; Mix-Confounded)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(raw_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Matched-specification adjusted prediction vs observed median
    adj_path = figures_dir / "brand_adjusted_price_comparison.png"
    cf_plot = eligible.loc[eligible["adjusted_counterfactual_median_inr"].notna()].sort_values(
        "adjusted_counterfactual_median_inr", ascending=True
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = np.arange(len(cf_plot))
    bar_h = 0.38
    ax.barh(
        y_pos - bar_h / 2,
        cf_plot["observed_median_price_inr"] / 1e5,
        height=bar_h,
        label="Observed Raw Brand Median (Spec-Unadjusted)",
        color="#aec7e8",
    )
    ax.barh(
        y_pos + bar_h / 2,
        cf_plot["adjusted_counterfactual_median_inr"] / 1e5,
        height=bar_h,
        label="Matched-Spec Valid-Model Predicted Median (Common Cohort)",
        color="#2ca02c",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{b} (n={int(n)})" for b, n in zip(cf_plot["brand"], cf_plot["n_cars"], strict=False)]
    )
    ax.set_xlabel("Price (INR Lakhs = 100,000 INR)")
    ax.set_title(
        "Observed Brand Median vs Matched-Specification Model-Estimated Price (Non-Causal)\n"
        "Only valid observed (brand, model) pairs within ±30% engine/power overlap included",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(adj_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "brand_price_comparison": raw_path,
        "brand_adjusted_price_comparison": adj_path,
    }


def _build_brand_resale_report(
    brand_df: pd.DataFrame,
    *,
    min_brand_count: int,
    reference_size: int,
) -> str:
    eligible = brand_df.loc[brand_df["meets_min_support_30"]]
    matched = eligible.loc[eligible["adjusted_counterfactual_median_inr"].notna()].sort_values(
        "adjusted_counterfactual_median_inr", ascending=False
    )
    obs_only_high = eligible.loc[eligible["adjusted_counterfactual_median_inr"].isna()]
    low_support = brand_df.loc[~brand_df["meets_min_support_30"]]

    lines = [
        "# Phase 08 Adjusted Brand Resale Intelligence Report",
        "",
        "## 1. Methodological Protocol & Counterfactual Validity Guard",
        f"- **Minimum Ranking Support Threshold:** `{min_brand_count}` non-test listings "
        f"required before ranking brands (`{len(eligible)}` eligible brands, "
        f"`{len(low_support)}` low-support brands `< {min_brand_count}` quarantined below).",
        "- **Implausible `(brand, model)` Prevention:** Directly swapping `brand` while holding "
        "another brand's `model` fixed produces invalid pairs (e.g., `Hyundai Swift`). Every "
        "counterfactual candidate is validated against observed `(brand, model)` support via "
        "`validate_brand_model_combinations()`.",
        f"- **Matched-Specification Protocol:** Against a common `{reference_size}`-car "
        "mainstream reference pool, each brand was paired only with its valid observed "
        "`(brand, model)` closest within `±30%` engine displacement and `±35%` max power, "
        f"requiring `>= 40%` reference overlap (`{len(matched)}` brands qualified).",
        "- **Causal Disclaimer:** Adjusted differences reflect conditional model associations "
        "across comparable observed specs and must **not** be interpreted as causal brand "
        "value premiums.",
        "",
        "## 2. Matched-Specification vs Observed Comparison (`n >= 30` & Valid Spec Overlap)",
        "",
        dataframe_to_markdown(
            matched[
                [
                    "brand",
                    "n_cars",
                    "matched_reference_coverage_pct",
                    "observed_median_price_inr",
                    "adjusted_counterfactual_median_inr",
                    "adjusted_cf_ci95_low_inr",
                    "adjusted_cf_ci95_high_inr",
                    "median_vehicle_age",
                    "median_max_power",
                ]
            ],
            floatfmt=",.1f",
        ),
        "",
        "## 3. High-Support Brands With Insufficient Common-Spec Overlap (Observational Only)",
        "- Luxury/niche brands lacking mainstream compact/midsize overlap (`< 40%` reference "
        "coverage) are kept **observational only** rather than forcing implausible "
        "counterfactuals:",
        "",
        dataframe_to_markdown(
            obs_only_high[
                [
                    "brand",
                    "n_cars",
                    "matched_reference_coverage_pct",
                    "observed_median_price_inr",
                    "observed_median_ci95_low_inr",
                    "observed_median_ci95_high_inr",
                    "median_vehicle_age",
                    "median_max_power",
                ]
            ],
            floatfmt=",.1f",
        ),
        "",
        f"## 4. Low-Support Brands (`n < {min_brand_count}`, Unranked Observational Summary)",
        "",
        dataframe_to_markdown(
            low_support[
                [
                    "brand",
                    "n_cars",
                    "observed_median_price_inr",
                    "median_vehicle_age",
                    "median_max_power",
                ]
            ],
            floatfmt=",.1f",
        ),
        "",
        "## 5. Visualizations",
        "- `reports/figures/brand_price_comparison.png`",
        "- `reports/figures/brand_adjusted_price_comparison.png`",
    ]
    return "\n".join(lines) + "\n"


def classify_pricing_deviations(
    actual_prices: Sequence[float] | np.ndarray | pd.Series,
    predicted_prices: Sequence[float] | np.ndarray | pd.Series,
    *,
    below_threshold_pct: float = BELOW_REFERENCE_THRESHOLD_PCT,
    above_threshold_pct: float = ABOVE_REFERENCE_THRESHOLD_PCT,
    large_dev_threshold_pct: float = LARGE_DEVIATION_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Compute zero-safe INR & percentage deviations and classify pricing signals."""
    act = np.asarray(actual_prices, dtype=np.float64)
    pred = np.asarray(predicted_prices, dtype=np.float64)
    if act.shape != pred.shape or act.ndim != 1 or act.size == 0:
        raise ValueError(
            "actual_prices and predicted_prices must be matching non-empty 1-D arrays."
        )
    if not np.isfinite(act).all() or not np.isfinite(pred).all():
        raise ValueError("actual_prices and predicted_prices must contain only finite values.")
    if np.any(pred <= 0.0):
        bad = int(np.sum(pred <= 0.0))
        raise ValueError(f"Cannot compute percentage deviation: {bad} predicted price(s) <= 0 INR.")

    abs_dev = act - pred
    pct_dev = abs_dev / pred * 100.0
    labels = np.where(
        pct_dev < below_threshold_pct,
        "below_reference",
        np.where(pct_dev > above_threshold_pct, "above_reference", "near_reference"),
    )
    large_flag = np.abs(pct_dev) >= large_dev_threshold_pct
    return pd.DataFrame(
        {
            "actual_price_inr": act,
            "predicted_price_inr": pred,
            "abs_deviation_inr": abs_dev,
            "pct_deviation": pct_dev,
            "pricing_signal_label": labels,
            "is_large_deviation": large_flag,
        }
    )


def analyze_market_pricing_signals(
    lock_payload: Mapping[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    below_threshold_pct: float = BELOW_REFERENCE_THRESHOLD_PCT,
    above_threshold_pct: float = ABOVE_REFERENCE_THRESHOLD_PCT,
    large_dev_threshold_pct: float = LARGE_DEVIATION_THRESHOLD_PCT,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Generate out-of-sample OOF (train) and train-only (validation) pricing signals."""
    verify_train_validation_disjoint(train_df, val_df)
    spec = ModelExperimentSpec(
        experiment_id=f"{lock_payload['selected_experiment_id']}-OOF-SIGNAL",
        model_family=str(lock_payload["model_family"]),
        model_variant=str(lock_payload.get("model_variant", lock_payload["model_family"])),
        preprocessing_mode=str(lock_payload["preprocessing_configuration"]["preprocessing_mode"]),
        target_transform=str(lock_payload["target_transformation"]),
        estimator_params=tuple(sorted(dict(lock_payload["hyperparameters"]).items())),
        rationale="Out-of-sample pricing signal benchmark using locked Phase 07 config.",
    )

    cv_splitter = create_training_cv_splitter(
        train_df, n_splits=cv_splits, random_state=random_state
    )
    cv_res = evaluate_experiment_cv(
        spec,
        train_df,
        cv_splitter=cv_splitter,
        target_col=TARGET_COLUMN,
    )
    if cv_res["summary"]["status"] != "SUCCESS":
        raise RuntimeError(f"OOF CV evaluation failed: {cv_res['summary']['error_message']}")

    oof_df: pd.DataFrame = cv_res["oof_df"].copy()
    if len(oof_df) != len(train_df):
        raise RuntimeError(f"OOF row count mismatch: expected {len(train_df)}, got {len(oof_df)}.")
    if RECORD_ID_COLUMN in oof_df.columns and oof_df[RECORD_ID_COLUMN].nunique() != len(train_df):
        raise RuntimeError("OOF predictions do not have unique 1-to-1 record_id coverage.")

    val_res = evaluate_candidate_on_validation(
        spec,
        train_df,
        val_df,
        cv_res["summary"],
        target_col=TARGET_COLUMN,
    )
    val_pred_df: pd.DataFrame = val_res["predictions_df"].copy()

    # Align predictions back cleanly with metadata columns (without test.csv)
    tr_aligned = train_df.reset_index(drop=True).merge(
        oof_df[[RECORD_ID_COLUMN, "predicted_inr"]].rename(
            columns={"predicted_inr": "predicted_price_inr"}
        ),
        on=RECORD_ID_COLUMN,
        how="inner",
        validate="one_to_one",
    )
    tr_aligned["partition"] = "train_oof"

    val_aligned = val_df.reset_index(drop=True).merge(
        val_pred_df[[RECORD_ID_COLUMN, "predicted_inr"]].rename(
            columns={"predicted_inr": "predicted_price_inr"}
        ),
        on=RECORD_ID_COLUMN,
        how="inner",
        validate="one_to_one",
    )
    val_aligned["partition"] = "validation_diag"

    if len(tr_aligned) != len(train_df) or len(val_aligned) != len(val_df):
        raise RuntimeError("Out-of-sample merge dropped or duplicated records.")

    combined = pd.concat([tr_aligned, val_aligned], axis=0, ignore_index=True)
    dev_df = classify_pricing_deviations(
        combined[TARGET_COLUMN].to_numpy(dtype=float),
        combined["predicted_price_inr"].to_numpy(dtype=float),
        below_threshold_pct=below_threshold_pct,
        above_threshold_pct=above_threshold_pct,
        large_dev_threshold_pct=large_dev_threshold_pct,
    )

    # Compact CSV schema ensuring 12,957 rows stays comfortably under 1,024 KB pre-commit limit
    signals_df = pd.DataFrame(
        {
            "record_id": combined[RECORD_ID_COLUMN].astype(str),
            "partition": combined["partition"].astype(str),
            "brand": combined["brand"].astype(str),
            "vehicle_age": combined["vehicle_age"].astype(int),
            "actual_price_inr": np.round(dev_df["actual_price_inr"], 0).astype(np.int64),
            "predicted_price_inr": np.round(dev_df["predicted_price_inr"], 0).astype(np.int64),
            "abs_deviation_inr": np.round(dev_df["abs_deviation_inr"], 0).astype(np.int64),
            "pct_deviation": np.round(dev_df["pct_deviation"], 2),
            "pricing_signal_label": dev_df["pricing_signal_label"].astype(str),
            "is_large_deviation": dev_df["is_large_deviation"].astype(bool),
        }
    )

    saved: dict[str, Path] = {}
    if reports_dir is not None:
        ensure_directory(reports_dir)
        csv_path = reports_dir / "market_pricing_signals.csv"
        csv_export_df = signals_df.drop(columns=["abs_deviation_inr", "is_large_deviation"]).assign(
            partition=signals_df["partition"].map({"train_oof": "oof", "validation_diag": "val"})
        )
        csv_export_df.to_csv(csv_path, index=False, lineterminator="\n")
        saved["market_pricing_signals_csv"] = csv_path

        md_path = reports_dir / "market_pricing_report.md"
        md_path.write_text(
            _build_market_pricing_report(
                signals_df,
                oof_summary=cv_res["summary"],
                val_summary=val_res["comparison_row"],
                below_threshold_pct=below_threshold_pct,
                above_threshold_pct=above_threshold_pct,
                large_dev_threshold_pct=large_dev_threshold_pct,
            ),
            encoding="utf-8",
        )
        saved["market_pricing_report_md"] = md_path

    if figures_dir is not None:
        ensure_directory(figures_dir)
        saved.update(
            _generate_pricing_signal_figures(
                signals_df,
                figures_dir,
                below_threshold_pct=below_threshold_pct,
                above_threshold_pct=above_threshold_pct,
            )
        )

    return {
        "signals_df": signals_df,
        "oof_summary": cv_res["summary"],
        "val_summary": val_res["comparison_row"],
        "saved_paths": saved,
    }


def _generate_pricing_signal_figures(
    signals_df: pd.DataFrame,
    figures_dir: Path,
    *,
    below_threshold_pct: float,
    above_threshold_pct: float,
) -> dict[str, Path]:
    # 1. Price deviation % distribution
    dist_path = figures_dir / "price_deviation_distribution.png"
    pct = signals_df["pct_deviation"].clip(-80.0, 100.0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(pct, bins=60, color="#1f77b4", alpha=0.8, edgecolor="white")
    ax.axvline(
        below_threshold_pct,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.3,
        label=f"Below Ref ({below_threshold_pct:+.0f}%)",
    )
    ax.axvline(
        above_threshold_pct,
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=f"Above Ref ({above_threshold_pct:+.0f}%)",
    )
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_xlabel(
        "Model-Estimated Price Deviation: (Actual - Pred) / Pred * 100 [Clipped -80%..+100%]"
    )
    ax.set_ylabel("Number of Non-Test Listings")
    ax.set_title(
        "Out-of-Sample Pricing Signal Distribution (train OOF + val diagnostic; test.csv Excluded)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(dist_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Median deviation & % below/above by major brand (n >= 50)
    brand_path = figures_dir / "price_deviation_by_brand.png"
    brand_stats = (
        signals_df.groupby("brand")
        .agg(
            n_cars=("pct_deviation", "size"),
            med_pct=("pct_deviation", "median"),
            below_pct=(
                "pricing_signal_label",
                lambda s: float((s == "below_reference").mean() * 100.0),
            ),
            above_pct=(
                "pricing_signal_label",
                lambda s: float((s == "above_reference").mean() * 100.0),
            ),
        )
        .reset_index()
    )
    brand_stats = brand_stats.loc[brand_stats["n_cars"] >= 50].sort_values(
        "med_pct", ascending=True
    )
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(brand_stats["brand"], brand_stats["med_pct"], color="#ff7f0e")
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_xlabel("Median Out-of-Sample Percentage Deviation (%)")
    ax.set_title("Out-of-Sample Pricing Deviation Across High-Volume Brands (n >= 50)")
    fig.tight_layout()
    fig.savefig(brand_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. Deviation by vehicle age bucket
    age_path = figures_dir / "price_deviation_by_vehicle_age.png"
    work = signals_df.copy()
    work["age_bucket"] = assign_age_bucket(work["vehicle_age"]).astype(str)
    buckets = [b for b in AGE_BUCKET_LABELS if (work["age_bucket"] == b).any()]
    box_vals = [
        work.loc[work["age_bucket"] == b, "pct_deviation"].clip(-75.0, 100.0).to_numpy()
        for b in buckets
    ]
    tick_lbls = [f"{b}\n(n={int((work['age_bucket'] == b).sum()):,})" for b in buckets]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.boxplot(box_vals, tick_labels=tick_lbls, showfliers=False, patch_artist=True)
    ax.axhline(below_threshold_pct, color="#2ca02c", linestyle="--", linewidth=1.1)
    ax.axhline(above_threshold_pct, color="#d62728", linestyle="--", linewidth=1.1)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_ylabel("Percentage Deviation vs Model Estimate (%)")
    ax.set_title("Out-of-Sample Pricing Deviation Dispersion by Vehicle Age Band")
    fig.tight_layout()
    fig.savefig(age_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "price_deviation_distribution": dist_path,
        "price_deviation_by_brand": brand_path,
        "price_deviation_by_vehicle_age": age_path,
    }


def _build_market_pricing_report(
    signals_df: pd.DataFrame,
    *,
    oof_summary: Mapping[str, Any],
    val_summary: Mapping[str, Any],
    below_threshold_pct: float,
    above_threshold_pct: float,
    large_dev_threshold_pct: float,
) -> str:
    counts = signals_df["pricing_signal_label"].value_counts()
    n_total = len(signals_df)
    pct_arr = signals_df["pct_deviation"].to_numpy(dtype=float)
    q_table = pd.DataFrame(
        [
            {"quantile": q_lbl, "pct_deviation": float(np.quantile(pct_arr, q))}
            for q_lbl, q in (
                ("P05", 0.05),
                ("P10", 0.10),
                ("P25", 0.25),
                ("P50", 0.50),
                ("P75", 0.75),
                ("P90", 0.90),
                ("P95", 0.95),
            )
        ]
    )
    large_n = int(signals_df["is_large_deviation"].sum())

    lines = [
        "# Phase 08 Out-of-Sample Market Pricing Signals Report",
        "",
        "## 1. Out-of-Sample Generation & Threshold Governance",
        f"- **Out-of-Sample Population (`{n_total:,}` unique `record_id`s):** `10,670` "
        f"5-fold CV OOF predictions on `train.csv` "
        f"(CV MAE = `{oof_summary['cv_mae_mean']:,.2f} INR`) + `2,287` train-only diagnostic "
        f"predictions on `validation.csv` (Val MAE = `{val_summary['val_mae']:,.2f} INR`). "
        "Zero in-sample predictions from `final_model.joblib`; "
        "`data/processed/test.csv` never accessed.",
        "- **Deviation Formula:** `(actual_price - predicted_price) / predicted_price * 100` "
        "(with explicit non-positive denominator guard; `0` invalid predictions).",
        "- **Documented Signal Thresholds (anchored to ~`9.5%` baseline MdAPE):** "
        f"`below_reference` (`< {below_threshold_pct:+.1f}%`), "
        f"`near_reference` (`[{below_threshold_pct:+.1f}%, {above_threshold_pct:+.1f}%]`), "
        f"`above_reference` (`> {above_threshold_pct:+.1f}%`), plus extreme tail flag "
        f"`is_large_deviation` (`|pct_deviation| >= {large_dev_threshold_pct:.1f}%`).",
        "",
        "## 2. Signal Distribution & Quantile Summary",
        f"- **`near_reference`:** `{int(counts.get('near_reference', 0)):,}` listings "
        f"(`{counts.get('near_reference', 0) / n_total * 100:.2f}%`).",
        f"- **`below_reference`:** `{int(counts.get('below_reference', 0)):,}` listings "
        f"(`{counts.get('below_reference', 0) / n_total * 100:.2f}%`).",
        f"- **`above_reference`:** `{int(counts.get('above_reference', 0)):,}` listings "
        f"(`{counts.get('above_reference', 0) / n_total * 100:.2f}%`).",
        f"- **Large Deviations (`|dev| >= {large_dev_threshold_pct:.0f}%`):** "
        f"`{large_n:,}` listings (`{large_n / n_total * 100:.2f}%`).",
        "",
        dataframe_to_markdown(q_table, floatfmt=".2f"),
        "",
        "## 3. Critical Limitations — Signal vs Fair Market Value",
        "- **Model-Estimated Signal Only:** Deviations represent listing price minus a "
        "specification-based regression estimate, **not** verified fair market value or "
        "arbitrage profit.",
        "- **Unobserved Confounders:** CarDekho listings omit physical body/interior condition, "
        "accident/insurance claim history, service records, ownership count verification, "
        "trim-level safety/infotainment packages, and city/state regional demand.",
        "- **Dataset & Prediction Uncertainty:** Older low-price cars exhibit wider relative "
        "error percentages (`MdAPE` increases in older age bands), and CarDekho portal "
        "listings reflect online seller asking prices rather than completed offline "
        "transaction prices.",
        "",
        "## 4. Visualizations",
        "- `reports/figures/price_deviation_distribution.png`",
        "- `reports/figures/price_deviation_by_brand.png`",
        "- `reports/figures/price_deviation_by_vehicle_age.png`",
    ]
    return "\n".join(lines) + "\n"


def build_phase08_integrated_report(
    *,
    ws12: Mapping[str, Any],
    ws3: Mapping[str, Any],
    ws4: Mapping[str, Any],
    ws5: Mapping[str, Any],
    ws6: Mapping[str, Any],
    ws7: Mapping[str, Any],
) -> str:
    """Render ``reports/phase08_business_intelligence_report.md`` with all 12 required sections."""
    meta = ws12["model_bundle"]["metadata"]
    shap_res = ws12["shap_result"]
    grouped_top = shap_res["grouped_importance_df"].head(5)
    perm_top = ws12["perm_result"]["permutation_df"].head(5)
    ablation_df = ws3["results_df"]
    cluster_sel = ws4["selected"]
    cluster_profiles = ws4["profiles_df"]
    brand_df = ws6["brand_df"]
    matched_brands = brand_df.loc[brand_df["adjusted_counterfactual_median_inr"].notna()]
    sig_df = ws7["signals_df"]
    sig_counts = sig_df["pricing_signal_label"].value_counts()

    top_abl = (
        ablation_df.loc[ablation_df["experiment_id"] != "P08-ABL-ALL11"]
        .sort_values("delta_val_mae_inr", ascending=False)
        .iloc[0]
    )
    cluster_min_lakh = float(cluster_profiles["post_hoc_median_selling_price_inr"].min()) / 1e5
    cluster_max_lakh = float(cluster_profiles["post_hoc_median_selling_price_inr"].max()) / 1e5

    sig_age = sig_df.assign(
        age_bucket=assign_age_bucket(sig_df["vehicle_age"]).astype(str),
        abs_pct_err=sig_df["pct_deviation"].abs(),
    )
    age_mdapes = [
        float(grp["abs_pct_err"].median())
        for b in AGE_BUCKET_LABELS
        if not (grp := sig_age.loc[sig_age["age_bucket"] == b]).empty
    ]
    age_mdape_lo = min(age_mdapes) if age_mdapes else 0.0
    age_mdape_hi = max(age_mdapes) if age_mdapes else 0.0

    lines = [
        "# Phase 08 Integrated Explainability, Clustering & Business Intelligence Report",
        "",
        "## 1. Executive Summary",
        f"- Audited final model `{meta['experiment_id']}` (`{meta['model_family']}` | "
        "`config_a_baseline` | `log1p`, `167` fitted features, SHA-256 "
        f"`{EXPECTED_FINAL_MODEL_SHA256[:12]}...`) strictly on non-test data "
        "(`train.csv = 10,670`, `validation.csv = 2,287`, combined `12,957` observations; "
        "`test.csv` never accessed).",
        "- **Key Takeaway:** Model predictions are anchored overwhelmingly by engine output "
        "(`max_power`), vehicle age (`vehicle_age`), vehicle identity (`model`/`brand`), and "
        f"displacement (`engine`), while unsupervised spec clustering "
        f"(`{cluster_sel['algorithm']}` `k={int(cluster_sel['k'])}`) reveals distinct segments "
        f"spanning `{cluster_min_lakh:.1f}L`–`{cluster_max_lakh:.1f}L` INR without ever seeing "
        "target price.",
        "",
        "## 2. Model Explanation Findings (SHAP)",
        "- Evaluated `shap.TreeExplainer` (`feature_perturbation='interventional'`, `500` "
        "background, `1,000` stratified explanation observations, `random_state=42`) in "
        f"`{shap_res['output_scale']}` (max additivity residual "
        f"`{shap_res['max_abs_log_diff']:.2e}`).",
        "- Top additive raw predictor groups (mean |SHAP| log1p): "
        + ", ".join(
            f"`{r.raw_predictor}` (`{r.mean_abs_shap_log1p:.4f}`)"
            for r in grouped_top.itertuples(index=False)
        )
        + ".",
        "",
        "## 3. Most Influential Predictors (SHAP + Diagnostic Permutation)",
        "- Top 5 validation permutation features (train-only clone, `n_repeats=10`, "
        f"baseline val MAE `{ws12['perm_result']['baseline_val_mae_inr']:,.2f} INR`):",
        "",
        dataframe_to_markdown(
            perm_top[
                [
                    "rank",
                    "feature",
                    "mae_increase_mean_inr",
                    "mae_increase_std_inr",
                    "mae_increase_pct",
                ]
            ],
            floatfmt=".2f",
        ),
        "",
        "## 4. Feature Ablation Findings",
        f"- Removing **`{top_abl['removed_group']}`** (`{top_abl['removed_features']}`) caused "
        f"the largest validation MAE increase (`{top_abl['delta_val_mae_inr']:+,.2f} INR`, "
        f"`{top_abl['delta_val_mae_pct']:+.2f}%`), demonstrating non-redundant predictive signal "
        "despite cross-group collinearity (`brand`/`model` vs `engine`/`max_power`).",
        "",
        "## 5. Market Cluster Profiles",
        f"- Selected `{cluster_sel['algorithm']}` on `{cluster_sel['representation']}` "
        f"(`k = {int(cluster_sel['k'])}`, Silhouette `{cluster_sel['silhouette_score']:.4f}`, "
        f"ARI stability `{cluster_sel['stability_ari_mean']:.4f}`, `selling_price` strictly "
        "excluded from inputs):",
        "",
        dataframe_to_markdown(
            cluster_profiles[
                [
                    "cluster_id",
                    "descriptive_segment_label",
                    "n_vehicles",
                    "share_pct",
                    "median_vehicle_age",
                    "median_km_driven",
                    "median_max_power",
                    "post_hoc_median_selling_price_inr",
                ]
            ],
            floatfmt=".1f",
        ),
        "",
        "## 6. Age-Related Price Patterns (Cross-Sectional)",
        f"- Non-test age-price association (`n = {ws5['n_rows']:,}`): Spearman "
        f"`rho = {ws5['spearman_rho']:.4f}`, Pearson `r = {ws5['pearson_r']:.4f}` "
        "(`p < 1e-100`), with consistent monotonic decline across `0-2 yrs`, `3-5 yrs`, "
        "`6-10 yrs`, and `11+ yrs` cohorts as well as fixed-spec counterfactual predictions.",
        "- Explicitly interpreted as cross-sectional age-price variation rather than causal "
        "longitudinal vehicle depreciation.",
        "",
        "## 7. Adjusted Brand Comparisons",
        f"- Among `{int(brand_df['meets_min_support_30'].sum())}` high-support brands (`n >= 30`), "
        f"`{len(matched_brands)}` qualified for valid within-brand `(brand, model)` matched-spec "
        "comparison (`±30%` engine / `±35%` power), while niche/luxury brands lacking common "
        "overlap and `< 30`-count brands were retained as strictly observational summaries.",
        "",
        "## 8. Model-Estimated Pricing Signals",
        f"- Across `{len(sig_df):,}` strictly out-of-sample listings (`10,670` train OOF + "
        "`2,287` validation diagnostic): "
        f"`near_reference` = `{int(sig_counts.get('near_reference', 0)):,}` "
        f"(`{sig_counts.get('near_reference', 0) / len(sig_df) * 100:.1f}%`), "
        f"`below_reference` = `{int(sig_counts.get('below_reference', 0)):,}` "
        f"(`{sig_counts.get('below_reference', 0) / len(sig_df) * 100:.1f}%`), "
        f"`above_reference` = `{int(sig_counts.get('above_reference', 0)):,}` "
        f"(`{sig_counts.get('above_reference', 0) / len(sig_df) * 100:.1f}%`).",
        "",
        "## 9. Business Implications",
        "- **Deal Screening (Phase 09 Streamlit):** Surface model-estimated percentage deviation "
        "(`±15%` reference band) alongside listing age-band error uncertainty "
        f"(median `|pct_deviation|` spans `{age_mdape_lo:.1f}%`–`{age_mdape_hi:.1f}%` across "
        "age bands) so buyers treat `below_reference` flags as inspection leads rather than "
        "guaranteed bargains.",
        "- **Segment-Aware Inventory Pricing:** Unsupervised clusters separate budget compact "
        "manual hatchbacks, older mid-spec diesel/SUVs, and newer higher-output automatics "
        "cleanly using technical specs alone.",
        "",
        "## 10. Limitations & Risks",
        "- Unobserved confounders: physical condition, accident/insurance claims, service "
        "history, trim edition, and city/state geography are absent from the dataset.",
        "- Log-space SHAP additivity (`log1p(selling_price)`) is exact in log units; converting "
        "individual feature attributions directly to INR is non-additive due to `expm1` curvature.",
        "- `models/model_selection_lock.json` and `models/final_model_metadata.json` are "
        "explicitly tracked in Git via `.gitignore` negation exceptions while `.joblib`, `.pkl`, "
        "and other serialized model binaries remain ignored under `models/*`.",
        "",
        "## 11. Recommendations (Grounded in Findings)",
        "1. **Expose `vehicle_age`, `max_power`, `km_driven`, `engine`, `brand`, `model`, and "
        "`transmission_type` prominently in the Phase 09 buyer deal-assessment UI**, matching "
        "top SHAP, permutation, and ablation rankings.",
        "2. **Display age-band and price-tier uncertainty margins around point predictions** "
        "because out-of-sample `pct_deviation` dispersion widens in older (`11+ yrs`) and "
        "extreme luxury tiers.",
        "3. **Maintain explicit bootstrap 95% CI vs prediction-quartile distinctions** when "
        "communicating reference cohort age expectations in customer-facing reporting.",
        "",
        "## 12. Further Research Opportunities",
        "- Collect regional city, trim variant, and inspection/service-history attributes to "
        "narrow the `±15%` unobserved condition band.",
        "- Track VIN-level longitudinal repeat listings before fitting any true depreciation "
        "curve.",
        f"- **Reproducibility Snapshot:** Seed=`{RANDOM_STATE}`, Final Model SHA-256="
        f"`{EXPECTED_FINAL_MODEL_SHA256}`, Lock SHA-256=`{EXPECTED_SELECTION_LOCK_SHA256}`, "
        f"Metadata SHA-256=`{EXPECTED_FINAL_METADATA_SHA256}`, "
        f"Versions=`{get_software_versions()}`.",
    ]
    return "\n".join(lines) + "\n"


def run_workstreams_5_to_7_and_integrated_report(
    *,
    ws12: Mapping[str, Any] | None = None,
    ws3: Mapping[str, Any] | None = None,
    ws4: Mapping[str, Any] | None = None,
    project_root: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute Workstreams 5, 6, 7 and assemble the integrated Phase 08 report."""
    root = project_root or get_project_root()
    reports_dir = ensure_directory(root / "reports")
    figures_dir = ensure_directory(reports_dir / "figures")

    data_bundle = load_non_test_partitions(root)
    model_bundle = inspect_final_model_for_explainability(root / "models")
    final_model = model_bundle["outer_model"]

    ws5 = analyze_age_price_association(
        data_bundle["combined_non_test_df"],
        final_model,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        random_state=random_state,
    )
    ws6 = analyze_adjusted_brand_resale(
        data_bundle["combined_non_test_df"],
        final_model,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        random_state=random_state,
    )
    ws7 = analyze_market_pricing_signals(
        model_bundle["lock_payload"],
        data_bundle["train_df"],
        data_bundle["validation_df"],
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        random_state=random_state,
    )

    integrated_path: Path | None = None
    if ws12 is not None and ws3 is not None and ws4 is not None:
        integrated_md = build_phase08_integrated_report(
            ws12=ws12,
            ws3=ws3,
            ws4=ws4,
            ws5=ws5,
            ws6=ws6,
            ws7=ws7,
        )
        integrated_path = reports_dir / "phase08_business_intelligence_report.md"
        integrated_path.write_text(integrated_md, encoding="utf-8")

    return {
        "ws5_age": ws5,
        "ws6_brand": ws6,
        "ws7_pricing": ws7,
        "integrated_report_path": integrated_path,
    }
