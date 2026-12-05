"""Phase 08 Workstream 4: Leakage-safe market segmentation & clustering (no selling_price input)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    RAW_INDEX_COLUMN,
    RECORD_ID_COLUMN,
    REDUNDANT_NAME_COLUMN,
    TARGET_COLUMN,
    assert_no_diagnostic_or_target_leakage,
    is_diagnostic_column,
)
from cardekho.explainability import load_non_test_partitions
from cardekho.feature_engineering import BASE_NUMERIC_FEATURES
from cardekho.logging_config import get_logger
from cardekho.model_registry import RANDOM_STATE
from cardekho.preprocessing import QuantileOutlierClipper
from cardekho.utils import dataframe_to_markdown, ensure_directory, get_project_root
from cardekho.validation import validate_dataframe_non_empty

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

CLUSTERING_REPRESENTATIONS: tuple[str, ...] = (
    "numeric_plus_compact_cat_no_model",
    "numeric_plus_weighted_brand_model",
    "numeric_only",
)


class BlockWeightTransformer(BaseEstimator, TransformerMixin):
    """Scale a feature block by a constant scalar or inverse sqrt(block width)."""

    def __init__(self, *, weight: float = 1.0, normalize_by_sqrt_dim: bool = False) -> None:
        self.weight = weight
        self.normalize_by_sqrt_dim = normalize_by_sqrt_dim

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,  # noqa: N803
        y: Any = None,
    ) -> BlockWeightTransformer:
        del y
        arr = np.asarray(X, dtype=np.float64)
        n_cols = max(1, arr.shape[1] if arr.ndim > 1 else 1)
        self.scale_factor_ = float(
            self.weight / np.sqrt(n_cols) if self.normalize_by_sqrt_dim else self.weight
        )
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:  # noqa: N803
        arr = np.asarray(X, dtype=np.float64)
        return arr * self.scale_factor_


def validate_clustering_inputs(
    df: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = DOMAIN_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Extract clustering predictor matrix strictly excluding target, IDs, and diagnostic flags."""
    validate_dataframe_non_empty(df, name="clustering_input")
    cols = list(feature_columns)

    forbidden_requested = [
        c
        for c in cols
        if c in {TARGET_COLUMN, RAW_INDEX_COLUMN, RECORD_ID_COLUMN, REDUNDANT_NAME_COLUMN}
        or is_diagnostic_column(c)
    ]
    if forbidden_requested:
        raise ValueError(
            f"Forbidden column(s) in clustering features: {forbidden_requested}. "
            "selling_price, IDs, car_name, and dq_flag_* must never enter clustering."
        )

    invalid = [c for c in cols if c not in DOMAIN_FEATURE_COLUMNS]
    if invalid:
        raise ValueError(f"Non-approved column(s) requested for clustering: {invalid}.")

    assert_no_diagnostic_or_target_leakage(cols, target_col=TARGET_COLUMN)
    cluster_x = df.loc[:, cols].copy(deep=True).reset_index(drop=True)
    # Extra defense in depth
    if TARGET_COLUMN in cluster_x.columns or any(
        is_diagnostic_column(c) for c in cluster_x.columns
    ):
        raise RuntimeError("Target or diagnostic column leaked into clustering matrix.")
    return cluster_x


def build_clustering_preprocessor(representation: str) -> ColumnTransformer:
    """Build a clustering preprocessing ColumnTransformer preventing high-cardinality domination."""
    if representation not in CLUSTERING_REPRESENTATIONS:
        raise ValueError(
            f"Unknown clustering representation '{representation}'. "
            f"Expected one of {CLUSTERING_REPRESENTATIONS}."
        )

    num_pipe = Pipeline(
        steps=[
            (
                "clipper",
                QuantileOutlierClipper(
                    lower_quantile=0.005,
                    upper_quantile=0.995,
                    columns=BASE_NUMERIC_FEATURES,
                ),
            ),
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", RobustScaler()),
        ]
    )

    if representation == "numeric_only":
        return ColumnTransformer(
            transformers=[("numeric", num_pipe, list(BASE_NUMERIC_FEATURES))],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    compact_cat_cols = ["seller_type", "fuel_type", "transmission_type"]
    compact_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20,
                    sparse_output=False,
                ),
            ),
            ("weight", BlockWeightTransformer(weight=0.8, normalize_by_sqrt_dim=True)),
        ]
    )
    brand_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=50,
                    sparse_output=False,
                ),
            ),
            ("weight", BlockWeightTransformer(weight=0.5, normalize_by_sqrt_dim=True)),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", num_pipe, list(BASE_NUMERIC_FEATURES)),
        ("compact_cat", compact_cat_pipe, compact_cat_cols),
        ("brand", brand_pipe, ["brand"]),
    ]
    if representation == "numeric_plus_weighted_brand_model":
        model_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=80,
                        sparse_output=False,
                    ),
                ),
                ("weight", BlockWeightTransformer(weight=0.35, normalize_by_sqrt_dim=True)),
            ]
        )
        transformers.append(("model", model_pipe, ["model"]))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _compute_subsample_stability_ari(
    x_mat: np.ndarray,
    full_labels: np.ndarray,
    *,
    algorithm: str,
    n_clusters: int,
    n_resamples: int = 3,
    subsample_frac: float = 0.8,
    random_state: int = RANDOM_STATE,
) -> float:
    """Measure clustering stability via mean ARI across deterministic subsamples."""
    n_rows = x_mat.shape[0]
    sub_n = max(n_clusters + 2, int(n_rows * subsample_frac))
    rng = np.random.default_rng(random_state)
    aris: list[float] = []

    for rep in range(n_resamples):
        idx = rng.choice(n_rows, size=sub_n, replace=False)
        if algorithm == "KMeans":
            est = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state + rep)
            sub_labels = est.fit_predict(x_mat[idx])
        elif algorithm == "MiniBatchKMeans":
            est = MiniBatchKMeans(
                n_clusters=n_clusters,
                n_init=10,
                batch_size=min(512, sub_n),
                random_state=random_state + rep,
            )
            sub_labels = est.fit_predict(x_mat[idx])
        elif algorithm == "AgglomerativeWard":
            est = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
            sub_labels = est.fit_predict(x_mat[idx])
        else:
            raise ValueError(f"Unsupported clustering algorithm: {algorithm}")
        aris.append(float(adjusted_rand_score(full_labels[idx], sub_labels)))
    return float(np.mean(aris))


def evaluate_clustering_grid(
    x_df: pd.DataFrame,
    *,
    k_values: Sequence[int] = tuple(range(2, 11)),
    representations: Sequence[str] = CLUSTERING_REPRESENTATIONS,
    random_state: int = RANDOM_STATE,
    ward_sample_size: int = 3000,
) -> dict[str, Any]:
    """Compare KMeans, MiniBatchKMeans, and Ward across k=2..10 and representations."""
    cluster_x = validate_clustering_inputs(x_df)
    rows: list[dict[str, Any]] = []
    matrices: dict[str, np.ndarray] = {}
    preprocessors: dict[str, ColumnTransformer] = {}

    for rep in representations:
        prep = build_clustering_preprocessor(rep)
        x_mat = np.asarray(prep.fit_transform(cluster_x), dtype=np.float64)
        matrices[rep] = x_mat
        preprocessors[rep] = prep

        n_rows = x_mat.shape[0]
        rng = np.random.default_rng(random_state)
        sil_idx = (
            rng.choice(n_rows, size=min(4000, n_rows), replace=False)
            if n_rows > 4000
            else np.arange(n_rows)
        )
        ward_idx = (
            rng.choice(n_rows, size=min(ward_sample_size, n_rows), replace=False)
            if n_rows > ward_sample_size
            else np.arange(n_rows)
        )

        for k in k_values:
            if k >= n_rows:
                continue
            for alg in ("KMeans", "MiniBatchKMeans", "AgglomerativeWard"):
                # Run AgglomerativeWard cleanly on deterministic subsample
                t0 = time.perf_counter()
                if alg == "KMeans":
                    est = KMeans(n_clusters=k, n_init=10, random_state=random_state)
                    labels = est.fit_predict(x_mat)
                    eval_mat = x_mat
                    eval_sil_mat = x_mat[sil_idx]
                    eval_sil_labels = labels[sil_idx]
                elif alg == "MiniBatchKMeans":
                    est = MiniBatchKMeans(
                        n_clusters=k,
                        n_init=10,
                        batch_size=min(512, n_rows),
                        random_state=random_state,
                    )
                    labels = est.fit_predict(x_mat)
                    eval_mat = x_mat
                    eval_sil_mat = x_mat[sil_idx]
                    eval_sil_labels = labels[sil_idx]
                else:
                    est = AgglomerativeClustering(n_clusters=k, linkage="ward")
                    eval_mat = x_mat[ward_idx]
                    labels = est.fit_predict(eval_mat)
                    eval_sil_mat = eval_mat
                    eval_sil_labels = labels

                elapsed = time.perf_counter() - t0
                n_unique = len(np.unique(labels))
                if n_unique < 2:
                    continue

                sil = float(silhouette_score(eval_sil_mat, eval_sil_labels))
                dbi = float(davies_bouldin_score(eval_mat, labels))
                chi = float(calinski_harabasz_score(eval_mat, labels))

                _, counts = np.unique(labels, return_counts=True)
                min_share = float(np.min(counts) / len(labels) * 100.0)
                max_share = float(np.max(counts) / len(labels) * 100.0)
                ari = _compute_subsample_stability_ari(
                    eval_mat,
                    labels,
                    algorithm=alg,
                    n_clusters=k,
                    n_resamples=3,
                    random_state=random_state,
                )

                rows.append(
                    {
                        "representation": rep,
                        "algorithm": alg,
                        "k": int(k),
                        "n_features_encoded": int(x_mat.shape[1]),
                        "n_rows_evaluated": int(len(labels)),
                        "silhouette_score": sil,
                        "davies_bouldin_index": dbi,
                        "calinski_harabasz_score": chi,
                        "stability_ari_mean": ari,
                        "min_cluster_count": int(np.min(counts)),
                        "min_cluster_share_pct": min_share,
                        "max_cluster_share_pct": max_share,
                        "fit_time_sec": float(elapsed),
                    }
                )

    comp_df = pd.DataFrame(rows)
    return {
        "comparison_df": comp_df,
        "matrices": matrices,
        "preprocessors": preprocessors,
    }


def select_best_clustering_configuration(
    comparison_df: pd.DataFrame,
    *,
    min_cluster_share_pct: float = 3.0,
    min_k: int = 3,
    max_k: int = 7,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select clustering config balancing Silhouette, DBI, CHI, stability ARI, and cluster size."""
    if comparison_df.empty:
        raise ValueError("Clustering comparison DataFrame cannot be empty.")

    df = comparison_df.copy()
    eligible = df.loc[
        (df["algorithm"].isin(["KMeans", "MiniBatchKMeans"]))
        & (df["min_cluster_share_pct"] >= min_cluster_share_pct)
        & (df["k"].between(min_k, max_k))
    ].copy()
    if eligible.empty:
        eligible = df.loc[df["algorithm"].isin(["KMeans", "MiniBatchKMeans"])].copy()
    if eligible.empty:
        eligible = df.copy()

    def _norm_up(s: pd.Series) -> pd.Series:
        span = float(s.max() - s.min())
        return (s - s.min()) / span if span > 1e-12 else pd.Series(0.5, index=s.index)

    def _norm_down(s: pd.Series) -> pd.Series:
        return 1.0 - _norm_up(s)

    # Balanced multi-metric composite score (no single metric dominates)
    eligible["composite_score"] = (
        0.30 * _norm_up(eligible["silhouette_score"])
        + 0.25 * _norm_down(eligible["davies_bouldin_index"])
        + 0.20 * _norm_up(eligible["calinski_harabasz_score"])
        + 0.25 * _norm_up(eligible["stability_ari_mean"])
    )
    ranked = eligible.sort_values(
        by=["composite_score", "silhouette_score", "stability_ari_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    winner = ranked.iloc[0].to_dict()

    df["is_selected"] = (
        (df["representation"] == winner["representation"])
        & (df["algorithm"] == winner["algorithm"])
        & (df["k"] == int(winner["k"]))
    )
    return df, winner


def _assign_data_driven_cluster_label(
    row: Mapping[str, Any], overall_medians: Mapping[str, float]
) -> str:
    """Assign an objective descriptive segment label strictly from inspected cluster medians."""
    age = float(row["median_vehicle_age"])
    km = float(row["median_km_driven"])
    power = float(row["median_max_power"])
    engine = float(row["median_engine"])
    dom_fuel = str(row["dominant_fuel_type"])
    dom_trans = str(row["dominant_transmission_type"])

    if power >= overall_medians["max_power"] * 1.45 or engine >= overall_medians["engine"] * 1.45:
        tier = "Higher-Output / Larger-Engine"
    elif (
        power <= overall_medians["max_power"] * 0.90 and engine <= overall_medians["engine"] * 0.90
    ):
        tier = "Compact / Small-Displacement"
    else:
        tier = "Mid-Spec"

    if age >= overall_medians["vehicle_age"] * 1.3 or km >= overall_medians["km_driven"] * 1.25:
        usage_desc = "Older / Higher-Mileage"
    elif age <= max(3.5, overall_medians["vehicle_age"] * 0.75):
        usage_desc = "Newer / Lower-Age"
    else:
        usage_desc = "Mid-Age"

    return f"{tier}, {usage_desc} ({dom_fuel}, {dom_trans})"


def build_cluster_profiles(
    non_test_df: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute post-clustering vehicle and descriptive INR selling-price profiles."""
    if len(non_test_df) != len(labels):
        raise ValueError("Cluster labels length does not match input dataset length.")

    profiled = non_test_df.copy().reset_index(drop=True)
    profiled["cluster_id"] = labels.astype(int)

    overall_medians = {
        "vehicle_age": float(profiled["vehicle_age"].median()),
        "km_driven": float(profiled["km_driven"].median()),
        "engine": float(profiled["engine"].median()),
        "max_power": float(profiled["max_power"].median()),
    }

    total_n = len(profiled)
    rows: list[dict[str, Any]] = []
    for cid, grp in profiled.groupby("cluster_id"):
        top_brands = grp["brand"].value_counts().head(3)
        brand_str = ", ".join(f"{b} ({c / len(grp) * 100:.0f}%)" for b, c in top_brands.items())
        dom_fuel = str(grp["fuel_type"].value_counts().idxmax())
        dom_fuel_pct = float(grp["fuel_type"].value_counts().iloc[0] / len(grp) * 100.0)
        dom_trans = str(grp["transmission_type"].value_counts().idxmax())
        dom_trans_pct = float(grp["transmission_type"].value_counts().iloc[0] / len(grp) * 100.0)

        row: dict[str, Any] = {
            "cluster_id": int(cid),
            "n_vehicles": int(len(grp)),
            "share_pct": float(len(grp) / total_n * 100.0),
            "median_vehicle_age": float(grp["vehicle_age"].median()),
            "median_km_driven": float(grp["km_driven"].median()),
            "median_engine": float(grp["engine"].median()),
            "median_max_power": float(grp["max_power"].median()),
            "median_mileage": float(grp["mileage"].median()),
            "median_seats": float(grp["seats"].median()),
            "dominant_brands": brand_str,
            "dominant_fuel_type": f"{dom_fuel} ({dom_fuel_pct:.0f}%)",
            "dominant_transmission_type": f"{dom_trans} ({dom_trans_pct:.0f}%)",
            "post_hoc_median_selling_price_inr": float(grp[TARGET_COLUMN].median()),
            "post_hoc_iqr_selling_price_inr": float(
                grp[TARGET_COLUMN].quantile(0.75) - grp[TARGET_COLUMN].quantile(0.25)
            ),
            "post_hoc_mean_selling_price_inr": float(grp[TARGET_COLUMN].mean()),
        }
        # Clean label using raw fuel/trans names
        label_inputs = {
            **row,
            "dominant_fuel_type": dom_fuel,
            "dominant_transmission_type": dom_trans,
        }
        row["descriptive_segment_label"] = _assign_data_driven_cluster_label(
            label_inputs, overall_medians
        )
        rows.append(row)

    profiles_df = (
        pd.DataFrame(rows)
        .sort_values("post_hoc_median_selling_price_inr", ascending=True)
        .reset_index(drop=True)
    )
    label_map = dict(
        zip(profiles_df["cluster_id"], profiles_df["descriptive_segment_label"], strict=False)
    )
    profiled["descriptive_segment_label"] = profiled["cluster_id"].map(label_map)
    return profiled, profiles_df


def generate_clustering_figures(
    comparison_df: pd.DataFrame,
    selected: dict[str, Any],
    x_mat: np.ndarray,
    profiled_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    figures_dir: Path,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Path]:
    """Generate the 3 required Phase 08 clustering diagnostic and profile visualizations."""
    ensure_directory(figures_dir)

    # 1. Silhouette, Davies-Bouldin & Calinski-Harabasz across k for KMeans
    sil_path = figures_dir / "clustering_silhouette_scores.png"
    km_only = comparison_df.loc[comparison_df["algorithm"] == "KMeans"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for rep, grp in km_only.groupby("representation"):
        g = grp.sort_values("k")
        axes[0].plot(g["k"], g["silhouette_score"], marker="o", label=rep)
        axes[1].plot(g["k"], g["davies_bouldin_index"], marker="o", label=rep)
        axes[2].plot(g["k"], g["calinski_harabasz_score"], marker="o", label=rep)
    for ax in axes:
        ax.axvline(int(selected["k"]), color="#333333", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Number of Clusters (k)")
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("Silhouette Score (higher = tighter)")
    axes[0].set_title("Silhouette vs k (KMeans)")
    axes[1].set_ylabel("Davies-Bouldin Index (lower = tighter)")
    axes[1].set_title("Davies-Bouldin vs k (KMeans)")
    axes[2].set_ylabel("Calinski-Harabasz Score (higher = separated)")
    axes[2].set_title("Calinski-Harabasz vs k (KMeans)")
    fig.suptitle(
        f"Multi-Metric Cluster Selection Without selling_price | Selected: {selected['algorithm']} "
        f"({selected['representation']}, k={int(selected['k'])})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(sil_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. 2D PCA illustrative cluster projection (explicitly labeled illustrative only)
    vis_path = figures_dir / "cluster_visualization.png"
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(x_mat)
    plot_n = min(4000, len(coords))
    rng = np.random.default_rng(random_state)
    sub_idx = rng.choice(len(coords), size=plot_n, replace=False)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for cid in profiles_df["cluster_id"]:
        lbl = str(
            profiles_df.loc[profiles_df["cluster_id"] == cid, "descriptive_segment_label"].iloc[0]
        )
        mask = (profiled_df["cluster_id"].to_numpy()[sub_idx]) == cid
        ax.scatter(
            coords[sub_idx[mask], 0],
            coords[sub_idx[mask], 1],
            s=14,
            alpha=0.55,
            label=f"C{cid}: {lbl}",
        )
    evr = pca.explained_variance_ratio_ * 100.0
    ax.set_xlabel(f"Illustrative PCA Component 1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"Illustrative PCA Component 2 ({evr[1]:.1f}% variance)")
    ax.set_title(
        "Illustrative 2D PCA Projection of Vehicle-Spec Market Segments (No selling_price Input)\n"
        "Note: 2D PCA projection is visual aid only and does not prove discrete natural boundaries",
        fontsize=10,
        fontweight="bold",
    )
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(vis_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. Post-clustering descriptive INR price profiles
    price_path = figures_dir / "cluster_price_profiles.png"
    order_cids = profiles_df["cluster_id"].tolist()
    box_data = [
        profiled_df.loc[profiled_df["cluster_id"] == cid, TARGET_COLUMN].to_numpy() / 1e5
        for cid in order_cids
    ]
    tick_labels = [
        f"C{cid} (n="
        f"{int(profiles_df.loc[profiles_df['cluster_id'] == cid, 'n_vehicles'].iloc[0]):,})\n"
        f"{profiles_df.loc[profiles_df['cluster_id'] == cid, 'descriptive_segment_label'].iloc[0]}"
        for cid in order_cids
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(
        box_data,
        orientation="horizontal",
        tick_labels=tick_labels,
        showfliers=False,
        patch_artist=True,
    )
    ax.set_xlabel(
        "Post-Clustering Observed Selling Price (INR Lakhs = 100,000 INR; Outliers Hidden)"
    )
    ax.set_title(
        "Descriptive Selling Price Distribution Across Unsupervised Market Segments\n"
        "(selling_price was strictly excluded from clustering inputs)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(price_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "clustering_silhouette_scores": sil_path,
        "cluster_visualization": vis_path,
        "cluster_price_profiles": price_path,
    }


def build_clustering_report(
    comparison_df: pd.DataFrame,
    selected: dict[str, Any],
    profiles_df: pd.DataFrame,
    *,
    n_non_test_rows: int,
) -> str:
    """Render ``reports/clustering_report.md``."""
    top_configs = (
        comparison_df.loc[comparison_df["k"] == int(selected["k"])]
        .sort_values("silhouette_score", ascending=False)
        .head(9)
    )
    lines = [
        "# Phase 08 Unsupervised Market Segmentation & Clustering Report",
        "",
        "## 1. Leakage-Safe Input Design",
        f"- **Population:** `{n_non_test_rows:,}` cleaned non-test listings "
        "(`train.csv + validation.csv`; `test.csv` never accessed).",
        "- **Excluded Fields:** `selling_price` (target), `record_id`, `Unnamed: 0`, "
        "`car_name`, and all `dq_flag_*` diagnostic flags were strictly excluded prior to "
        "preprocessing.",
        "- **High-Cardinality Distance Control:** Evaluated "
        "`numeric_plus_compact_cat_no_model` (omitting `model` and applying √dim-normalized "
        "`0.5`/`0.8` block scaling after `QuantileOutlierClipper(0.5%-99.5%) + RobustScaler`), "
        "`numeric_plus_weighted_brand_model` (heavily downweighted rare-grouped `model`), and "
        "`numeric_only`.",
        "",
        "## 2. Multi-Metric Model Selection",
        f"- **Selected Configuration:** **`{selected['algorithm']}`** with representation "
        f"**`{selected['representation']}`** at **`k = {int(selected['k'])}`**.",
        f"- **Selected Metrics:** Silhouette = `{selected['silhouette_score']:.4f}`, "
        f"Davies-Bouldin = `{selected['davies_bouldin_index']:.4f}`, "
        f"Calinski-Harabasz = `{selected['calinski_harabasz_score']:,.1f}`, "
        f"Subsample ARI Stability = `{selected['stability_ari_mean']:.4f}`, "
        f"Minimum Cluster Share = `{selected['min_cluster_share_pct']:.2f}%`.",
        "- **Why Not Higher Silhouette at k=2?:** Selecting `k=2` collapses the entire used-car "
        "market into a trivial split; multi-metric balancing across Silhouette, Davies-Bouldin, "
        "Calinski-Harabasz, ARI stability, and minimum cluster size (`>= 3%`) yielded richer, "
        "operationally distinct segments.",
        "",
        f"### Comparison Across Representations & Algorithms at `k = {int(selected['k'])}`",
        "",
        dataframe_to_markdown(
            top_configs[
                [
                    "representation",
                    "algorithm",
                    "k",
                    "silhouette_score",
                    "davies_bouldin_index",
                    "calinski_harabasz_score",
                    "stability_ari_mean",
                    "min_cluster_share_pct",
                ]
            ],
            floatfmt=".4f",
        ),
        "",
        "## 3. Interpretable Segment Profiles (Post-Clustering Descriptive Target Only)",
        "",
        dataframe_to_markdown(
            profiles_df[
                [
                    "cluster_id",
                    "descriptive_segment_label",
                    "n_vehicles",
                    "share_pct",
                    "median_vehicle_age",
                    "median_km_driven",
                    "median_engine",
                    "median_max_power",
                    "dominant_brands",
                    "dominant_fuel_type",
                    "dominant_transmission_type",
                    "post_hoc_median_selling_price_inr",
                    "post_hoc_iqr_selling_price_inr",
                ]
            ],
            floatfmt=".1f",
        ),
        "",
        "## 4. Visualization & Interpretation Caveat",
        "- `reports/figures/clustering_silhouette_scores.png`",
        "- `reports/figures/cluster_visualization.png` *(2D PCA projection is an illustrative "
        "visualization aid only and must not be interpreted as proof of hard natural cluster "
        "separation.)*",
        "- `reports/figures/cluster_price_profiles.png`",
    ]
    return "\n".join(lines) + "\n"


def run_workstream_4_clustering(
    *,
    project_root: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute Workstream 4 unsupervised clustering strictly on non-test predictors."""
    root = project_root or get_project_root()
    reports_dir = ensure_directory(root / "reports")
    figures_dir = ensure_directory(reports_dir / "figures")

    data_bundle = load_non_test_partitions(root)
    non_test_df = data_bundle["combined_non_test_df"]
    cluster_x = validate_clustering_inputs(non_test_df)

    grid_res = evaluate_clustering_grid(cluster_x, random_state=random_state)
    annotated_comp, selected = select_best_clustering_configuration(grid_res["comparison_df"])

    rep_name = str(selected["representation"])
    chosen_mat = grid_res["matrices"][rep_name]
    chosen_k = int(selected["k"])
    chosen_alg = str(selected["algorithm"])

    if chosen_alg == "KMeans":
        final_clusterer = KMeans(n_clusters=chosen_k, n_init=10, random_state=random_state)
    else:
        final_clusterer = MiniBatchKMeans(
            n_clusters=chosen_k,
            n_init=10,
            batch_size=min(512, len(chosen_mat)),
            random_state=random_state,
        )
    labels = final_clusterer.fit_predict(chosen_mat)

    profiled_df, profiles_df = build_cluster_profiles(non_test_df, labels)
    figs = generate_clustering_figures(
        annotated_comp,
        selected,
        chosen_mat,
        profiled_df,
        profiles_df,
        figures_dir,
        random_state=random_state,
    )

    comp_csv_path = reports_dir / "clustering_model_comparison.csv"
    prof_csv_path = reports_dir / "cluster_profiles.csv"
    report_path = reports_dir / "clustering_report.md"

    annotated_comp.to_csv(comp_csv_path, index=False)
    profiles_df.to_csv(prof_csv_path, index=False)
    report_path.write_text(
        build_clustering_report(
            annotated_comp,
            selected,
            profiles_df,
            n_non_test_rows=len(non_test_df),
        ),
        encoding="utf-8",
    )

    return {
        "comparison_df": annotated_comp,
        "selected": selected,
        "profiles_df": profiles_df,
        "profiled_df": profiled_df,
        "saved_paths": {
            "clustering_model_comparison_csv": comp_csv_path,
            "cluster_profiles_csv": prof_csv_path,
            "clustering_report_md": report_path,
            **figs,
        },
    }
