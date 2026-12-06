"""Cached report/model loaders and editorial EUR Plotly & PNG visual components."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cardekho.app_data import (
    ArtifactIntegrityReport,
    LoadedComparisonArtifact,
    get_figure_path,
    load_approved_report_csv,
    load_approved_report_md,
    load_comparison_model_registry,
    load_final_model_verified,
    load_reference_schema,
    verify_artifact_integrity,
)
from cardekho.app_validation import Top4ComparisonResult
from cardekho.currency import (
    convert_inr_columns_to_eur,
    convert_inr_series_to_eur,
    convert_inr_to_eur,
    format_eur,
)
from cardekho.model_artifact_bootstrap import (
    BootstrappedArtifactsResult,
    ensure_all_model_artifacts,
    sanitize_secret_text,
)

PALETTE_PRIMARY = "#1D4ED8"
PALETTE_TEAL = "#0F766E"
PALETTE_AMBER = "#B45309"
PALETTE_SLATE = "#64748B"
PALETTE_INK = "#0F172A"
PALETTE_ROSE = "#BE123C"


def _apply_editorial_layout(fig: go.Figure, *, title: str, height: int = 400) -> go.Figure:
    """Apply consistent clean white editorial chart styling to any Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 15, "color": PALETTE_INK},
            "x": 0.0,
            "y": 0.96,
            "yanchor": "top",
        },
        template="plotly_white",
        height=height,
        margin={"l": 20, "r": 24, "t": 72, "b": 28},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, Segoe UI, sans-serif", "color": PALETTE_INK, "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, automargin=True)
    return fig


@st.cache_resource(show_spinner="Verifying and caching approved model artifacts...")
def cached_bootstrap_artifacts() -> BootstrappedArtifactsResult:
    """Resolve and SHA-256 verify all four approved binaries (local dev or HF cache)."""
    return ensure_all_model_artifacts()


@st.cache_resource(show_spinner="Loading locked XGBoost final model artifact...")
def cached_load_final_model() -> tuple[Any, dict[str, Any], ArtifactIntegrityReport]:
    """Load and SHA-256 verify ``final_model.joblib`` once per app session."""
    boot = cached_bootstrap_artifacts()
    return load_final_model_verified(model_path_override=boot.final_model_path)


@st.cache_resource(show_spinner=False)
def cached_comparison_registry() -> tuple[LoadedComparisonArtifact, ...]:
    """Load read-only Top 4 comparison artifacts (all four required, zero test.csv access)."""
    boot = cached_bootstrap_artifacts()
    return load_comparison_model_registry(
        artifact_paths_override=boot.comparison_artifact_paths,
        final_model_path_override=boot.final_model_path,
        enforce_approved_hashes=True,
        require_all_available=True,
    )


@st.cache_data(show_spinner=False)
def _cached_verified_integrity_report(
    model_path_str: str,
    metadata_sha256: str | None = None,
    lock_sha256: str | None = None,
) -> ArtifactIntegrityReport:
    """Cache verified integrity report for an already-bootstrapped model path."""
    _ = (metadata_sha256, lock_sha256)
    return verify_artifact_integrity(model_path_override=Path(model_path_str))


def cached_integrity_status() -> ArtifactIntegrityReport:
    """Return integrity status across metadata/lock manifests and bootstrapped binaries."""
    static_report = verify_artifact_integrity(check_model_binary=False)
    if not (static_report.metadata_verified and static_report.lock_verified):
        return static_report

    try:
        boot = cached_bootstrap_artifacts()
    except Exception as exc:  # noqa: BLE001
        safe_msg = sanitize_secret_text(str(exc))
        combined_errors = (safe_msg, *(err for err in static_report.errors if err != safe_msg))
        return ArtifactIntegrityReport(
            model_path=static_report.model_path,
            metadata_path=static_report.metadata_path,
            lock_path=static_report.lock_path,
            reference_schema_path=static_report.reference_schema_path,
            model_exists=False,
            model_sha256=None,
            model_hash_verified=False,
            metadata_verified=static_report.metadata_verified,
            metadata_sha256=static_report.metadata_sha256,
            lock_verified=static_report.lock_verified,
            lock_sha256=static_report.lock_sha256,
            reference_schema_exists=static_report.reference_schema_exists,
            experiment_id=static_report.experiment_id,
            errors=combined_errors,
            warnings=static_report.warnings,
        )
    return _cached_verified_integrity_report(
        str(boot.final_model_path),
        static_report.metadata_sha256,
        static_report.lock_sha256,
    )


@st.cache_data(show_spinner=False)
def cached_reference_schema() -> dict[str, Any]:
    """Load non-test dropdown/bounds reference schema."""
    return load_reference_schema()


@st.cache_data(show_spinner=False)
def cached_report_csv(relative_path: str) -> pd.DataFrame:
    """Load and validate an approved Phase 02-08 report CSV."""
    return load_approved_report_csv(relative_path)


@st.cache_data(show_spinner=False)
def cached_report_md(relative_path: str) -> str:
    """Load an approved Markdown report."""
    return load_approved_report_md(relative_path)


def render_approved_figure(
    filename: str,
    *,
    caption: str,
    use_container_width: bool = True,
) -> None:
    """Safely display an approved non-monetary PNG figure with graceful error handling."""
    try:
        path = get_figure_path(filename)
        st.image(str(path), caption=caption, use_container_width=use_container_width)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Unable to load approved figure '{filename}': {exc}")


def build_brand_distribution_chart(brand_df: pd.DataFrame, *, top_n: int = 12) -> go.Figure:
    """Interactive bar chart of top brands by raw listing count (Phase 02 EDA)."""
    subset = brand_df.sort_values("count", ascending=False).head(top_n).iloc[::-1]
    fig = px.bar(
        subset,
        x="count",
        y="category",
        orientation="h",
        text="percentage",
        labels={"count": "Listings (Count)", "category": "Brand"},
        color_discrete_sequence=[PALETTE_PRIMARY],
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Listings: %{x:,}<br>Share: %{text:.2f}%<extra></extra>",
    )
    return _apply_editorial_layout(
        fig,
        title=f"Top {top_n} Brands in Raw CarDekho Dataset (n = 15,411)",
        height=420,
    )


def build_price_distribution_chart(signals_df: pd.DataFrame) -> go.Figure:
    """Interactive EUR selling_price & log1p distribution across 12,957 non-test listings."""
    eur_prices = convert_inr_series_to_eur(signals_df["actual_price_inr"])
    log_eur_prices = np.log1p(eur_prices)
    median_eur = float(eur_prices.median())
    mean_eur = float(eur_prices.mean())

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Actual Selling Price Distribution (EUR)",
            "Log-Compressed Scale: log1p(Selling Price EUR)",
        ),
    )
    fig.add_trace(
        go.Histogram(
            x=eur_prices,
            nbinsx=60,
            marker_color=PALETTE_PRIMARY,
            name="Listings (EUR)",
            hovertemplate="Price Bin: €%{x:,.0f}<br>Count: %{y:,}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_vline(
        x=median_eur,
        line_dash="solid",
        line_color=PALETTE_TEAL,
        annotation_text=f"Median {format_eur(median_eur, decimals=0)}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=mean_eur,
        line_dash="dash",
        line_color=PALETTE_ROSE,
        annotation_text=f"Mean {format_eur(mean_eur, decimals=0)}",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=log_eur_prices,
            nbinsx=45,
            marker_color=PALETTE_TEAL,
            name="log1p(EUR)",
            hovertemplate="log1p(EUR): %{x:.2f}<br>Count: %{y:,}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Selling Price (EUR)", row=1, col=1)
    fig.update_xaxes(title_text="log1p(Selling Price EUR)", row=1, col=2)
    fig.update_yaxes(title_text="Listing Count", row=1, col=1)
    fig.update_yaxes(title_text="Listing Count", row=1, col=2)
    fig.update_layout(showlegend=False)
    return _apply_editorial_layout(
        fig,
        title="Target Selling Price Skewness in EUR (12,957 Non-Test Reference Listings)",
        height=390,
    )


def build_bivariate_categorical_price_chart(
    fuel_df: pd.DataFrame,
    trans_df: pd.DataFrame,
    seller_df: pd.DataFrame,
) -> go.Figure:
    """Grouped EUR median and IQR selling prices across fuel, transmission, and seller types."""
    rows: list[dict[str, Any]] = []
    for df, col_name, group_label in (
        (trans_df, "transmission_type", "Transmission"),
        (fuel_df, "fuel_type", "Fuel Type"),
        (seller_df, "seller_type", "Seller Type"),
    ):
        conv = convert_inr_columns_to_eur(
            df,
            {"median": "median_eur", "q25": "q25_eur", "q75": "q75_eur"},
        )
        for _, r in conv.sort_values("median_eur", ascending=True).iterrows():
            rows.append(
                {
                    "category": f"{group_label}: {r[col_name]}",
                    "median_eur": float(r["median_eur"]),
                    "q25_eur": float(r["q25_eur"]),
                    "q75_eur": float(r["q75_eur"]),
                    "count": int(r["count"]),
                    "group": group_label,
                }
            )
    plot_df = pd.DataFrame(rows)
    fig = go.Figure(
        data=[
            go.Bar(
                y=plot_df["category"],
                x=plot_df["median_eur"],
                orientation="h",
                marker_color=PALETTE_PRIMARY,
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": plot_df["q75_eur"] - plot_df["median_eur"],
                    "arrayminus": plot_df["median_eur"] - plot_df["q25_eur"],
                    "color": PALETTE_SLATE,
                    "thickness": 1.3,
                },
                customdata=plot_df[["count", "q25_eur", "q75_eur"]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Median Price: €%{x:,.2f}<br>"
                    "IQR (Q25–Q75): €%{customdata[1]:,.0f} – €%{customdata[2]:,.0f}<br>"
                    "Listings: %{customdata[0]:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_xaxes(title_text="Median Selling Price (EUR) with Q25–Q75 IQR Bars")
    return _apply_editorial_layout(
        fig,
        title="Bivariate Median Selling Price (EUR) Across Key Categorical Features (Raw EDA)",
        height=410,
    )


def build_dq_highlights_chart(dq_df: pd.DataFrame, odo_df: pd.DataFrame) -> go.Figure:
    """Interactive 2-panel EDA data quality audit chart with EUR price axis for odometer tail."""
    odo_eur = convert_inr_columns_to_eur(odo_df, {"selling_price": "selling_price_eur"})
    odo_eur["km_eq_price"] = (
        odo_eur["anomaly_reasons"].astype(str).str.contains("km_driven==selling_price")
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Affected Row Counts by Data-Quality Issue (Log Scale)",
            "High Odometer Tail (>500k km) vs. Selling Price (EUR)",
        ),
    )
    ordered_dq = dq_df.sort_values("affected_rows", ascending=True)
    fig.add_trace(
        go.Bar(
            y=ordered_dq["issue_id"],
            x=ordered_dq["affected_rows"],
            orientation="h",
            marker_color=PALETTE_AMBER,
            customdata=ordered_dq[["topic", "classification"]],
            hovertemplate=(
                "<b>%{y}</b>: %{customdata[0]}<br>"
                "Affected Rows: %{x:,}<br>"
                "Classification: %{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(type="log", title_text="Affected Rows (log scale)", row=1, col=1)

    for flag_val, label, color in (
        (False, "Other High-Odometer Rows", PALETTE_PRIMARY),
        (True, "Flagged km_driven == selling_price (INR)", PALETTE_ROSE),
    ):
        sub = odo_eur.loc[odo_eur["km_eq_price"] == flag_val]
        fig.add_trace(
            go.Scatter(
                x=sub["km_driven"],
                y=sub["selling_price_eur"],
                mode="markers",
                marker={"size": 9, "color": color, "opacity": 0.85},
                name=label,
                customdata=sub[["brand", "model", "vehicle_age"]],
                hovertemplate=(
                    "<b>%{customdata[0]} %{customdata[1]}</b> (%{customdata[2]}y)<br>"
                    "Odometer: %{x:,} km<br>"
                    "Selling Price: €%{y:,.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Kilometres Driven (km)", row=1, col=2)
    fig.update_yaxes(title_text="Selling Price (EUR)", row=1, col=2)
    return _apply_editorial_layout(
        fig,
        title="Phase 02 Data-Quality Audit: Issue Counts & High-Odometer EUR Tail",
        height=400,
    )


def build_cleaning_summary_chart() -> go.Figure:
    """Interactive Phase 03 deterministic row reconciliation & quality-flag chart."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Row Reconciliation (DQ-02 Deduplication)",
            "Targeted Quality Fixes & Diagnostic Audit Flags",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=["Raw Rows", "Dropped Duplicates", "Cleaned Rows"],
            y=[15411, 167, 15244],
            marker_color=[PALETTE_PRIMARY, PALETTE_ROSE, PALETTE_TEAL],
            text=["15,411", "167", "15,244"],
            textposition="outside",
            hovertemplate="<b>%{x}</b>: %{y:,} rows<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    flags = [
        ("DQ-04: age==0 & km>10k", 1),
        ("DQ-03: seats==0 -> NaN", 2),
        ("DQ-05: km >= 1M", 2),
        ("DQ-07: ISUZU -> Isuzu", 2),
        ("DQ-06: Electric review", 4),
        ("DQ-05: km > 500k", 12),
        ("DQ-05: km == price", 22),
    ]
    fig.add_trace(
        go.Bar(
            y=[f[0] for f in flags],
            x=[f[1] for f in flags],
            orientation="h",
            marker_color=PALETTE_PRIMARY,
            text=[str(f[1]) for f in flags],
            textposition="outside",
            hovertemplate="<b>%{y}</b>: %{x} rows<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Listing Count", range=[0, 17500], row=1, col=1)
    fig.update_xaxes(title_text="Affected Row Count", range=[0, 26], row=1, col=2)
    return _apply_editorial_layout(
        fig,
        title="Phase 03 Deterministic Cleaning Summary (15,411 -> 15,244 Non-Duplicate Records)",
        height=390,
    )


def build_split_architecture_chart() -> go.Figure:
    """Visual horizontal partition chart showing 70/15/15 split & 5-fold CV (Phase 04)."""
    labels = ["Test Holdout (15.0%)", "Validation Holdout (15.0%)", "Training Partition (70.0%)"]
    counts = [2287, 2287, 10670]
    roles = [
        "Locked strictly untouched until single Phase 07 evaluation",
        "Candidate comparison & final model selection lock",
        "5-Fold Shuffled KFold CV (8,536 train / 2,134 fold-val per split)",
    ]
    colors = [PALETTE_AMBER, PALETTE_TEAL, PALETTE_PRIMARY]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=counts,
                orientation="h",
                marker_color=colors,
                text=[f"{c:,} rows ({c / 15244 * 100:.1f}%)" for c in counts],
                textposition="inside",
                customdata=roles,
                hovertemplate="<b>%{y}</b><br>Rows: %{x:,}<br>Role: %{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="Cleaned Non-Duplicate Listings (Total = 15,244)")
    return _apply_editorial_layout(
        fig,
        title="Leakage-Safe Dataset Partitioning (10-Bin Price-Quantile Stratified)",
        height=290,
    )


def build_cv_benchmark_chart(cv_df: pd.DataFrame, *, top_n: int = 16) -> go.Figure:
    """Interactive horizontal comparison of Phase 06 5-Fold CV MAE in EUR."""
    subset = (
        cv_df.loc[cv_df["status"] == "succeeded"]
        .sort_values("cv_mae_mean", ascending=True)
        .head(top_n)
        .iloc[::-1]
        .copy()
    )
    subset = convert_inr_columns_to_eur(
        subset,
        {
            "cv_mae_mean": "cv_mae_mean_eur",
            "cv_mae_std": "cv_mae_std_eur",
            "cv_rmse_mean": "cv_rmse_mean_eur",
        },
    )
    fig = px.bar(
        subset,
        x="cv_mae_mean_eur",
        y="experiment_id",
        color="target_transform",
        orientation="h",
        error_x="cv_mae_std_eur",
        labels={
            "cv_mae_mean_eur": "5-Fold CV Mean MAE (EUR) — Lower is Better",
            "experiment_id": "Experiment ID",
            "target_transform": "Target Formulation",
        },
        color_discrete_map={"log1p": PALETTE_PRIMARY, "raw": PALETTE_AMBER},
        custom_data=[
            "model_family",
            "preprocessing_mode",
            "cv_rmse_mean_eur",
            "cv_r2_mean",
            "cv_mdape_mean",
        ],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]} · %{customdata[1]})<br>"
            "CV MAE: €%{x:,.2f}<br>"
            "CV RMSE: €%{customdata[2]:,.2f}<br>"
            "CV R²: %{customdata[3]:.4f}<br>"
            "CV MdAPE: %{customdata[4]:.2f}%<extra></extra>"
        )
    )
    return _apply_editorial_layout(
        fig,
        title=f"Top {top_n} Phase 06 Experiments by 5-Fold Training CV MAE in EUR (train.csv Only)",
        height=500,
    )


def build_validation_shortlist_chart(val_df: pd.DataFrame) -> go.Figure:
    """Interactive grouped CV vs. Validation MAE (EUR) chart for Phase 06 shortlist."""
    ordered = convert_inr_columns_to_eur(
        val_df.sort_values("val_mae", ascending=True),
        {
            "cv_mae_mean": "cv_mae_mean_eur",
            "val_mae": "val_mae_eur",
            "val_rmse": "val_rmse_eur",
        },
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=ordered["experiment_id"],
            y=ordered["cv_mae_mean_eur"],
            name="5-Fold Train CV MAE (EUR)",
            marker_color="#94A3B8",
            hovertemplate="<b>%{x}</b><br>CV MAE: €%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=ordered["experiment_id"],
            y=ordered["val_mae_eur"],
            name="Validation Holdout MAE (EUR)",
            marker_color=PALETTE_PRIMARY,
            customdata=ordered[["val_rmse_eur", "val_r2", "val_mdape"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Validation MAE: €%{y:,.2f}<br>"
                "Validation RMSE: €%{customdata[0]:,.2f}<br>"
                "Validation R²: %{customdata[1]:.4f}<br>"
                "Validation MdAPE: %{customdata[2]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="MAE (EUR)")
    fig.update_xaxes(title_text="Shortlisted Candidate")
    return _apply_editorial_layout(
        fig,
        title="Phase 06 Shortlist: 5-Fold Train CV MAE vs. Validation Holdout MAE (EUR)",
        height=410,
    )


def build_phase07_validation_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Interactive comparison of Phase 07 candidates vs Phase 06 benchmark in EUR."""
    ordered = convert_inr_columns_to_eur(
        comp_df.sort_values("val_mae", ascending=True),
        {"val_mae": "val_mae_eur"},
    )
    colors = [
        PALETTE_TEAL if bool(sel) else (PALETTE_AMBER if bool(bench) else PALETTE_SLATE)
        for sel, bench in zip(
            ordered["is_final_selected"], ordered["is_phase06_benchmark"], strict=True
        )
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["experiment_id"],
                y=ordered["val_mae_eur"],
                marker_color=colors,
                text=[format_eur(v, decimals=2) for v in ordered["val_mae_eur"]],
                textposition="outside",
                customdata=ordered[["model_family", "val_mdape", "val_r2", "selection_status"]],
                hovertemplate=(
                    "<b>%{x}</b> (%{customdata[0]})<br>"
                    "Validation MAE: €%{y:,.2f}<br>"
                    "Validation MdAPE: %{customdata[1]:.2f}%<br>"
                    "Validation R²: %{customdata[2]:.4f}<br>"
                    "Status: %{customdata[3]}<extra></extra>"
                ),
            )
        ]
    )
    max_mae = float(ordered["val_mae_eur"].max()) if not ordered.empty else 1100.0
    fig.update_yaxes(title_text="Validation Holdout MAE (EUR)", range=[0, max_mae * 1.18])
    fig.update_xaxes(title_text="Candidate Experiment")
    return _apply_editorial_layout(
        fig,
        title=("Validation Holdout MAE (EUR): Locked P07-TUNED-XGB-T012 vs. Challengers"),
        height=410,
    )


def build_phase07_test_diagnostic_charts(
    test_pred_df: pd.DataFrame,
) -> tuple[go.Figure, go.Figure]:
    """Build interactive EUR Test Actual-vs-Predicted and Residual plots from Phase 07 CSV."""
    conv = convert_inr_columns_to_eur(
        test_pred_df,
        {
            "actual_inr": "actual_eur",
            "predicted_inr": "predicted_eur",
            "residual_inr": "residual_eur",
        },
    )
    max_eur = float(max(conv["actual_eur"].max(), conv["predicted_eur"].max()))

    fig_scatter = go.Figure()
    fig_scatter.add_trace(
        go.Scatter(
            x=conv["actual_eur"],
            y=conv["predicted_eur"],
            mode="markers",
            marker={"size": 5, "color": PALETTE_PRIMARY, "opacity": 0.55},
            name="Test Listings (n = 2,287)",
            customdata=conv[["brand", "model", "ape_pct"]],
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b><br>"
                "Actual: €%{x:,.2f}<br>"
                "Predicted: €%{y:,.2f}<br>"
                "APE: %{customdata[2]:.2f}%<extra></extra>"
            ),
        )
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=[0, max_eur * 1.03],
            y=[0, max_eur * 1.03],
            mode="lines",
            line={"color": PALETTE_ROSE, "dash": "dash", "width": 2},
            name="Ideal Prediction (y = x)",
            hoverinfo="skip",
        )
    )
    fig_scatter.update_xaxes(title_text="Actual Selling Price (EUR)", rangemode="tozero")
    fig_scatter.update_yaxes(title_text="Predicted Selling Price (EUR)", rangemode="tozero")
    _apply_editorial_layout(
        fig_scatter,
        title="Phase 07 Single-Pass Test Holdout: Actual vs. Predicted Price (EUR)",
        height=400,
    )

    fig_resid = go.Figure()
    fig_resid.add_trace(
        go.Scatter(
            x=conv["predicted_eur"],
            y=conv["residual_eur"],
            mode="markers",
            marker={"size": 5, "color": PALETTE_TEAL, "opacity": 0.50},
            name="Residual (Actual - Predicted)",
            customdata=conv[["brand", "model", "actual_eur"]],
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b><br>"
                "Predicted: €%{x:,.2f}<br>"
                "Actual: €%{customdata[2]:,.2f}<br>"
                "Residual: €%{y:,.2f}<extra></extra>"
            ),
        )
    )
    fig_resid.add_hline(y=0.0, line_dash="dash", line_color=PALETTE_ROSE)
    fig_resid.update_xaxes(title_text="Predicted Selling Price (EUR)", rangemode="tozero")
    fig_resid.update_yaxes(title_text="Residual: Actual − Predicted (EUR)")
    _apply_editorial_layout(
        fig_resid,
        title="Phase 07 Test Residual Spread vs. Predicted Price (EUR)",
        height=400,
    )
    return fig_scatter, fig_resid


def build_optuna_history_chart(opt_df: pd.DataFrame) -> go.Figure:
    """Interactive Optuna TPE optimization history for XGBoost converted once to EUR."""
    xgb_df = opt_df.loc[opt_df["model_family"] == "XGBRegressor"].sort_values("trial_number").copy()
    comp = xgb_df.loc[xgb_df["state"] == "COMPLETE"].copy()
    comp = convert_inr_columns_to_eur(comp, {"objective_cv_mae_inr": "objective_cv_mae_eur"})
    comp["best_so_far_eur"] = comp["objective_cv_mae_eur"].cummin()
    best_row = comp.loc[comp["objective_cv_mae_eur"].idxmin()]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=comp["trial_number"],
            y=comp["objective_cv_mae_eur"],
            mode="markers",
            name="Completed Trial (5-Fold CV MAE EUR)",
            marker={"size": 8, "color": PALETTE_PRIMARY, "opacity": 0.78},
            hovertemplate="Trial #%{x}<br>CV MAE: €%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comp["trial_number"],
            y=comp["best_so_far_eur"],
            mode="lines",
            name="Best Objective So Far (EUR)",
            line={"color": PALETTE_ROSE, "width": 2.4},
            hovertemplate="Trial #%{x}<br>Best So Far: €%{y:,.2f}<extra></extra>",
        )
    )
    best_label = format_eur(float(best_row["objective_cv_mae_eur"]), decimals=2)
    fig.add_trace(
        go.Scatter(
            x=[int(best_row["trial_number"])],
            y=[float(best_row["objective_cv_mae_eur"])],
            mode="markers",
            name=f"Best Trial #{int(best_row['trial_number'])} ({best_label})",
            marker={"size": 14, "symbol": "star", "color": PALETTE_TEAL},
            hovertemplate="<b>Selected Trial #%{x}</b><br>CV MAE: €%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Optuna Trial Number (60 XGBoost Trials, 17 Pruned)")
    fig.update_yaxes(title_text="5-Fold CV Mean MAE (EUR)")
    return _apply_editorial_layout(
        fig,
        title="XGBoost Optuna TPE Optimization History in EUR (train.csv 5-Fold CV)",
        height=390,
    )


def build_grouped_shap_chart(shap_df: pd.DataFrame) -> go.Figure:
    """Aggregate transformed SHAP mean(|SHAP|) strictly in log1p units per raw predictor."""
    grouped = (
        shap_df.groupby("raw_predictor", as_index=False)["mean_abs_shap_log1p"]
        .sum()
        .sort_values("mean_abs_shap_log1p", ascending=True)
    )
    fig = px.bar(
        grouped,
        x="mean_abs_shap_log1p",
        y="raw_predictor",
        orientation="h",
        text="mean_abs_shap_log1p",
        labels={
            "mean_abs_shap_log1p": "Mean |SHAP| [log1p(selling_price) units]",
            "raw_predictor": "Approved Predictor",
        },
        color_discrete_sequence=[PALETTE_PRIMARY],
    )
    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside",
        hovertemplate=("<b>%{y}</b><br>Mean |SHAP|: %{x:.4f} log1p units<extra></extra>"),
    )
    max_shap = float(grouped["mean_abs_shap_log1p"].max()) if not grouped.empty else 0.35
    fig.update_xaxes(range=[0, max_shap * 1.15])
    return _apply_editorial_layout(
        fig,
        title="Global SHAP Feature Importance (Additive in log1p(selling_price) Space)",
        height=410,
    )


def build_local_shap_chart(sample_row: pd.Series) -> go.Figure:
    """Interactive horizontal local SHAP bar chart with EUR base/prediction title."""
    shap_cols = [
        c
        for c in sample_row.index
        if str(c).startswith("shap_") and str(c).endswith("_log1p") and c != "shap_sum_log1p"
    ]
    contrib = pd.DataFrame(
        [
            {
                "predictor": str(c).replace("shap_", "").replace("_log1p", ""),
                "shap_log1p": float(sample_row[c]),
            }
            for c in shap_cols
        ]
    )
    contrib = contrib.loc[contrib["shap_log1p"].abs() > 1e-6].sort_values(
        "shap_log1p", key=lambda s: s.abs(), ascending=True
    )
    colors = [PALETTE_ROSE if v > 0 else PALETTE_PRIMARY for v in contrib["shap_log1p"]]
    base_eur = convert_inr_to_eur(float(np.expm1(float(sample_row["log1p_base_value"]))))
    pred_eur = convert_inr_to_eur(float(sample_row["predicted_selling_price_inr"]))
    actual_eur = convert_inr_to_eur(float(sample_row["actual_selling_price_inr"]))

    fig = go.Figure(
        data=[
            go.Bar(
                y=contrib["predictor"],
                x=contrib["shap_log1p"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.4f}" for v in contrib["shap_log1p"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f} log1p units<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_color=PALETTE_INK, line_width=1)
    fig.update_xaxes(title_text="Grouped SHAP Contribution [log1p units; exp(SHAP) multiplier]")
    return _apply_editorial_layout(
        fig,
        title=(
            f"{sample_row['brand']} {sample_row['model']} ({int(sample_row['vehicle_age'])}y) · "
            f"Base {format_eur(base_eur, decimals=0)} -> Pred {format_eur(pred_eur, decimals=0)} "
            f"(Actual {format_eur(actual_eur, decimals=0)})"
        ),
        height=390,
    )


def build_permutation_importance_chart(perm_df: pd.DataFrame) -> go.Figure:
    """Interactive validation permutation MAE increase chart converted once to EUR."""
    ordered = convert_inr_columns_to_eur(
        perm_df.sort_values("mae_increase_mean_inr", ascending=True),
        {
            "mae_increase_mean_inr": "mae_increase_mean_eur",
            "mae_increase_std_inr": "mae_increase_std_eur",
        },
    )
    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered["feature"],
                x=ordered["mae_increase_mean_eur"],
                orientation="h",
                marker_color=PALETTE_AMBER,
                error_x={"type": "data", "array": ordered["mae_increase_std_eur"], "visible": True},
                customdata=ordered[["mae_increase_pct", "rank"]],
                hovertemplate=(
                    "<b>%{y}</b> (Rank #%{customdata[1]})<br>"
                    "Validation MAE Increase: +€%{x:,.2f}<br>"
                    "Relative Increase: +%{customdata[0]:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.update_xaxes(title_text="Validation MAE Increase Upon Permutation (EUR)")
    return _apply_editorial_layout(
        fig,
        title="Validation Permutation Importance (MAE Increase in EUR, 10 Repeats)",
        height=400,
    )


def build_feature_ablation_chart(abl_df: pd.DataFrame) -> go.Figure:
    """Interactive feature-group ablation Validation MAE chart converted once to EUR."""
    ordered = convert_inr_columns_to_eur(
        abl_df.sort_values("val_mae", ascending=True),
        {
            "val_mae": "val_mae_eur",
            "delta_val_mae_inr": "delta_val_mae_eur",
        },
    )
    colors = [
        PALETTE_TEAL if grp == "none (full baseline)" else PALETTE_PRIMARY
        for grp in ordered["removed_group"]
    ]
    ref_row = ordered.loc[ordered["removed_group"] == "none (full baseline)"]
    ref_val_eur = float(ref_row["val_mae_eur"].iloc[0]) if not ref_row.empty else None

    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered["label"],
                x=ordered["val_mae_eur"],
                orientation="h",
                marker_color=colors,
                text=[format_eur(v, decimals=2) for v in ordered["val_mae_eur"]],
                textposition="outside",
                customdata=ordered[["delta_val_mae_eur", "delta_val_mae_pct"]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Validation MAE: €%{x:,.2f}<br>"
                    "Delta vs. All-11: +€%{customdata[0]:,.2f} "
                    "(+%{customdata[1]:.2f}%)<extra></extra>"
                ),
            )
        ]
    )
    if ref_val_eur is not None:
        fig.add_vline(x=ref_val_eur, line_dash="dash", line_color=PALETTE_ROSE)
    max_v = float(ordered["val_mae_eur"].max()) if not ordered.empty else 1600.0
    fig.update_xaxes(title_text="Validation MAE (EUR)", range=[0, max_v * 1.18])
    return _apply_editorial_layout(
        fig,
        title="Controlled Feature-Group Ablation: Validation MAE in EUR",
        height=390,
    )


def build_cluster_price_chart(clus_df: pd.DataFrame) -> go.Figure:
    """Post-hoc EUR selling price distribution bar chart across the 3 spec clusters."""
    ordered = convert_inr_columns_to_eur(
        clus_df.sort_values("post_hoc_median_selling_price_inr", ascending=True),
        {
            "post_hoc_median_selling_price_inr": "median_eur",
            "post_hoc_mean_selling_price_inr": "mean_eur",
            "post_hoc_iqr_selling_price_inr": "iqr_eur",
        },
    )
    labels = [
        f"Cluster {int(r['cluster_id'])} (n={int(r['n_vehicles']):,})"
        for _, r in ordered.iterrows()
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=ordered["median_eur"],
            name="Median Price (EUR)",
            orientation="h",
            marker_color=PALETTE_PRIMARY,
            text=[format_eur(v, decimals=0) for v in ordered["median_eur"]],
            textposition="outside",
            customdata=ordered[["share_pct", "iqr_eur", "descriptive_segment_label"]],
            hovertemplate=(
                "<b>%{y}</b> — %{customdata[2]}<br>"
                "Median Price: €%{x:,.2f}<br>"
                "IQR Spread: €%{customdata[1]:,.2f}<br>"
                "Fleet Share: %{customdata[0]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=ordered["mean_eur"],
            name="Mean Price (EUR)",
            orientation="h",
            marker_color="#94A3B8",
            customdata=ordered[["descriptive_segment_label"]],
            hovertemplate=(
                "<b>%{y}</b> — %{customdata[0]}<br>Mean Price: €%{x:,.2f}<extra></extra>"
            ),
        )
    )
    max_x = (
        float(ordered[["median_eur", "mean_eur"]].to_numpy().max())
        if not ordered.empty
        else 25_000.0
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Post-Hoc Observed Selling Price (EUR)", range=[0, max_x * 1.24])
    return _apply_editorial_layout(
        fig,
        title="Post-Hoc Selling Price (EUR) Across Spec Segments (k = 3)",
        height=390,
    )


def build_age_curve_chart(age_df: pd.DataFrame, *, view_mode: str) -> go.Figure:
    """Cross-sectional age-price curve in EUR showing bootstrap 95% CIs vs. quartiles."""
    if view_mode == "Model-Estimated Fixed Spec":
        sub = age_df.loc[age_df["analysis_level"] == "model_estimated_pdp_age"].sort_values(
            "vehicle_age_numeric"
        )
        title = "Model-Estimated Price Variation Across Reference Ages in EUR (Bootstrap 95% CI)"
    else:
        sub = age_df.loc[age_df["analysis_level"] == "observed_exact_age"].sort_values(
            "vehicle_age_numeric"
        )
        sub = sub.loc[sub["n_cars"] >= 15]
        title = "Observed Cross-Sectional Median Selling Price (EUR) by Vehicle Age (n >= 15)"

    sub = convert_inr_columns_to_eur(
        sub,
        {
            "median_price_inr": "median_price_eur",
            "median_ci95_low_inr": "median_ci95_low_eur",
            "median_ci95_high_inr": "median_ci95_high_eur",
            "q25_price_inr": "q25_price_eur",
            "q75_price_inr": "q75_price_eur",
        },
    )

    fig = go.Figure()
    if sub["q25_price_eur"].notna().all() and sub["q75_price_eur"].notna().all():
        fig.add_trace(
            go.Scatter(
                x=list(sub["vehicle_age_numeric"]) + list(sub["vehicle_age_numeric"])[::-1],
                y=list(sub["q75_price_eur"]) + list(sub["q25_price_eur"])[::-1],
                fill="toself",
                fillcolor="rgba(29, 78, 216, 0.10)",
                line={"color": "rgba(255,255,255,0)"},
                name="25th–75th Quartile Band (EUR)",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=sub["vehicle_age_numeric"],
            y=sub["median_price_eur"],
            mode="lines+markers",
            name="Median Selling Price (EUR)",
            line={"color": PALETTE_PRIMARY, "width": 3},
            marker={"size": 7},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": sub["median_ci95_high_eur"] - sub["median_price_eur"],
                "arrayminus": sub["median_price_eur"] - sub["median_ci95_low_eur"],
                "color": PALETTE_TEAL,
                "thickness": 1.4,
            },
            hovertemplate=("Age: %{x:.0f} yrs<br>Median: €%{y:,.2f}<extra></extra>"),
        )
    )
    fig.update_xaxes(title_text="Vehicle Age (Years)")
    fig.update_yaxes(title_text="Selling Price (EUR)", rangemode="tozero")
    return _apply_editorial_layout(fig, title=title, height=400)


def build_brand_resale_chart(brand_df: pd.DataFrame) -> go.Figure:
    """Matched-specification vs observed median price comparison in EUR across 11 brands."""
    qualified = convert_inr_columns_to_eur(
        brand_df.loc[brand_df["comparison_mode"] == "matched_spec_valid_model"].sort_values(
            "adjusted_counterfactual_median_inr", ascending=True
        ),
        {
            "observed_median_price_inr": "observed_median_price_eur",
            "adjusted_counterfactual_median_inr": "adjusted_counterfactual_median_eur",
        },
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=qualified["brand"],
            x=qualified["observed_median_price_eur"],
            name="Observed Brand Median (Unadjusted EUR)",
            orientation="h",
            marker_color="#CBD5E1",
            hovertemplate="<b>%{y}</b><br>Observed Median: €%{x:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=qualified["brand"],
            x=qualified["adjusted_counterfactual_median_eur"],
            name="Matched-Spec Model Estimate (Non-Causal EUR)",
            orientation="h",
            marker_color=PALETTE_PRIMARY,
            hovertemplate="<b>%{y}</b><br>Matched-Spec Estimate: €%{x:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Median Price (EUR)")
    return _apply_editorial_layout(
        fig,
        title="Observed vs. Matched-Spec Brand Price Comparison in EUR (11 Mainstream Brands)",
        height=440,
    )


def build_top4_prediction_comparison_chart(comparison: Top4ComparisonResult) -> go.Figure:
    """Horizontal EUR bar chart comparing live Top 4 model predictions anchored to XGBoost."""
    entries = list(reversed(comparison.entries))
    y_labels = [
        f"{e.display_name} (Final)" if e.is_final_selected else e.display_name for e in entries
    ]
    x_vals = [
        (
            float(e.predicted_price_eur)
            if e.is_available and e.predicted_price_eur is not None
            else 0.0
        )
        for e in entries
    ]
    colors = [
        PALETTE_TEAL if e.is_final_selected else (PALETTE_PRIMARY if e.is_available else "#CBD5E1")
        for e in entries
    ]
    bar_text = [
        (
            f"{e.formatted_price_eur} (Final)"
            if e.is_final_selected
            else (
                f"{e.formatted_price_eur} ({e.pct_diff_vs_xgb:+.1f}%)"
                if e.is_available and e.pct_diff_vs_xgb is not None
                else "Unavailable (missing artifact)"
            )
        )
        for e in entries
    ]
    customdata = [
        [
            e.model_status,
            e.experiment_id,
            e.preprocessing_mode,
            e.formatted_price_eur,
        ]
        for e in entries
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                y=y_labels,
                x=x_vals,
                orientation="h",
                marker_color=colors,
                text=bar_text,
                textposition="outside",
                customdata=customdata,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Status: %{customdata[0]}<br>"
                    "Experiment: %{customdata[1]} (%{customdata[2]})<br>"
                    "Predicted Price (EUR): %{customdata[3]}<extra></extra>"
                ),
            )
        ]
    )
    xgb_eur = float(comparison.xgb_predicted_price_eur)
    fig.add_vline(
        x=xgb_eur,
        line_dash="dash",
        line_color=PALETTE_ROSE,
        annotation_text=f"XGBoost Final: {format_eur(xgb_eur, decimals=0)}",
        annotation_position="bottom right",
    )
    max_x = max([xgb_eur, *x_vals], default=xgb_eur)
    fig.update_xaxes(title_text="Predicted Selling Price (EUR)", range=[0, max_x * 1.32])
    return _apply_editorial_layout(
        fig,
        title="Compare Top 4 Model Families: Live Single-Vehicle Prediction (EUR)",
        height=320,
    )


def build_top4_phase06_comparison_chart(val_df: pd.DataFrame) -> go.Figure:
    """Compare best Phase 06 CV MAE vs Validation Holdout MAE (EUR) across the Top 4 families."""
    top4_ids = (
        "P06-26-XGB-RARE-LOG1P",
        "P06-25-XGB-BASE-LOG1P",
        "P06-14-SVR-ROBUST-LOG1P",
        "P06-20-RF-BASE-LOG1P",
        "P06-31-CAT-NATIVE-LOG1P",
    )
    sub = val_df.loc[val_df["experiment_id"].isin(top4_ids)].copy()
    sub = convert_inr_columns_to_eur(
        sub,
        {
            "cv_mae_mean": "cv_mae_mean_eur",
            "val_mae": "val_mae_eur",
            "val_rmse": "val_rmse_eur",
        },
    )
    sub = sub.sort_values("cv_mae_mean_eur", ascending=True)
    labels = [f"{r['model_family']}<br>({r['experiment_id']})" for _, r in sub.iterrows()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=sub["cv_mae_mean_eur"],
            name="5-Fold Train CV MAE (EUR · train.csv)",
            marker_color=PALETTE_TEAL,
            text=[format_eur(v, decimals=2) for v in sub["cv_mae_mean_eur"]],
            textposition="outside",
            customdata=sub[["cv_r2_mean", "cv_mdape_mean"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "5-Fold CV MAE: €%{y:,.2f}<br>"
                "CV R²: %{customdata[0]:.4f}<br>"
                "CV MdAPE: %{customdata[1]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=sub["val_mae_eur"],
            name="Validation Holdout MAE (EUR · validation.csv)",
            marker_color=PALETTE_PRIMARY,
            text=[format_eur(v, decimals=2) for v in sub["val_mae_eur"]],
            textposition="outside",
            customdata=sub[["val_r2", "val_mdape", "mae_rel_gap_pct"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Validation MAE: €%{y:,.2f}<br>"
                "Val R²: %{customdata[0]:.4f}<br>"
                "Val MdAPE: %{customdata[1]:.2f}%<br>"
                "CV->Val Gap: +%{customdata[2]:.2f}%<extra></extra>"
            ),
        )
    )
    max_y = (
        float(sub[["cv_mae_mean_eur", "val_mae_eur"]].to_numpy().max()) if not sub.empty else 1200.0
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="MAE (EUR) — Lower is Better", range=[0, max_y * 1.24])
    fig.update_xaxes(title_text="Top 4 Shortlisted Model Families (Phase 06 Best Configurations)")
    return _apply_editorial_layout(
        fig,
        title="Top 4 Leading Families: 5-Fold Train CV MAE vs. Validation Holdout MAE (EUR)",
        height=430,
    )
