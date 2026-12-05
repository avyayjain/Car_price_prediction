"""Cached report/model loaders and editorial Plotly & PNG visual components."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cardekho.app_data import (
    ArtifactIntegrityReport,
    get_figure_path,
    load_approved_report_csv,
    load_approved_report_md,
    load_final_model_verified,
    load_reference_schema,
    verify_artifact_integrity,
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
        title={"text": title, "font": {"size": 16, "color": PALETTE_INK}},
        template="plotly_white",
        height=height,
        margin={"l": 20, "r": 20, "t": 55, "b": 25},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, Segoe UI, sans-serif", "color": PALETTE_INK, "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    return fig


@st.cache_resource(show_spinner="Loading locked XGBoost final model artifact...")
def cached_load_final_model() -> tuple[Any, dict[str, Any], ArtifactIntegrityReport]:
    """Load and SHA-256 verify ``models/final_model.joblib`` once per app session."""
    return load_final_model_verified()


@st.cache_data(show_spinner=False)
def cached_integrity_status() -> ArtifactIntegrityReport:
    """Return cached artifact integrity report for status badges and diagnostics."""
    return verify_artifact_integrity()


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
    """Safely display an approved PNG figure with graceful missing-file handling."""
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
    """Interactive horizontal comparison of Phase 06 5-Fold CV MAE across target formulations."""
    subset = (
        cv_df.loc[cv_df["status"] == "succeeded"]
        .sort_values("cv_mae_mean", ascending=True)
        .head(top_n)
        .iloc[::-1]
    )
    fig = px.bar(
        subset,
        x="cv_mae_mean",
        y="experiment_id",
        color="target_transform",
        orientation="h",
        error_x="cv_mae_std",
        labels={
            "cv_mae_mean": "5-Fold CV Mean MAE (INR) — Lower is Better",
            "experiment_id": "Experiment ID",
            "target_transform": "Target Formulation",
        },
        color_discrete_map={"log1p": PALETTE_PRIMARY, "raw": PALETTE_AMBER},
        hover_data={
            "model_family": True,
            "preprocessing_mode": True,
            "cv_rmse_mean": ":,.0f",
            "cv_r2_mean": ":.4f",
            "cv_mdape_mean": ":.2f",
        },
    )
    return _apply_editorial_layout(
        fig,
        title=f"Top {top_n} Phase 06 Experiments by 5-Fold Training CV MAE (train.csv Only)",
        height=500,
    )


def build_phase07_validation_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Interactive grouped comparison of Phase 07 candidates vs Phase 06 benchmark."""
    ordered = comp_df.sort_values("val_mae", ascending=True)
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
                y=ordered["val_mae"],
                marker_color=colors,
                text=[f"₹{v:,.0f}" for v in ordered["val_mae"]],
                textposition="outside",
                customdata=ordered[["model_family", "val_mdape", "val_r2", "selection_status"]],
                hovertemplate=(
                    "<b>%{x}</b> (%{customdata[0]})<br>"
                    "Validation MAE: ₹%{y:,.2f}<br>"
                    "Validation MdAPE: %{customdata[1]:.2f}%<br>"
                    "Validation R²: %{customdata[2]:.4f}<br>"
                    "Status: %{customdata[3]}<extra></extra>"
                ),
            )
        ]
    )
    max_mae = float(ordered["val_mae"].max()) if not ordered.empty else 110_000.0
    fig.update_yaxes(title_text="Validation Holdout MAE (INR)", range=[0, max_mae * 1.16])
    fig.update_xaxes(title_text="Candidate Experiment")
    return _apply_editorial_layout(
        fig,
        title=(
            "Validation Holdout MAE: Locked P07-TUNED-XGB-T012 vs. Phase 06 Benchmark & Challengers"
        ),
        height=410,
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


def build_age_curve_chart(age_df: pd.DataFrame, *, view_mode: str) -> go.Figure:
    """Cross-sectional age-price curve showing genuine bootstrap 95% CIs vs quantiles."""
    if view_mode == "Model-Estimated Fixed Spec":
        sub = age_df.loc[age_df["analysis_level"] == "model_estimated_pdp_age"].sort_values(
            "vehicle_age_numeric"
        )
        title = "Model-Estimated Price Variation Across Reference Ages (Bootstrap 95% CI of Median)"
    else:
        sub = age_df.loc[age_df["analysis_level"] == "observed_exact_age"].sort_values(
            "vehicle_age_numeric"
        )
        sub = sub.loc[sub["n_cars"] >= 15]
        title = "Observed Cross-Sectional Median Selling Price by Vehicle Age (n >= 15)"

    fig = go.Figure()
    # Shaded Q25-Q75 band when available (prediction distribution quartiles)
    if sub["q25_price_inr"].notna().all() and sub["q75_price_inr"].notna().all():
        fig.add_trace(
            go.Scatter(
                x=list(sub["vehicle_age_numeric"]) + list(sub["vehicle_age_numeric"])[::-1],
                y=list(sub["q75_price_inr"]) + list(sub["q25_price_inr"])[::-1],
                fill="toself",
                fillcolor="rgba(29, 78, 216, 0.10)",
                line={"color": "rgba(255,255,255,0)"},
                name="25th–75th Quartile Band",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=sub["vehicle_age_numeric"],
            y=sub["median_price_inr"],
            mode="lines+markers",
            name="Median Selling Price (INR)",
            line={"color": PALETTE_PRIMARY, "width": 3},
            marker={"size": 7},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": sub["median_ci95_high_inr"] - sub["median_price_inr"],
                "arrayminus": sub["median_price_inr"] - sub["median_ci95_low_inr"],
                "color": PALETTE_TEAL,
                "thickness": 1.4,
            },
            hovertemplate=("Age: %{x:.0f} yrs<br>Median: ₹%{y:,.0f}<extra></extra>"),
        )
    )
    fig.update_xaxes(title_text="Vehicle Age (Years)")
    fig.update_yaxes(title_text="Selling Price (INR)", rangemode="tozero")
    return _apply_editorial_layout(fig, title=title, height=400)


def build_brand_resale_chart(brand_df: pd.DataFrame) -> go.Figure:
    """Matched-specification vs observed median price comparison across qualified brands."""
    qualified = brand_df.loc[brand_df["comparison_mode"] == "matched_spec_valid_model"].sort_values(
        "adjusted_counterfactual_median_inr", ascending=True
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=qualified["brand"],
            x=qualified["observed_median_price_inr"],
            name="Observed Brand Median (Unadjusted)",
            orientation="h",
            marker_color="#CBD5E1",
            hovertemplate="<b>%{y}</b><br>Observed Median: ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=qualified["brand"],
            x=qualified["adjusted_counterfactual_median_inr"],
            name="Matched-Spec Model Estimate (Non-Causal)",
            orientation="h",
            marker_color=PALETTE_PRIMARY,
            hovertemplate="<b>%{y}</b><br>Matched-Spec Estimate: ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Median Price (INR)")
    return _apply_editorial_layout(
        fig,
        title="Observed vs. Matched-Spec Brand Price Comparison (11 Qualified Mainstream Brands)",
        height=440,
    )
