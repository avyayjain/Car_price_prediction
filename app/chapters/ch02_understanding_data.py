"""Chapter 02 — Understanding the CarDekho Dataset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_brand_distribution_chart,
    cached_report_csv,
    render_approved_figure,
)
from app.components.metric_cards import MetricCardSpec, render_metric_strip, render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header


def render() -> None:
    """Render Chapter 02."""
    render_chapter_header(
        get_chapter_meta(2),
        "Inspecting the raw Kaggle CarDekho dataset before any cleaning or splitting: schema, "
        "skewed target distribution, high-cardinality brands, and seven audited anomalies.",
    )

    render_metric_strip(
        [
            MetricCardSpec("Raw Records", "15,411", "Dataset", "Verified Kaggle CSV v2"),
            MetricCardSpec(
                "Original Columns", "14", "Dataset", "12 domain + Unnamed: 0 + car_name"
            ),
            MetricCardSpec(
                "Initial Missing Cells", "0", "Dataset", "100% populated prior to cleaning"
            ),
            MetricCardSpec(
                "Median Target Price", "₹5,56,000", "Dataset", "Mean ₹7,74,971 · Skew +10.05"
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    tab_schema, tab_dist, tab_dq = st.tabs(
        ["Schema & Numerical Summary", "Target & Categorical Mix", "Audited Data-Quality Register"]
    )

    with tab_schema:
        st.markdown("#### Numeric Variable Profiles (`eda_univariate_numerical_summary.csv`)")
        try:
            num_df = cached_report_csv("tables/eda_univariate_numerical_summary.csv")
            display_cols = [
                "column",
                "count",
                "missing",
                "nunique",
                "min",
                "median",
                "mean",
                "p99",
                "max",
                "skewness",
            ]
            st.dataframe(num_df[display_cols], use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Numeric summary unavailable: {exc}")

        st.markdown("#### Categorical Predictor Overview")
        cat_desc = pd.DataFrame(
            [
                {
                    "Column": "brand",
                    "Unique (Raw)": 32,
                    "Top Category": "Maruti (32.4%), Hyundai (19.4%)",
                    "Note": "ISUZU (2) vs Isuzu (8) case split",
                },
                {
                    "Column": "model",
                    "Unique (Raw)": 120,
                    "Top Category": "i20 (906), Swift Dzire (890), Swift (781)",
                    "Note": "56 models have <30 listings",
                },
                {
                    "Column": "seller_type",
                    "Unique (Raw)": 3,
                    "Top Category": "Dealer (61.9%), Individual (37.0%)",
                    "Note": "Trustmark Dealer = 1.1% (173)",
                },
                {
                    "Column": "fuel_type",
                    "Unique (Raw)": 5,
                    "Top Category": "Petrol (49.6%), Diesel (48.1%)",
                    "Note": "CNG (301), LPG (44), Electric (4)",
                },
                {
                    "Column": "transmission_type",
                    "Unique (Raw)": 2,
                    "Top Category": "Manual (79.3%), Automatic (20.7%)",
                    "Note": "Automatic median >2x Manual",
                },
            ]
        )
        st.dataframe(cat_desc, use_container_width=True, hide_index=True)

    with tab_dist:
        col_a, col_b = st.columns(2)
        with col_a:
            render_approved_figure(
                "eda_selling_price_distribution.png",
                caption="Phase 02: Raw selling_price exhibits +10.05 skewness; exploratory log1p compresses skew to +0.57.",
            )
        with col_b:
            try:
                brand_df = cached_report_csv("tables/eda_categorical_summary_brand.csv")
                st.plotly_chart(build_brand_distribution_chart(brand_df), use_container_width=True)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Brand chart unavailable: {exc}")

        col_c, col_d = st.columns(2)
        with col_c:
            render_approved_figure(
                "eda_univariate_categorical_low_card.png",
                caption="Phase 02: Seller type, fuel type, and transmission distributions across 15,411 listings.",
            )
        with col_d:
            render_approved_figure(
                "eda_bivariate_numerical_vs_price.png",
                caption="Phase 02: Bivariate associations — max_power (r=+0.75) and vehicle_age (rho=-0.48) lead.",
            )

    with tab_dq:
        st.markdown(
            "All anomalies were audited read-only in Phase 02. **Not all anomalies were deleted**: "
            "genuine rare/older listings and review cases were preserved transparently."
        )
        try:
            dq_df = cached_report_csv("tables/eda_data_quality_summary.csv")
            st.dataframe(dq_df, use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"DQ register unavailable: {exc}")

        render_approved_figure(
            "eda_data_quality_highlights.png",
            caption="Phase 02: Visual audit of seats==0, km_driven anomalies, Electric Camry hybrids, and duplicate candidates.",
        )

    render_takeaway(
        "CarDekho listings are 100% populated prior to cleaning, yet raw skewness (+10.05 on "
        "selling_price, +28.17 on km_driven), 167 feature-duplicate candidates, and 2 invalid "
        "zero-seat records required deterministic rules before splitting.",
        source_ref="Phase 01–02 · reports/eda_findings.md & reports/data_quality_issue_register.md",
    )
