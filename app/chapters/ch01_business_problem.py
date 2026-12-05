"""Chapter 01 — The Business Problem & Objectives."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.metric_cards import MetricCardSpec, render_metric_strip, render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header


def render() -> None:
    """Render Chapter 01."""
    render_chapter_header(
        get_chapter_meta(1),
        "Framing why manual used-car valuation breaks down in India's multi-tier market, "
        "distinguishing predictive modeling from secondary market-intelligence analytics.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Observed Price Span", "₹40K – ₹3.95Cr", "Dataset", "987x range across segments"
            ),
            MetricCardSpec(
                "Core Objectives", "1 + 2", "Dataset", "1 Primary Prediction + 2 BI Goals"
            ),
            MetricCardSpec("Research Questions", "6", "Dataset", "RQ1–RQ6 mapped to CRISP-DM"),
            MetricCardSpec("Testable Hypotheses", "6", "Dataset", "H1–H6 empirically verified"),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Why Used-Car Prices Vary & Manual Valuation Fails")
        st.markdown(
            """
            1. **Extreme Right-Skew & Segment Heterogeneity:** Mass-market hatchbacks cluster around
               `₹3.8L–₹8.2L`, whereas diesel SUVs and European luxury cars push the tail to `₹3.95 Cr`.
            2. **Non-Linear Depreciation & Usage Interaction:** A 3-year-old vehicle loses value faster
               in early ownership years than a 10-year-old car, while high odometer usage affects
               budget petrol hatchbacks differently from highway-oriented diesel SUVs.
            3. **Confounded Specifications:** Brand prestige (`BMW`, `Mercedes-Benz`), higher engine
               displacement, elevated `max_power`, and `Automatic` transmissions co-occur strongly—causing
               rule-of-thumb appraisals to double-count or misattribute resale drivers.
            """
        )

    with c2:
        st.markdown("### Stakeholder Perspectives")
        stakeholders = pd.DataFrame(
            [
                {
                    "Stakeholder": "Private Buyers",
                    "Core Need": "Check whether an advertised asking price is realistic before inspection.",
                    "Project Output": "Live price estimate + ±15% deviation signal",
                },
                {
                    "Stakeholder": "Dealers & Marketplaces",
                    "Core Need": "Benchmark inventory acquisition and spot segment anomalies quickly.",
                    "Project Output": "Spec-based K=3 clusters & brand/age profiles",
                },
                {
                    "Stakeholder": "Data & Risk Reviewers",
                    "Core Need": "Auditable error transparency without leakage or causal overclaiming.",
                    "Project Output": "Split lock, CV/Val/Test metrics, SHAP & caveats",
                },
            ]
        )
        st.dataframe(stakeholders, use_container_width=True, hide_index=True)

    st.markdown("### Primary Objective vs. Secondary Market Intelligence")
    obj1, obj2 = st.columns(2)
    with obj1:
        st.info(
            "**Primary Predictive Objective (`selling_price` in INR):**\n\n"
            "Predict listed used-car selling prices accurately on unseen vehicles from 11 pre-listing "
            "predictors (`brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, "
            "`transmission_type`, `mileage`, `engine`, `max_power`, `seats`) evaluated in INR."
        )
    with obj2:
        st.success(
            "**Secondary Market-Intelligence Objectives (Non-Causal):**\n\n"
            "1. **Age & Brand Resale Analytics:** Quantify cross-sectional age-price patterns and "
            "matched-spec brand comparisons.\n"
            "2. **Pricing Intelligence:** Compare asking prices against out-of-sample model estimates "
            "using a transparent `±15%` reference band."
        )

    st.markdown("### Research Questions & Hypotheses Tested")
    rq_df = pd.DataFrame(
        [
            {
                "ID": "RQ1 / H1",
                "Focus": "Target Formulation",
                "Question & Hypothesis": "Does modeling log1p(selling_price) outperform raw INR by reducing luxury outlier distortion?",
            },
            {
                "ID": "RQ2 / H2",
                "Focus": "Model Family",
                "Question & Hypothesis": "Do gradient-boosted trees (XGBoost, CatBoost) beat linear, SVR, and single-tree baselines?",
            },
            {
                "ID": "RQ3 / H3",
                "Focus": "Age Patterns",
                "Question & Hypothesis": "Does cross-sectional selling price show steep early decline and non-linear retention across segments?",
            },
            {
                "ID": "RQ4 / H4",
                "Focus": "Brand Equity",
                "Question & Hypothesis": "Does brand retain predictive contribution after matching mechanical specs and usage?",
            },
            {
                "ID": "RQ5 / H5",
                "Focus": "Feature Drivers",
                "Question & Hypothesis": "Do max_power, vehicle_age, engine, and transmission outrank seats/seller_type; does PCA help or hurt?",
            },
            {
                "ID": "RQ6 / H6",
                "Focus": "Pricing Signals",
                "Question & Hypothesis": "Can residual-anchored bands (±15%) flag below/above-reference listings for buyer inspection?",
            },
        ]
    )
    st.dataframe(rq_df, use_container_width=True, hide_index=True)

    render_takeaway(
        "Separating the supervised INR price-prediction goal from the two secondary analytical "
        "objectives keeps modeling disciplined while delivering transparent decision support across "
        "both individual vehicles and market segments.",
        source_ref="Phase 01 · docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md & reports/dataset_suitability_report.md",
    )
