"""Chapter 01 — The Business Problem & Objectives."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.metric_cards import MetricCardSpec, render_metric_strip, render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header
from cardekho.currency import EXCHANGE_RATE_DISCLOSURE, format_inr_as_eur, format_inr_as_eur_compact


def render() -> None:
    """Render Chapter 01."""
    render_chapter_header(
        get_chapter_meta(1),
        "Framing why manual used-car valuation breaks down in a multi-tier market, "
        "distinguishing predictive modeling from secondary market-intelligence analytics.",
    )

    min_eur = format_inr_as_eur(40_000, decimals=0)
    max_eur = format_inr_as_eur_compact(39_500_000)
    q1_eur = format_inr_as_eur_compact(380_000)
    q3_eur = format_inr_as_eur_compact(820_000)

    render_metric_strip(
        [
            MetricCardSpec(
                "Observed Price Span",
                f"{min_eur} – {max_eur}",
                "Dataset",
                "987x range across segments (EUR display)",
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
            f"""
            1. **Extreme Right-Skew & Segment Heterogeneity:** Mass-market hatchbacks cluster around
               `{q1_eur}–{q3_eur}`, whereas diesel SUVs and luxury imports push the tail to `{max_eur}`.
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
                    "Project Output": "Live EUR price estimate + ±15% deviation signal",
                },
                {
                    "Stakeholder": "Dealers & Marketplaces",
                    "Core Need": "Benchmark inventory acquisition and spot segment anomalies quickly.",
                    "Project Output": "Spec-based K=3 clusters & brand/age EUR profiles",
                },
                {
                    "Stakeholder": "Data & Risk Reviewers",
                    "Core Need": "Auditable error transparency without leakage or causal overclaiming.",
                    "Project Output": "Split lock, CV/Val/Test EUR metrics, SHAP & caveats",
                },
            ]
        )
        st.dataframe(stakeholders, use_container_width=True, hide_index=True)

    st.markdown("### Primary Objective vs. Secondary Market Intelligence")
    obj1, obj2 = st.columns(2)
    with obj1:
        st.info(
            "**Primary Predictive Objective (`selling_price` -> Displayed in EUR):**\n\n"
            "Predict listed used-car selling prices accurately on unseen vehicles from 11 pre-listing "
            "predictors (`brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, "
            "`transmission_type`, `mileage`, `engine`, `max_power`, `seats`). Internal predictions remain "
            f"in the dataset's native INR scale and are converted to EUR for presentation ({EXCHANGE_RATE_DISCLOSURE})."
        )
    with obj2:
        st.success(
            "**Secondary Market-Intelligence Objectives (Non-Causal):**\n\n"
            "1. **Age & Brand Resale Analytics:** Quantify cross-sectional age-price patterns and "
            "matched-spec brand comparisons in EUR.\n"
            "2. **Pricing Intelligence:** Compare asking prices against out-of-sample model estimates "
            "using a transparent `±15%` reference band."
        )

    st.markdown("### Research Questions & Hypotheses Tested")
    rq_df = pd.DataFrame(
        [
            {
                "ID": "RQ1 / H1",
                "Focus": "Target Formulation",
                "Question & Hypothesis": "Does modeling log1p(selling_price) outperform raw linear pricing by reducing luxury outlier distortion?",
            },
            {
                "ID": "RQ2 / H2",
                "Focus": "Model Family",
                "Question & Hypothesis": "Do the Top 4 non-linear families (XGBoost, SVR RBF, Random Forest, CatBoost) beat linear, dummy, and single-tree baselines?",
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
        "Separating supervised price prediction—ultimately comparing four leading non-linear model families "
        "(XGBoost, SVR RBF, Random Forest, and CatBoost)—from secondary market intelligence keeps modeling "
        "disciplined while delivering transparent EUR decision support.",
        source_ref="Phase 01 · docs/RESEARCH_QUESTIONS_AND_HYPOTHESES.md & reports/dataset_suitability_report.md",
    )
