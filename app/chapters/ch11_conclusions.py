"""Chapter 11 — Conclusions, Limitations & Future Research."""

from __future__ import annotations

import streamlit as st

from app.components.metric_cards import (
    MetricCardSpec,
    render_caution,
    render_metric_strip,
    render_takeaway,
)
from app.components.navigation import get_chapter_meta, open_predictor
from app.components.presentation_header import render_chapter_header
from cardekho.currency import (
    EXCHANGE_RATE_DISCLOSURE,
    INDIAN_MARKET_ORIGIN_NOTE,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)


def render() -> None:
    """Render Chapter 11."""
    render_chapter_header(
        get_chapter_meta(11),
        "Synthesizing empirical findings, business applications, strict methodological boundaries, "
        "and high-impact data extensions for future production iterations.",
    )

    c0_eur = format_inr_as_eur_compact(500_000)
    c2_eur = format_inr_as_eur_compact(950_000)
    c1_eur = format_inr_as_eur_compact(1_750_000)

    render_metric_strip(
        [
            MetricCardSpec(
                "Final Champion",
                "P07-TUNED-XGB-T012",
                "Test",
                "XGBoost + config_a_baseline + log1p",
            ),
            MetricCardSpec(
                "Single-Use Test MAE",
                format_inr_as_eur(90_195.75, decimals=2),
                "Test",
                "9.54% MdAPE · R² 0.9493",
            ),
            MetricCardSpec(
                "Top Feature Trio",
                "Power · Age · Engine",
                "OOF + Val",
                "Confirmed across SHAP, Perm & Ablation",
            ),
            MetricCardSpec(
                "Market Clusters",
                "3 Segments",
                "Non-Test",
                f"{c0_eur} · {c2_eur} · {c1_eur} post-hoc medians",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Key Findings Across the Lifecycle")
        st.markdown(
            """
            - **Target Transformation (`log1p`):** Compressing the right-skewed `selling_price`
              distribution stabilized error across mass-market vehicles and guaranteed strictly
              positive forecasts (`0` negative predictions across CV, Validation, and Test).
            - **Simplicity Over Redundant Complexity:** Baseline `config_a_baseline` (11 raw predictors
              + OHE = 167 features) outperformed engineered ratios, aggressive variance filtering, and
              numeric PCA for gradient-boosted trees.
            - **Dominant Value Drivers:** Engine output (`max_power`), ownership age (`vehicle_age`),
              and displacement (`engine`) consistently anchored global SHAP and permutation rankings,
              complemented by `km_driven`, `transmission_type`, `model`, and `brand`.
            - **Market Segmentation & Signals:** Spec-only clustering identified three intuitive tiers,
              and `70.11%` of non-test listings priced within `±15%` of out-of-sample model expectations.
            """
        )

    with c2:
        st.markdown("### Practical Business Applications")
        st.markdown(
            """
            - **Buyer & Seller Price Screening:** Compare dealer or private asking quotes against
              specification-based EUR model estimates and the empirical `±15%` reference band before
              negotiating.
            - **Inventory Desk Triage:** Route incoming used-car listings automatically into
              *Budget Manual Petrol*, *Mainstream Diesel Utility*, or *Premium Luxury Automatic*
              procurement workflows using the Phase 08 `K=3` spec taxonomy.
            - **Risk-Aware Valuation Review:** Pair age-cohort MdAPE benchmarks (`6.97%` for `0–2`
              yr cars vs. `16.47%` for `11+` yr cars) with physical inspection checklists before
              underwriting or bidding on older vehicles.
            """
        )

    st.markdown("### Explicit Currency, Data & Methodological Limitations")
    render_caution(
        "Mandatory Scope, Currency & Interpretive Boundaries",
        f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE} All stakeholders must also "
        "recognize eight concrete limitations present in this dataset and model:",
    )
    lim_col1, lim_col2 = st.columns(2)
    with lim_col1:
        st.markdown(
            """
            1. **No city-level or regional data:** Indian used-car demand varies widely across metro vs. tier-2/3 cities.
            2. **No verified physical vehicle condition:** Body dents, paintwork, tyre wear, and interior condition are absent.
            3. **No accident or insurance claim history:** Major structural repairs strongly reduce resale price.
            4. **No service or maintenance history:** Authorized-service records and ownership count are missing.
            """
        )
    with lim_col2:
        st.markdown(
            """
            5. **No original ex-showroom purchase price:** True percentage retention from new MSRP cannot be measured.
            6. **No repeated observations of the same vehicles:** Cross-sectional listings lack VIN-level longitudinal tracking.
            7. **No proof of causal depreciation or brand premiums:** Observed age and brand differences remain conditional associations.
            8. **No independently verified market transaction price:** Listings record advertised asking prices (`selling_price`), not negotiated sale prices.
            """
        )

    st.markdown("### Future Research & Production Roadmap")
    st.markdown(
        """
        - **Richer Listing Telemetry:** Capture city/RTO state, trim variant edition, verified inspection grades, ownership count, and listing timestamps.
        - **Conformal / Quantile Prediction Intervals:** Calibrate distribution-free prediction intervals per price tier and age cohort (`Q4 Premium` vs `Q1 Budget`) rather than single point estimates.
        - **Longitudinal VIN Tracking & Drift Monitoring:** Track repeat listings over time to estimate genuine depreciation trajectories and trigger scheduled retraining on fresh market snapshots.
        """
    )

    if st.button(
        "Launch Live Price Predictor (Chapter 10) →", type="primary", key="_conc_open_pred"
    ):
        open_predictor(st.session_state)
        st.rerun()

    render_takeaway(
        "Combining strict split governance, interpretable non-linear gradient boosting, transparent "
        "ECB EUR presentation conversion, and candid limitation reporting produces a credible "
        "decision-support tool ready for academic defense, technical review, and disciplined buyer/dealer exploration.",
        source_ref="Phases 00–09 · docs/PROJECT_STATUS.md & reports/phase08_business_intelligence_report.md",
    )
