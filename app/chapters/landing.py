"""Landing / Overview screen for the CarDekho Used-Car Price Intelligence presentation."""

from __future__ import annotations

import html

import streamlit as st

from app.components.charts import cached_integrity_status
from app.components.metric_cards import MetricCardSpec, render_caution, render_metric_strip
from app.components.navigation import (
    CHAPTERS,
    open_predictor,
    select_chapter,
    start_presentation,
)
from cardekho.currency import (
    EXCHANGE_RATE_DISCLOSURE,
    INDIAN_MARKET_ORIGIN_NOTE,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)


def render_landing() -> None:
    """Render the editorial landing view with CTAs, verified EUR stats, and chapter map."""
    integrity = cached_integrity_status()

    st.markdown(
        "<div class='hero-eyebrow'>End-to-End Machine Learning Case Study · CRISP-DM Phases 00–09</div>"
        "<h1 class='hero-title'>CarDekho Used-Car Price Intelligence</h1>"
        "<p class='hero-subtitle'>"
        "An end-to-end machine-learning project exploring what drives used-car prices and how "
        "predictive analytics can support resale decisions."
        "</p>",
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.8, 2.0, 3.2])
    with cta1:
        if st.button(
            "Start Presentation →",
            type="primary",
            use_container_width=True,
            key="_hero_start_pres",
        ):
            start_presentation(st.session_state)
            st.rerun()
    with cta2:
        if st.button(
            "Explore Price Predictor",
            use_container_width=True,
            key="_hero_open_pred",
        ):
            open_predictor(st.session_state)
            st.rerun()

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    render_metric_strip(
        [
            MetricCardSpec(
                label="Raw Marketplace Listings",
                value="15,411",
                scope="Dataset",
                note="14 raw columns · 31 canonical brands · 120 models",
            ),
            MetricCardSpec(
                label="Model Selection Funnel",
                value="7 -> Top 4",
                scope="5-Fold CV",
                note="XGBoost, SVR (RBF), Random Forest & CatBoost (33 P06 + 130 Optuna runs)",
            ),
            MetricCardSpec(
                label="Final Test MAE",
                value=format_inr_as_eur(90_195.75, decimals=2),
                scope="Test",
                note="Single-use holdout (n = 2,287) · MdAPE 9.54% · R² 0.9493",
            ),
            MetricCardSpec(
                label="Locked Inference Model",
                value="XGBoost",
                scope="Test",
                note="P07-TUNED-XGB-T012 · log1p · 0 negative predictions",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    render_caution(
        "Currency Conversion & Market-Origin Notice",
        f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE}",
    )

    left, right = st.columns([1.15, 1.0])
    with left:
        st.markdown("### Project Overview")
        min_price_eur = format_inr_as_eur(40_000, decimals=0)
        max_price_eur = format_inr_as_eur_compact(39_500_000)
        st.markdown(
            f"""
            Used-car listings in the CarDekho dataset span entry-level hatchbacks at
            **{min_price_eur}** up to exotic luxury imports at **{max_price_eur}** (displayed in
            EUR). Informal manual quotes routinely misprice vehicles because age, odometer wear,
            engine power, fuel type, transmission, and brand prestige interact non-linearly.

            This application walks step by step through the **entire lifecycle** of narrowing seven
            candidate algorithms down to four leading non-linear contenders—**XGBoost**, **SVR (RBF)**,
            **Random Forest**, and **CatBoost**—tuning the tree-ensemble shortlist with Optuna,
            locking **XGBoost (`P07-TUNED-XGB-T012`)** before a single test check, and surfacing
            SHAP explainability, market segmentation, and live Chapter 10 valuation with an optional
            Top 4 comparison view.
            """
        )

        if integrity.is_ready_for_inference:
            st.success(
                f"Artifact Integrity Verified: `{integrity.experiment_id}` "
                f"(SHA-256 `{integrity.model_sha256[:12]}...`) loaded read-only; "
                "`data/processed/test.csv` is never loaded or analysed here."
            )
        else:
            st.warning(
                "Story chapters 01–09 and 11 are ready. Live inference in Chapter 10 is unavailable "
                "until all four verified model artifacts are bootstrapped (from local `models/` or "
                "private Hugging Face via `HF_TOKEN` and `HF_REPO_ID`; see `docs/USER_GUIDE.md`)."
            )
            if integrity.errors:
                st.caption(f"Integrity diagnostic: {integrity.errors[0]}")

    with right:
        st.markdown("### What You Will Learn (11 Chapters)")
        for chap in CHAPTERS[1:]:
            st.markdown(
                "<div class='chapter-index-item'>"
                f"<div class='chapter-index-num'>Chapter {chap.index:02d} · {html.escape(chap.phase_ref)}</div>"
                f"<div class='chapter-index-name'>{html.escape(chap.title)}</div>"
                f"<div class='chapter-index-desc'>{html.escape(chap.summary)}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)
    st.markdown("#### Jump Directly to Any Chapter")
    btn_cols = st.columns(4)
    for idx, chap in enumerate(CHAPTERS[1:]):
        with btn_cols[idx % 4]:
            if st.button(
                chap.short_label,
                key=f"_landing_jump_{chap.index}",
                use_container_width=True,
            ):
                select_chapter(st.session_state, chap.index)
                st.rerun()
