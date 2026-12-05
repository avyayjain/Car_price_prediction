"""Chapter 10 — Live Used-Car Price Prediction Demo."""

from __future__ import annotations

from app.components.metric_cards import render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.prediction_form import render_live_prediction_section
from app.components.presentation_header import render_chapter_header
from cardekho.currency import EXCHANGE_RATE_DISCLOSURE


def render() -> None:
    """Render Chapter 10."""
    render_chapter_header(
        get_chapter_meta(10),
        "Interactive single-vehicle inference powered by the frozen P07-TUNED-XGB-T012 pipeline "
        "(config_a_baseline + log1p target transformation), with dependent Brand-Model selection, "
        "real-time validation, and EUR presentation conversion.",
    )

    render_live_prediction_section()

    render_takeaway(
        "Live valuation passes the exact 11 raw approved predictors directly into the verified "
        "final_model.joblib pipeline, executing inference in native model space and converting the "
        f"point estimate once to EUR at the presentation boundary ({EXCHANGE_RATE_DISCLOSURE}).",
        source_ref="Phase 07 & Phase 09 · models/final_model.joblib, src/cardekho/app_validation.py & src/cardekho/currency.py",
    )
