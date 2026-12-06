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
        "Interactive single-vehicle inference powered by the frozen XGBoost final model "
        "(P07-TUNED-XGB-T012 · config_a_baseline + log1p), with an optional Compare Top 4 Models "
        "panel comparing live EUR predictions against SVR (RBF), Random Forest, and CatBoost.",
    )

    render_live_prediction_section()

    render_takeaway(
        "Live valuation runs first through the verified final_model.joblib XGBoost pipeline so the core "
        "estimate remains instant. Expanding Compare Top 4 Models evaluates SVR (RBF), Random Forest, "
        "and CatBoost via newly refitted train + validation (12,957-row) comparison pipelines — "
        "strictly separated from test.csv and from historical train.csv-only Phase 06/07 validation "
        f"metrics — converting all outputs once to EUR ({EXCHANGE_RATE_DISCLOSURE}).",
        source_ref="Phase 07 & Phase 09 · models/final_model.joblib, models/comparison/*, src/cardekho/app_data.py, src/cardekho/app_validation.py & src/cardekho/currency.py",
    )
