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
        "(P07-TUNED-XGB-T012 · config_a_baseline + log1p), plus an optional Compare Top 4 Models "
        "view alongside SVR (RBF), Random Forest, and CatBoost where validated artifacts exist.",
    )

    render_live_prediction_section()

    render_takeaway(
        "Live valuation runs first through the verified final_model.joblib XGBoost pipeline so the core "
        "estimate remains instant. Expanding Compare Top 4 Models evaluates any validated benchmark pipelines "
        f"under identical schema rules without retraining, converting outputs once to EUR ({EXCHANGE_RATE_DISCLOSURE}).",
        source_ref="Phase 07 & Phase 09 · models/final_model.joblib, src/cardekho/app_data.py, src/cardekho/app_validation.py & src/cardekho/currency.py",
    )
