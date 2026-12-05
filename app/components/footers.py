"""Consistent academic project footer component with ECB currency disclosure."""

from __future__ import annotations

import html

import streamlit as st

from cardekho.currency import EXCHANGE_RATE_DISCLOSURE, INDIAN_MARKET_ORIGIN_NOTE


def render_footer() -> None:
    """Render the standard presentation footer with methodology, FX disclosure, and caveats."""
    st.markdown(
        f"""
        <div class='app-footer'>
            <strong>CarDekho Used-Car Price Intelligence</strong> · Final Model:
            <code>P07-TUNED-XGB-T012</code> (<code>XGBRegressor</code> ·
            <code>config_a_baseline</code> · <code>log1p</code> target transform,
            trained on 12,957 train+validation listings) · Strict holdout isolation:
            <code>test.csv</code> evaluated once in Phase 07 and never loaded by this app.<br/>
            <span><strong>Currency Disclosure:</strong> {html.escape(EXCHANGE_RATE_DISCLOSURE)}
            {html.escape(INDIAN_MARKET_ORIGIN_NOTE)}</span><br/>
            <span>Limitations: Estimates reflect historical CarDekho advertised prices
            without city/state location, physical inspection condition, accident claims, or
            service records.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
