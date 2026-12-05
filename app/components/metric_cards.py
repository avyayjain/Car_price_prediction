"""Restrained KPI metric strips and editorial takeaway/caution callout components."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class MetricCardSpec:
    """Single KPI metric card with explicit evaluation scope labeling."""

    label: str
    value: str
    scope: str  # e.g. "Test", "Validation", "5-Fold CV", "Dataset", "OOF + Val"
    note: str = ""


_SCOPE_CLASS_MAP = {
    "test": "scope-test",
    "validation": "scope-val",
    "cv": "scope-cv",
    "5-fold cv": "scope-cv",
    "train cv": "scope-cv",
    "dataset": "scope-data",
    "non-test": "scope-data",
    "oof + val": "scope-data",
}


def render_metric_strip(cards: Sequence[MetricCardSpec]) -> None:
    """Render a responsive horizontal row of KPI cards with explicit metric-scope tags."""
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards, strict=True):
        scope_css = _SCOPE_CLASS_MAP.get(card.scope.strip().lower(), "scope-data")
        note_html = f"<div class='kpi-note'>{html.escape(card.note)}</div>" if card.note else ""
        with col:
            st.markdown(
                "<div class='kpi-card'>"
                f"<span class='kpi-scope-badge {scope_css}'>{html.escape(card.scope)}</span>"
                f"<div class='kpi-label'>{html.escape(card.label)}</div>"
                f"<div class='kpi-value'>{html.escape(card.value)}</div>"
                f"{note_html}"
                "</div>",
                unsafe_allow_html=True,
            )


def render_takeaway(text: str, *, source_ref: str) -> None:
    """Render a consistent end-of-chapter key takeaway and source provenance block."""
    st.markdown(
        "<div class='takeaway-box'>"
        "<div class='takeaway-title'>Key Takeaway</div>"
        "<div style='color:#0F172A; font-size:0.97rem; line-height:1.58;'>"
        f"{html.escape(text)}</div>"
        f"<div style='color:#64748B; font-size:0.80rem; margin-top:0.55rem;'>"
        f"<strong>Source Reference:</strong> {html.escape(source_ref)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_caution(title: str, body: str) -> None:
    """Render a prominent amber methodological boundary or caveat callout."""
    st.markdown(
        "<div class='caution-box'>"
        f"<strong>{html.escape(title)}:</strong> {html.escape(body)}"
        "</div>",
        unsafe_allow_html=True,
    )
