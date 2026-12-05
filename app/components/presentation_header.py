"""Editorial chapter header and progress strip component."""

from __future__ import annotations

import html

import streamlit as st

from app.components.navigation import (
    MAX_CHAPTER_INDEX,
    MODE_EXPLORE,
    NAV_FOCUS_KEY,
    NAV_INDEX_KEY,
    NAV_MODE_KEY,
    ChapterMeta,
    get_chapter_meta,
    init_navigation_state,
)


def render_app_header() -> None:
    """Render the persistent top CarDekho project header across Landing and all chapters."""
    init_navigation_state(st.session_state)
    current_idx = int(st.session_state[NAV_INDEX_KEY])
    current_mode = str(st.session_state[NAV_MODE_KEY])
    is_focus = bool(st.session_state[NAV_FOCUS_KEY])
    chapter = get_chapter_meta(current_idx)

    mode_class = "mode-explore" if current_mode == MODE_EXPLORE else "mode-presentation"
    scope_label = (
        "Overview"
        if current_idx == 0
        else f"Chapter {chapter.index:02d} of {MAX_CHAPTER_INDEX:02d}"
    )
    focus_badge = (
        "<span class='app-top-header-badge mode-focus'>Focus View</span>" if is_focus else ""
    )

    st.markdown(
        "<header class='app-top-header' data-testid='app-top-header' role='banner'>"
        "<div class='app-top-header-brand'>"
        "<div class='app-top-header-eyebrow'>"
        "CRISP-DM Used-Car Valuation &amp; Market Intelligence · EUR Display"
        "</div>"
        "<div class='app-top-header-title'>CarDekho Used-Car Price Intelligence</div>"
        "</div>"
        "<div class='app-top-header-meta'>"
        f"<span class='app-top-header-badge {mode_class}'>"
        f"{html.escape(current_mode)} Mode"
        "</span>"
        f"{focus_badge}"
        f"<span class='app-top-header-section'>{html.escape(scope_label)}</span>"
        "</div>"
        "</header>",
        unsafe_allow_html=True,
    )


def render_chapter_header(chapter: ChapterMeta, lead_text: str | None = None) -> None:
    """Render chapter eyebrow, progress indicator, display heading, and editorial lead."""
    eyebrow = f"CHAPTER {chapter.index:02d} OF {MAX_CHAPTER_INDEX:02d} · {chapter.phase_ref}"
    lead = lead_text or chapter.summary

    st.progress(chapter.index / MAX_CHAPTER_INDEX)
    st.markdown(
        f"<div class='chapter-eyebrow'>{html.escape(eyebrow)}</div>"
        f"<h1 class='chapter-title'>{html.escape(chapter.title)}</h1>"
        f"<p class='chapter-lead'>{html.escape(lead)}</p>",
        unsafe_allow_html=True,
    )
