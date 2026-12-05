"""Editorial chapter header and progress strip component."""

from __future__ import annotations

import html

import streamlit as st

from app.components.navigation import MAX_CHAPTER_INDEX, ChapterMeta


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
