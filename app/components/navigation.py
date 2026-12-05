"""Presentation and Explore navigation state machine and UI controls."""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

import streamlit as st


@dataclass(frozen=True)
class ChapterMeta:
    """Metadata for a single presentation chapter or the landing view."""

    index: int
    slug: str
    short_label: str
    title: str
    phase_ref: str
    summary: str


CHAPTERS: tuple[ChapterMeta, ...] = (
    ChapterMeta(
        index=0,
        slug="home",
        short_label="Home",
        title="CarDekho Used-Car Price Intelligence",
        phase_ref="Project Overview (Phases 00-09)",
        summary="Executive overview, key project metrics, and presentation roadmap.",
    ),
    ChapterMeta(
        index=1,
        slug="01_business_problem",
        short_label="01 · Business Problem",
        title="The Business Problem & Objectives",
        phase_ref="Phase 01 · Business Understanding",
        summary=(
            "Valuation inconsistency, stakeholders, prediction vs. market-intelligence "
            "goals, and hypotheses."
        ),
    ),
    ChapterMeta(
        index=2,
        slug="02_understanding_data",
        short_label="02 · Dataset & EDA",
        title="Understanding the CarDekho Dataset",
        phase_ref="Phase 01-02 · Schema & Exploratory Analysis",
        summary=(
            "15,411 listings, 14 raw columns, skewed pricing (displayed in EUR), and seven audited "
            "data-quality issues."
        ),
    ),
    ChapterMeta(
        index=3,
        slug="03_data_cleaning",
        short_label="03 · Data Cleaning",
        title="Deterministic Data Cleaning & Preparation",
        phase_ref="Phase 03 · Cleaning Rules & Leakage Guard",
        summary=(
            "Audited index removal, deduplication, brand canonicalization, and deferred imputation."
        ),
    ),
    ChapterMeta(
        index=4,
        slug="04_train_val_test",
        short_label="04 · Train / Val / Test",
        title="Train, Validation and Test Governance",
        phase_ref="Phase 04 · Stratified Splitting & CV",
        summary=(
            "70/15/15 price-quantile partitioning, leakage prevention, and 5-fold CV isolation."
        ),
    ),
    ChapterMeta(
        index=5,
        slug="05_feature_engineering",
        short_label="05 · Features & Prep",
        title="Feature Engineering & Preprocessing Experiments",
        phase_ref="Phase 05 · Pipelines, Selection & PCA",
        summary=(
            "Domain engineered features, scaling, OHE grouping, univariate selection, "
            "and numeric PCA."
        ),
    ),
    ChapterMeta(
        index=6,
        slug="06_model_development",
        short_label="06 · Model Benchmark",
        title="Regression Model Development & Benchmarking",
        phase_ref="Phase 06 · 7 Model Families (33 Runs)",
        summary=(
            "Dummy to CatBoost/XGBoost comparisons, regression metrics, and log1p target findings."
        ),
    ),
    ChapterMeta(
        index=7,
        slug="07_optimisation_eval",
        short_label="07 · Tuning & Test",
        title="Hyperparameter Optimisation & Final Evaluation",
        phase_ref="Phase 07 · Optuna TPE, Lock & Single Test",
        summary=(
            "130 Optuna trials, pre-test lock, train+val refit, and single-pass test evaluation."
        ),
    ),
    ChapterMeta(
        index=8,
        slug="08_model_explainability",
        short_label="08 · Explainability",
        title="Model Explainability & Driver Attribution",
        phase_ref="Phase 08 · SHAP, Permutation & Ablation",
        summary=(
            "Log-space SHAP attributions, validation permutation shifts, and "
            "feature-group ablations."
        ),
    ),
    ChapterMeta(
        index=9,
        slug="09_market_intelligence",
        short_label="09 · Market Intelligence",
        title="Market Segmentation & Pricing Intelligence",
        phase_ref="Phase 08 · Clustering, Age, Brand & Signals",
        summary=(
            "Spec-only K=3 clusters, cross-sectional age variation, matched brand "
            "comparisons, and ±15% signals."
        ),
    ),
    ChapterMeta(
        index=10,
        slug="10_live_prediction",
        short_label="10 · Live Predictor",
        title="Live Used-Car Price Prediction Demo",
        phase_ref="Phase 09 · Frozen P07-TUNED-XGB-T012 Inference",
        summary=(
            "Interactive validated 11-predictor valuation using the frozen Phase 07 "
            "XGBoost pipeline."
        ),
    ),
    ChapterMeta(
        index=11,
        slug="11_conclusions",
        short_label="11 · Conclusions",
        title="Conclusions, Limitations & Future Research",
        phase_ref="Phase 09 · Synthesis & Governance Boundaries",
        summary="Key findings, practical deployment applications, data boundaries, and next steps.",
    ),
)

MAX_CHAPTER_INDEX = CHAPTERS[-1].index

NAV_INDEX_KEY = "nav_chapter_index"
NAV_MODE_KEY = "nav_mode"
NAV_FOCUS_KEY = "nav_focus_mode"

MODE_PRESENTATION = "Presentation"
MODE_EXPLORE = "Explore"
VALID_MODES: tuple[str, str] = (MODE_PRESENTATION, MODE_EXPLORE)


def get_chapter_meta(index: int) -> ChapterMeta:
    """Return metadata for a valid chapter index (0 = Home, 1..11 = Chapters)."""
    if index < 0 or index > MAX_CHAPTER_INDEX:
        raise ValueError(f"Chapter index must be in [0, {MAX_CHAPTER_INDEX}], got {index}.")
    return CHAPTERS[index]


def _state_get(state: MutableMapping[str, Any], key: str, default: Any = None) -> Any:
    """Safely read from any mapping or Streamlit session proxy without requiring .get()."""
    return state[key] if key in state else default


def init_navigation_state(state: MutableMapping[str, Any]) -> None:
    """Initialize presentation navigation session keys if not already present."""
    if NAV_INDEX_KEY not in state or not isinstance(state[NAV_INDEX_KEY], int):
        state[NAV_INDEX_KEY] = 0
    if state[NAV_INDEX_KEY] < 0 or state[NAV_INDEX_KEY] > MAX_CHAPTER_INDEX:
        state[NAV_INDEX_KEY] = 0
    if _state_get(state, NAV_MODE_KEY) not in VALID_MODES:
        state[NAV_MODE_KEY] = MODE_PRESENTATION
    if not isinstance(_state_get(state, NAV_FOCUS_KEY), bool):
        state[NAV_FOCUS_KEY] = False


def go_home(state: MutableMapping[str, Any]) -> int:
    """Navigate cleanly back to the Landing screen."""
    init_navigation_state(state)
    state[NAV_INDEX_KEY] = 0
    return 0


def start_presentation(state: MutableMapping[str, Any]) -> int:
    """Enter guided Presentation mode starting at Chapter 01."""
    init_navigation_state(state)
    state[NAV_MODE_KEY] = MODE_PRESENTATION
    state[NAV_INDEX_KEY] = 1
    return 1


def open_predictor(state: MutableMapping[str, Any]) -> int:
    """Jump directly to Chapter 10 (Live Price Prediction) without altering mode history."""
    init_navigation_state(state)
    state[NAV_INDEX_KEY] = 10
    return 10


def select_chapter(state: MutableMapping[str, Any], index: int) -> int:
    """Jump directly to chapter ``index`` (clamped or validated)."""
    init_navigation_state(state)
    meta = get_chapter_meta(index)
    state[NAV_INDEX_KEY] = meta.index
    return meta.index


def next_chapter(state: MutableMapping[str, Any]) -> int:
    """Advance one chapter forward up to Chapter 11."""
    init_navigation_state(state)
    current = int(state[NAV_INDEX_KEY])
    nxt = min(MAX_CHAPTER_INDEX, current + 1)
    state[NAV_INDEX_KEY] = nxt
    return nxt


def prev_chapter(state: MutableMapping[str, Any]) -> int:
    """Step one chapter backward down to Home (0)."""
    init_navigation_state(state)
    current = int(state[NAV_INDEX_KEY])
    prv = max(0, current - 1)
    state[NAV_INDEX_KEY] = prv
    return prv


def set_navigation_mode(state: MutableMapping[str, Any], mode: str) -> str:
    """Switch between 'Presentation' and 'Explore' navigation modes."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")
    init_navigation_state(state)
    state[NAV_MODE_KEY] = mode
    return mode


def toggle_focus_mode(state: MutableMapping[str, Any], enabled: bool | None = None) -> bool:
    """Set or toggle distraction-free Presentation layout."""
    init_navigation_state(state)
    new_val = (not bool(state[NAV_FOCUS_KEY])) if enabled is None else bool(enabled)
    state[NAV_FOCUS_KEY] = new_val
    return new_val


def render_sidebar_navigation() -> None:
    """Render the clean sidebar navigation rail and Presentation/Explore controls."""
    init_navigation_state(st.session_state)
    current_idx = int(st.session_state[NAV_INDEX_KEY])
    current_mode = str(st.session_state[NAV_MODE_KEY])

    with st.sidebar:
        st.markdown("### CarDekho Story")
        st.caption("Used-Car Price Intelligence · CRISP-DM")

        chosen_mode = st.radio(
            "Navigation Mode",
            options=list(VALID_MODES),
            index=0 if current_mode == MODE_PRESENTATION else 1,
            horizontal=True,
            key="_widget_nav_mode",
            help="Presentation guides sequentially; Explore enables direct chapter jumping.",
        )
        if chosen_mode != current_mode:
            set_navigation_mode(st.session_state, chosen_mode)

        focus_checked = st.toggle(
            "Distraction-free view",
            value=bool(st.session_state[NAV_FOCUS_KEY]),
            key="_widget_focus_mode",
            help="Hides the sidebar for cleaner screen sharing during live presentations.",
        )
        if focus_checked != bool(st.session_state[NAV_FOCUS_KEY]):
            toggle_focus_mode(st.session_state, focus_checked)

        st.divider()

        if st.session_state[NAV_MODE_KEY] == MODE_EXPLORE:
            st.markdown("**Jump to Section**")
            labels = [c.short_label for c in CHAPTERS]
            chosen_label = st.radio(
                "Chapters",
                options=labels,
                index=current_idx,
                label_visibility="collapsed",
                key="_widget_explore_chapter",
            )
            chosen_idx = labels.index(chosen_label)
            if chosen_idx != current_idx:
                select_chapter(st.session_state, chosen_idx)
                st.rerun()
        else:
            st.markdown("**Presentation Outline**")
            for chap in CHAPTERS:
                if chap.index == current_idx:
                    st.markdown(f"**▸ {chap.short_label}**")
                else:
                    if st.button(
                        chap.short_label,
                        key=f"_nav_btn_{chap.index}",
                        use_container_width=True,
                    ):
                        select_chapter(st.session_state, chap.index)
                        st.rerun()

        st.divider()
        col_home, col_pred = st.columns(2)
        with col_home:
            if st.button("Overview", use_container_width=True, key="_side_home_btn"):
                go_home(st.session_state)
                st.rerun()
        with col_pred:
            if st.button("Predictor", use_container_width=True, key="_side_pred_btn"):
                open_predictor(st.session_state)
                st.rerun()


def render_top_utility_bar() -> None:
    """Render compact top bar for focus-mode exit and quick chapter orientation."""
    init_navigation_state(st.session_state)
    current_idx = int(st.session_state[NAV_INDEX_KEY])
    is_focus = bool(st.session_state[NAV_FOCUS_KEY])

    if not is_focus and current_idx == 0:
        return

    c1, c2, c3 = st.columns([2.2, 4.6, 2.2])
    with c1:
        if current_idx > 0 and st.button("← Overview", key="_top_home_btn"):
            go_home(st.session_state)
            st.rerun()
    with c2:
        if current_idx > 0:
            chap = get_chapter_meta(current_idx)
            st.caption(
                f"{st.session_state[NAV_MODE_KEY]} Mode · Chapter {current_idx:02d} of "
                f"{MAX_CHAPTER_INDEX:02d} · {chap.short_label}"
            )
    with c3:
        if is_focus:
            if st.button("Exit Focus View", key="_exit_focus_btn", use_container_width=True):
                toggle_focus_mode(st.session_state, False)
                st.rerun()
        elif current_idx > 0 and current_idx != 10:
            if st.button("Live Predictor →", key="_top_pred_btn", use_container_width=True):
                open_predictor(st.session_state)
                st.rerun()


def render_bottom_chapter_controls() -> None:
    """Render sequential Previous / Progress / Next controls at the foot of each chapter."""
    init_navigation_state(st.session_state)
    current_idx = int(st.session_state[NAV_INDEX_KEY])
    if current_idx == 0:
        return

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)
    st.divider()

    prev_chap = CHAPTERS[current_idx - 1]
    next_chap = CHAPTERS[current_idx + 1] if current_idx < MAX_CHAPTER_INDEX else None

    col_prev, col_mid, col_next = st.columns([2.4, 3.2, 2.4])
    with col_prev:
        prev_label = "← Overview" if prev_chap.index == 0 else f"← {prev_chap.short_label}"
        if st.button(prev_label, key=f"_bottom_prev_{current_idx}", use_container_width=True):
            prev_chapter(st.session_state)
            st.rerun()

    with col_mid:
        st.markdown(
            f"<div style='text-align:center; padding-top:0.35rem; color:#64748B; "
            f"font-size:0.86rem; font-weight:600;'>"
            f"Chapter {current_idx} of {MAX_CHAPTER_INDEX}</div>",
            unsafe_allow_html=True,
        )
        st.progress(current_idx / MAX_CHAPTER_INDEX)

    with col_next:
        if next_chap is not None:
            if st.button(
                f"{next_chap.short_label} →",
                key=f"_bottom_next_{current_idx}",
                type="primary",
                use_container_width=True,
            ):
                next_chapter(st.session_state)
                st.rerun()
        else:
            if st.button(
                "Back to Overview ↺",
                key="_bottom_finish_home",
                type="primary",
                use_container_width=True,
            ):
                go_home(st.session_state)
                st.rerun()
