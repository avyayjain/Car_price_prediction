"""Main entrypoint for the CarDekho Used-Car Price Intelligence presentation app."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import streamlit as st

# Ensure repository root and src/ are importable regardless of working directory
_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.chapters import (  # noqa: E402
    ch01_business_problem,
    ch02_understanding_data,
    ch03_data_cleaning,
    ch04_train_val_test,
    ch05_feature_engineering,
    ch06_model_development,
    ch07_optimisation_and_evaluation,
    ch08_model_explainability,
    ch09_market_intelligence,
    ch10_live_price_prediction,
    ch11_conclusions,
    landing,
)
from app.components.footers import render_footer  # noqa: E402
from app.components.navigation import (  # noqa: E402
    NAV_FOCUS_KEY,
    NAV_INDEX_KEY,
    init_navigation_state,
    render_bottom_chapter_controls,
    render_sidebar_navigation,
    render_top_utility_bar,
)
from app.components.presentation_header import render_app_header  # noqa: E402

CHAPTER_RENDERERS: dict[int, Callable[[], None]] = {
    0: landing.render_landing,
    1: ch01_business_problem.render,
    2: ch02_understanding_data.render,
    3: ch03_data_cleaning.render,
    4: ch04_train_val_test.render,
    5: ch05_feature_engineering.render,
    6: ch06_model_development.render,
    7: ch07_optimisation_and_evaluation.render,
    8: ch08_model_explainability.render,
    9: ch09_market_intelligence.render,
    10: ch10_live_price_prediction.render,
    11: ch11_conclusions.render,
}


def _load_theme_css() -> None:
    """Inject editorial CSS stylesheet."""
    css_path = _APP_DIR / "styles" / "theme.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _sync_query_params() -> None:
    """Apply ?chapter=N on cold load and mirror current chapter index back to query_params."""
    if "_qp_initialized" not in st.session_state:
        st.session_state["_qp_initialized"] = True
        raw_chap = st.query_params.get("chapter")
        if raw_chap is not None:
            try:
                parsed = int(str(raw_chap))
                if 0 <= parsed <= 11:
                    st.session_state[NAV_INDEX_KEY] = parsed
            except ValueError:
                pass
    current = str(int(st.session_state[NAV_INDEX_KEY]))
    if st.query_params.get("chapter") != current:
        st.query_params["chapter"] = current


def main() -> None:
    """Configure page, resolve navigation state, render active chapter, and attach footer."""
    st.set_page_config(
        page_title="CarDekho Used-Car Price Intelligence",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_navigation_state(st.session_state)
    _sync_query_params()
    _load_theme_css()
    render_sidebar_navigation()
    if st.session_state.get(NAV_FOCUS_KEY, False):
        st.markdown(
            "<style>[data-testid='stSidebar']{display:none !important;}</style>",
            unsafe_allow_html=True,
        )
    render_app_header()
    render_top_utility_bar()

    active_index = int(st.session_state[NAV_INDEX_KEY])
    renderer = CHAPTER_RENDERERS.get(active_index, landing.render_landing)
    renderer()

    render_bottom_chapter_controls()
    render_footer()


if __name__ == "__main__":
    main()
