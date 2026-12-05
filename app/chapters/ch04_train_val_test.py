"""Chapter 04 — Train, Validation and Test Governance."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import build_split_architecture_chart
from app.components.metric_cards import (
    MetricCardSpec,
    render_caution,
    render_metric_strip,
    render_takeaway,
)
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header
from cardekho.currency import format_inr_as_eur, format_inr_as_eur_compact


def render() -> None:
    """Render Chapter 04."""
    render_chapter_header(
        get_chapter_meta(4),
        "Enforcing strict 70/15/15 price-quantile stratified partitions, zero row overlap, "
        "and fold-isolated pipeline fitting so holdout evaluation stays uncontaminated.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Training Split (70%)", "10,670", "5-Fold CV", "Model fitting, FE & Optuna CV"
            ),
            MetricCardSpec(
                "Validation Split (15%)", "2,287", "Validation", "Candidate selection & lock"
            ),
            MetricCardSpec("Test Split (15%)", "2,287", "Test", "Single Phase 07 evaluation only"),
            MetricCardSpec(
                "Overlap Across Splits", "0 rows", "Dataset", "Verified by SHA-256 & record_id"
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    st.plotly_chart(build_split_architecture_chart(), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Role of Each Partition")
        st.markdown(
            """
            1. **Training (`train.csv` — 10,670 rows, 70.0%):** Exclusive input for 5-fold CV
               (`KFold(n_splits=5, shuffle=True, random_state=42)`), preprocessing experiments,
               feature selection, and Optuna hyperparameter search.
            2. **Validation (`validation.csv` — 2,287 rows, 15.0%):** Used only after CV to benchmark
               shortlisted candidates (`Phase 06`) and lock the final model (`Phase 07`)—never
               inside Optuna objectives.
            3. **Test (`test.csv` — 2,287 rows, 15.0%):** Locked untouched throughout Phases 01–06
               and evaluated **strictly once** in Phase 07 after `model_selection_lock.json` was saved.
            """
        )

    with c2:
        st.markdown("### Partition Price Balance (`split_report.md` · EUR)")
        split_summary = pd.DataFrame(
            [
                {
                    "Partition": "train (70%)",
                    "Rows": "10,670",
                    "Median (EUR)": format_inr_as_eur(559_500, decimals=0),
                    "Mean (EUR)": format_inr_as_eur(774_594, decimals=0),
                    "Max (EUR)": format_inr_as_eur(24_200_000, decimals=0),
                },
                {
                    "Partition": "validation (15%)",
                    "Rows": "2,287",
                    "Median (EUR)": format_inr_as_eur(558_000, decimals=0),
                    "Mean (EUR)": format_inr_as_eur(782_107, decimals=0),
                    "Max (EUR)": format_inr_as_eur(39_500_000, decimals=0),
                },
                {
                    "Partition": "test (15%)",
                    "Rows": "2,287",
                    "Median (EUR)": format_inr_as_eur(556_000, decimals=0),
                    "Mean (EUR)": format_inr_as_eur(767_798, decimals=0),
                    "Max (EUR)": format_inr_as_eur(9_200_000, decimals=0),
                },
            ]
        )
        st.dataframe(split_summary, use_container_width=True, hide_index=True)
        st.caption(
            f"Note: Upper-tail validation skewness (18.92) includes the single "
            f"{format_inr_as_eur_compact(39_500_000)} Ferrari GTC4Lusso listing, explaining why RMSE "
            "is higher on validation than test (explored in Chapter 07)."
        )

    st.markdown("### Concrete Example: How Data Leakage Happens & How We Prevented It")
    l1, l2 = st.columns(2)
    with l1:
        st.error(
            "**What Leakage Looks Like (Avoided):**\n\n"
            "- Fitting `SimpleImputer` or `StandardScaler` on all 15,244 rows before splitting.\n"
            "- Leaving the 167 identical duplicate listings in the pool so one copy lands in train "
            "and its clone lands in test.\n"
            "- Tuning hyperparameters directly against `validation.csv` or inspecting `test.csv` errors."
        )
    with l2:
        st.success(
            "**How Our Pipeline Prevents Leakage:**\n\n"
            "- Deterministic domain deduplication ran **before** splitting (`Phase 03`).\n"
            "- Every imputer, scaler, quantile clipper, and OneHotEncoder is encapsulated inside an "
            "`sklearn.pipeline.Pipeline` cloned and `.fit()` exclusively inside each training slice.\n"
            "- This Streamlit app enforces `assert_non_test_path()` and never loads `test.csv`."
        )

    render_caution(
        "Test Set Governance in This Application",
        "All tables, charts, and schema bounds shown in this application originate from documented "
        "approved reports or non-test splits (`train.csv` + `validation.csv`). `test.csv` is never "
        "opened or analysed here.",
    )

    render_takeaway(
        f"Ten-bin price-quantile stratification balanced target medians "
        f"(~{format_inr_as_eur(556_000, decimals=0)}–{format_inr_as_eur(559_500, decimals=0)}) across "
        "all three partitions while fold-isolated Pipelines ensured zero information crossed split boundaries.",
        source_ref="Phase 04 · reports/split_report.md & src/cardekho/splitting.py",
    )
