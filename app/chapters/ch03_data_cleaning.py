"""Chapter 03 — Deterministic Data Cleaning & Preparation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import build_cleaning_summary_chart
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
    """Render Chapter 03."""
    render_chapter_header(
        get_chapter_meta(3),
        "How pure, idempotent cleaning transformed 15,411 raw listings into 15,244 leakage-free "
        "records while deferring learned imputation strictly to downstream CV training folds.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Before Cleaning", "15,411 × 14", "Dataset", "Immutable raw CSV preserved"
            ),
            MetricCardSpec(
                "Duplicates Dropped", "167", "Dataset", "Across 162 identical domain groups"
            ),
            MetricCardSpec(
                "After Cleaning", "15,244 × 17", "Dataset", "12 domain + 5 diagnostic flags"
            ),
            MetricCardSpec("Canonical Brands", "31", "Dataset", "ISUZU merged into Isuzu (2 rows)"),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown("### Step-by-Step Cleaning Pipeline")
        steps_df = pd.DataFrame(
            [
                {
                    "Step": "1. Drop Index Artifact (DQ-01)",
                    "Action": "Removed Unnamed: 0 (non-contiguous 0–19,543 upstream ID)",
                    "Impact": "-1 column",
                },
                {
                    "Step": "2. Drop Redundant Name (DQ-07)",
                    "Action": "Verified car_name == brand + ' ' + model on 100% rows, then dropped car_name",
                    "Impact": "-1 column",
                },
                {
                    "Step": "3. Canonicalize Brands (DQ-07)",
                    "Action": "Merged 'ISUZU' (2 rows) -> 'Isuzu' while preserving BMW, MG, Mercedes-AMG",
                    "Impact": "32 -> 31 brands",
                },
                {
                    "Step": "4. Deduplicate Domain Rows (DQ-02)",
                    "Action": "Deterministic keep='first' across 12 domain columns prior to splitting",
                    "Impact": "15,411 -> 15,244 rows",
                },
                {
                    "Step": "5. Invalidate Impossible Seats (DQ-03)",
                    "Action": "Converted 2 rows with seats == 0 (Honda City, Nissan Kicks) to NaN",
                    "Impact": "2 NaNs deferred to CV",
                },
                {
                    "Step": "6. Add Audit Flags (DQ-04/05/06)",
                    "Action": "Added 5 boolean dq_flag_* indicators without deleting anomalies or altering selling_price",
                    "Impact": "+5 diagnostic-only cols",
                },
            ]
        )
        st.dataframe(steps_df, use_container_width=True, hide_index=True)

    with c2:
        st.plotly_chart(build_cleaning_summary_chart(), use_container_width=True)

    render_caution(
        "Why Missing-Value Imputation Was Deferred",
        "Replacing the 2 NaN entries in seats globally before splitting would let validation or "
        "test records influence the imputed statistic. Instead, Phase 03 left seats=NaN intact "
        "so each downstream CV training fold computes its own median independently.",
    )

    st.markdown("### Column Governance: Approved Predictors vs. Prohibited Fields")
    p_col, b_col = st.columns(2)
    with p_col:
        st.success(
            "**11 Approved Model Predictors (`DOMAIN_FEATURE_COLUMNS`):**\n\n"
            "`brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, "
            "`transmission_type`, `mileage`, `engine`, `max_power`, `seats`."
        )
    with b_col:
        st.error(
            "**Strictly Prohibited from Modeling (`StrictColumnValidator`):**\n\n"
            "`selling_price` (target), `record_id` (content hash ID), `Unnamed: 0`, `car_name`, "
            "and all five `dq_flag_*` flags—especially **`dq_flag_km_eq_selling_price`** "
            "which is target-derived (`km_driven == selling_price`)."
        )

    render_takeaway(
        f"Cleaning preserved target selling_price (median {format_inr_as_eur(559_000, decimals=0)}, "
        f"min {format_inr_as_eur(40_000, decimals=0)}, max {format_inr_as_eur_compact(39_500_000)} in EUR display) "
        "and raw odometer outliers transparently while enforcing deterministic deduplication and "
        "programmatic exclusion of all diagnostic flags.",
        source_ref="Phase 03 · reports/cleaning_report.md & src/cardekho/cleaning_rules.py",
    )
