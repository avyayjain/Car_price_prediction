"""Chapter 08 — Model Explainability & Driver Attribution."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_grouped_shap_chart,
    cached_report_csv,
    render_approved_figure,
)
from app.components.metric_cards import (
    MetricCardSpec,
    render_caution,
    render_metric_strip,
    render_takeaway,
)
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header
from cardekho.app_validation import format_inr


def render() -> None:
    """Render Chapter 08."""
    render_chapter_header(
        get_chapter_meta(8),
        "Opening the locked XGBoost model using precomputed log1p-space SHAP attributions, "
        "validation permutation shifts, and feature-group ablations strictly on non-test data.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Top SHAP Driver", "max_power", "OOF + Val", "0.3043 mean |SHAP| [log1p units]"
            ),
            MetricCardSpec(
                "#2 SHAP Driver", "vehicle_age", "OOF + Val", "0.2442 mean |SHAP| [log1p units]"
            ),
            MetricCardSpec(
                "Top Permutation Shift",
                "+₹2,83,792",
                "Validation",
                "max_power (+291.3% over ₹97.4K MAE)",
            ),
            MetricCardSpec(
                "Largest Ablation Loss",
                "+₹55,136",
                "Validation",
                "Dropping usage group (+56.6% MAE)",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    tab_global, tab_local, tab_perm = st.tabs(
        [
            "Global SHAP Drivers",
            "Beeswarm, Dependence & Local Cases",
            "Permutation & Feature Ablation",
        ]
    )

    with tab_global:
        try:
            shap_df = cached_report_csv("shap_global_importance.csv")
            st.plotly_chart(build_grouped_shap_chart(shap_df), use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"SHAP global importance unavailable: {exc}")

        render_approved_figure(
            "shap_summary_bar.png",
            caption="Phase 08 (500 bg / 1,000 stratified non-test explain rows): Precomputed SHAP global bar summary in log1p space.",
        )

    with tab_local:
        c1, c2 = st.columns(2)
        with c1:
            render_approved_figure(
                "shap_summary_beeswarm.png",
                caption="Phase 08: SHAP beeswarm (log1p units). Higher max_power pushes log-price up; higher vehicle_age pushes down.",
            )
        with c2:
            render_approved_figure(
                "shap_dependence_top_features.png",
                caption="Phase 08: SHAP dependence across max_power, vehicle_age, engine, and km_driven.",
            )

        render_approved_figure(
            "shap_local_waterfall_examples.png",
            caption="Phase 08: Representative local waterfall explanations across Budget, Mid-Market, Recent, and Premium listings.",
        )

        st.markdown(
            "#### Interactive Precomputed Local Explanation Explorer (`shap_sample_values.csv`)"
        )
        try:
            samples_df = cached_report_csv("shap_sample_values.csv")
            samples_df = samples_df.copy()
            samples_df["_label"] = (
                samples_df["brand"].astype(str)
                + " "
                + samples_df["model"].astype(str)
                + " (Age "
                + samples_df["vehicle_age"].astype(str)
                + "y, "
                + samples_df["source_partition"].astype(str)
                + ") — Pred "
                + samples_df["predicted_selling_price_inr"].map(lambda v: format_inr(v, decimals=0))
            )
            chosen_idx = st.selectbox(
                "Select a precomputed non-test listing explanation",
                options=list(range(min(60, len(samples_df)))),
                format_func=lambda i: str(samples_df.iloc[i]["_label"]),
                key="_chap08_local_sample",
            )
            row = samples_df.iloc[int(chosen_idx)]
            shap_cols = [
                c
                for c in samples_df.columns
                if c.startswith("shap_") and c.endswith("_log1p") and c != "shap_sum_log1p"
            ]
            contrib = pd.DataFrame(
                [
                    {
                        "Raw Predictor": c.replace("shap_", "").replace("_log1p", ""),
                        "SHAP Contribution [log1p]": round(float(row[c]), 4),
                    }
                    for c in shap_cols
                ]
            ).sort_values("SHAP Contribution [log1p]", key=lambda s: s.abs(), ascending=False)
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Base Value (expm1)",
                format_inr(
                    float(2.718281828459045 ** float(row["log1p_base_value"]) - 1.0), decimals=0
                ),
            )
            m2.metric(
                "Model Prediction",
                format_inr(float(row["predicted_selling_price_inr"]), decimals=0),
            )
            m3.metric(
                "Actual Listing Price",
                format_inr(float(row["actual_selling_price_inr"]), decimals=0),
            )
            st.dataframe(contrib, use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Local SHAP sample table unavailable: {exc}")

    with tab_perm:
        p1, p2 = st.columns(2)
        with p1:
            render_approved_figure(
                "permutation_importance.png",
                caption="Phase 08 (Validation): Train-only clone permutation MAE increase (n_repeats=10).",
            )
            try:
                perm_df = cached_report_csv("permutation_importance.csv")
                st.dataframe(
                    perm_df[["rank", "feature", "mae_increase_mean_inr", "mae_increase_pct"]],
                    use_container_width=True,
                    hide_index=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Permutation CSV unavailable: {exc}")

        with p2:
            render_approved_figure(
                "feature_ablation_comparison.png",
                caption="Phase 08 (Validation): Retrained ablation delta when removing entire predictor groups.",
            )
            try:
                abl_df = cached_report_csv("feature_ablation_results.csv")
                st.dataframe(
                    abl_df[
                        [
                            "experiment_id",
                            "removed_group",
                            "val_mae",
                            "delta_val_mae_inr",
                            "delta_val_mae_pct",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Ablation CSV unavailable: {exc}")

    render_caution(
        "Attribution Scale, Collinearity & Non-Causality Boundaries",
        "1) SHAP values measure additive contributions in log1p(selling_price) space (multiplicative "
        "exp(SHAP) effects on INR), NOT additive rupee amounts. 2) Permutation measures error spike "
        "under column shuffling without retraining, whereas ablation retrains without a group. "
        "3) Because engine and max_power correlate strongly (r = +0.81), correlated variables share "
        "and partially mask each other's apparent importance. None of these methods proves causality.",
    )

    render_takeaway(
        "Across SHAP, permutation importance, and group ablation, powertrain capacity (max_power, "
        "engine) and ownership usage (vehicle_age, km_driven) dominate model behavior, while "
        "vehicle identity (model, brand) and transmission add crucial conditional adjustments.",
        source_ref="Phase 08 · reports/shap_explanation_report.md & reports/feature_ablation_report.md",
    )
