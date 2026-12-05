"""Chapter 06 — Regression Model Development & Benchmarking."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_cv_benchmark_chart,
    build_validation_shortlist_chart,
    cached_report_csv,
)
from app.components.metric_cards import MetricCardSpec, render_metric_strip, render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header
from cardekho.currency import (
    convert_inr_columns_to_eur,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)


def render() -> None:
    """Render Chapter 06."""
    render_chapter_header(
        get_chapter_meta(6),
        "Benchmarking seven distinct regression model families across 33 controlled experiments "
        "(raw vs. log1p target formulation) using 5-fold CV inside train.csv and holdout checks on "
        "validation.csv (all monetary errors displayed in EUR).",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Dummy Median Baseline",
                format_inr_as_eur(400_524, decimals=2),
                "5-Fold CV",
                "MAE benchmark to beat (MdAPE 37.2%)",
            ),
            MetricCardSpec(
                "LinearRegression (Raw)",
                "377 neg preds",
                "5-Fold CV",
                f"Min pred {format_inr_as_eur_compact(-2_540_000)}; MAE {format_inr_as_eur(179_123, decimals=0)}",
            ),
            MetricCardSpec(
                "Top Phase 06 CV MAE",
                format_inr_as_eur(98_889, decimals=2),
                "5-Fold CV",
                f"XGB-RARE-LOG1P vs XGB-BASE {format_inr_as_eur(98_999, decimals=2)}",
            ),
            MetricCardSpec(
                "Provisional Champion",
                format_inr_as_eur(100_071.25, decimals=2),
                "Validation",
                "P06-25-XGB-BASE-LOG1P (MdAPE 9.77%)",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    with st.expander(
        "Why Regression Metrics Differ From Classification Accuracy & Why log1p Matters",
        expanded=False,
    ):
        st.markdown(
            f"""
            - **Why Not 'Accuracy'?:** Selling price is continuous (`{format_inr_as_eur(40_000, decimals=0)}`
              to `{format_inr_as_eur_compact(39_500_000)}` in EUR display), so exact match accuracy is
              meaningless. We evaluate magnitude error (**MAE**, **RMSE**), percentage median error
              (**MdAPE**), and explained variance (**R²**):
              - **MAE (`Mean Absolute Error`):** Average monetary error across listings (EUR).
              - **RMSE (`Root Mean Squared Error`):** Heavily penalizes rare large misses on luxury cars (EUR).
              - **MdAPE (`Median Absolute Percentage Error`):** Typical relative percentage miss independent of tail scale.
              - **R² (`Coefficient of Determination`):** Share of target variance explained vs. mean baseline.
            - **Why `DummyRegressor` Matters:** Confirms genuine predictive signal
              (`MAE {format_inr_as_eur(400_524, decimals=0)} -> {format_inr_as_eur(98_999, decimals=0)}`, ~75% error drop).
            - **Why `log1p(selling_price)` Was Investigated:** Compresses the heavy right tail (`skew 10.05 -> 0.57`),
              prevents luxury listings from dominating training loss, and guarantees strictly positive forecasts via `expm1`
              (eliminating all 377 negative predictions produced by unscaled `LinearRegression(raw)`).
            """
        )

    st.markdown("### The Seven Model Families Evaluated")
    fam_df = pd.DataFrame(
        [
            {
                "Family": "DummyRegressor",
                "Best CV Experiment": "P06-01-DUMMY-MEDIAN-RAW",
                "Best CV MAE (EUR)": format_inr_as_eur(400_524, decimals=2),
                "Role": "Non-informative reference floor",
            },
            {
                "Family": "LinearRegression",
                "Best CV Experiment": "P06-07-LINEAR-CLIPSTD-LOG1P",
                "Best CV MAE (EUR)": format_inr_as_eur(113_277, decimals=2),
                "Role": "Interpretable additive baseline (raw produced 377 negative preds)",
            },
            {
                "Family": "DecisionTreeRegressor",
                "Best CV Experiment": "P06-16-DT-BASE-RAW",
                "Best CV MAE (EUR)": format_inr_as_eur(122_346, decimals=2),
                "Role": "Single high-variance non-linear tree",
            },
            {
                "Family": "SVR (RBF)",
                "Best CV Experiment": "P06-14-SVR-ROBUST-LOG1P",
                "Best CV MAE (EUR)": format_inr_as_eur(99_010, decimals=2),
                "Role": "Margin kernel model (required log1p + scaling)",
            },
            {
                "Family": "RandomForestRegressor",
                "Best CV Experiment": "P06-20-RF-BASE-LOG1P",
                "Best CV MAE (EUR)": format_inr_as_eur(103_377, decimals=2),
                "Role": "Bagged variance-reducing tree ensemble",
            },
            {
                "Family": "CatBoostRegressor",
                "Best CV Experiment": "P06-31-CAT-NATIVE-LOG1P",
                "Best CV MAE (EUR)": format_inr_as_eur(105_582, decimals=2),
                "Role": "Ordered target-statistics boosting (OHE + native modes)",
            },
            {
                "Family": "XGBRegressor",
                "Best CV Experiment": "P06-26-XGB-RARE-LOG1P",
                "Best CV MAE (EUR)": format_inr_as_eur(98_889, decimals=2),
                "Role": "Histogram gradient boosting; won validation selection",
            },
        ]
    )
    st.dataframe(fam_df, use_container_width=True, hide_index=True)

    try:
        cv_df = cached_report_csv("cross_validation_results.csv")
        val_df = cached_report_csv("validation_model_comparison.csv")

        st.plotly_chart(build_cv_benchmark_chart(cv_df, top_n=16), use_container_width=True)

        tab_val, tab_cv, tab_figs = st.tabs(
            [
                "Validation Shortlist (8 Candidates)",
                "Full 33-Run CV Table",
                "CV vs. Validation EUR Comparison",
            ]
        )
        with tab_val:
            st.caption(
                "Evaluation Scope: Shortlisted candidates trained on train.csv (10,670) and scored on "
                "validation.csv (2,287). MAE and RMSE converted to EUR; R² and MdAPE unchanged."
            )
            val_eur = convert_inr_columns_to_eur(
                val_df.sort_values("val_mae"),
                {
                    "cv_mae_mean": "CV MAE (EUR)",
                    "val_mae": "Val MAE (EUR)",
                    "val_rmse": "Val RMSE (EUR)",
                },
            )
            val_display = val_eur[
                [
                    "experiment_id",
                    "model_family",
                    "preprocessing_mode",
                    "target_transform",
                    "CV MAE (EUR)",
                    "Val MAE (EUR)",
                    "Val RMSE (EUR)",
                    "val_r2",
                    "val_mdape",
                    "is_provisional_champion",
                ]
            ].copy()
            for col in ("CV MAE (EUR)", "Val MAE (EUR)", "Val RMSE (EUR)"):
                val_display[col] = val_display[col].round(2)
            st.dataframe(val_display, use_container_width=True, hide_index=True)

        with tab_cv:
            st.caption(
                "Evaluation Scope: 5-Fold Cross-Validation strictly inside train.csv (10,670 rows). "
                "MAE and RMSE converted to EUR."
            )
            cv_eur = convert_inr_columns_to_eur(
                cv_df.sort_values("cv_mae_rank"),
                {
                    "cv_mae_mean": "CV MAE (EUR)",
                    "cv_rmse_mean": "CV RMSE (EUR)",
                },
            )
            cv_display = cv_eur[
                [
                    "cv_mae_rank",
                    "experiment_id",
                    "model_family",
                    "preprocessing_mode",
                    "target_transform",
                    "CV MAE (EUR)",
                    "CV RMSE (EUR)",
                    "cv_r2_mean",
                    "cv_mdape_mean",
                    "negative_pred_total",
                ]
            ].copy()
            for col in ("CV MAE (EUR)", "CV RMSE (EUR)"):
                cv_display[col] = cv_display[col].round(2)
            st.dataframe(cv_display, use_container_width=True, hide_index=True)

        with tab_figs:
            st.plotly_chart(build_validation_shortlist_chart(val_df), use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Phase 06 benchmark tables unavailable: {exc}")

    render_takeaway(
        "Moving from raw targets to log1p(selling_price) transformed SVR and linear models and "
        "stabilized tree ensembles. On validation.csv, P06-25-XGB-BASE-LOG1P earned provisional "
        f"champion status (val MAE {format_inr_as_eur(100_071.25, decimals=2)}), advancing XGBoost, "
        "CatBoost, and Random Forest to Optuna tuning.",
        source_ref="Phase 06 · reports/model_benchmark_report.md, cross_validation_results.csv & validation_model_comparison.csv",
    )
