"""Chapter 06 — Regression Model Development & Benchmarking."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_cv_benchmark_chart,
    cached_report_csv,
    render_approved_figure,
)
from app.components.metric_cards import MetricCardSpec, render_metric_strip, render_takeaway
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header


def render() -> None:
    """Render Chapter 06."""
    render_chapter_header(
        get_chapter_meta(6),
        "Benchmarking seven distinct regression model families across 33 controlled experiments "
        "(raw INR vs. log1p target) using 5-fold CV inside train.csv and holdout checks on validation.csv.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Dummy Median Baseline",
                "₹4,00,524",
                "5-Fold CV",
                "MAE benchmark to beat (MdAPE 37.2%)",
            ),
            MetricCardSpec(
                "LinearRegression (Raw)",
                "377 neg preds",
                "5-Fold CV",
                "Min pred -₹25.4L; MAE ₹1,79,123",
            ),
            MetricCardSpec(
                "Top Phase 06 CV MAE", "₹98,889", "5-Fold CV", "XGB-RARE-LOG1P vs XGB-BASE ₹98,999"
            ),
            MetricCardSpec(
                "Provisional Champion",
                "₹1,00,071",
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
            """
            - **Why Not 'Accuracy'?:** Selling price is continuous in INR (`₹40,000` to `₹3.95 Cr`), so exact
              string-match accuracy is meaningless. We evaluate magnitude error (**MAE**, **RMSE**),
              percentage median error (**MdAPE**), and explained variance (**R²**):
              - **MAE (`Mean Absolute Error`):** Average rupee error across listings (robust, intuitive).
              - **RMSE (`Root Mean Squared Error`):** Heavily penalizes rare large misses on luxury cars.
              - **MdAPE (`Median Absolute Percentage Error`):** Typical relative percentage miss independent of tail scale.
              - **R² (`Coefficient of Determination`):** Share of target variance explained vs. mean baseline.
            - **Why `DummyRegressor` Matters:** Confirms genuine predictive signal (`MAE ₹4,00,524 -> ₹98,999`, ~75% error drop).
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
                "Best CV MAE (INR)": "₹4,00,524",
                "Role": "Non-informative reference floor",
            },
            {
                "Family": "LinearRegression",
                "Best CV Experiment": "P06-07-LINEAR-CLIPSTD-LOG1P",
                "Best CV MAE (INR)": "₹1,13,277",
                "Role": "Interpretable additive baseline (raw produced 377 negative preds)",
            },
            {
                "Family": "DecisionTreeRegressor",
                "Best CV Experiment": "P06-16-DT-BASE-RAW",
                "Best CV MAE (INR)": "₹1,22,346",
                "Role": "Single high-variance non-linear tree",
            },
            {
                "Family": "SVR (RBF)",
                "Best CV Experiment": "P06-14-SVR-ROBUST-LOG1P",
                "Best CV MAE (INR)": "₹99,010",
                "Role": "Margin kernel model (required log1p + scaling)",
            },
            {
                "Family": "RandomForestRegressor",
                "Best CV Experiment": "P06-20-RF-BASE-LOG1P",
                "Best CV MAE (INR)": "₹1,03,377",
                "Role": "Bagged variance-reducing tree ensemble",
            },
            {
                "Family": "CatBoostRegressor",
                "Best CV Experiment": "P06-31-CAT-NATIVE-LOG1P",
                "Best CV MAE (INR)": "₹1,05,582",
                "Role": "Ordered target-statistics boosting (OHE + native modes)",
            },
            {
                "Family": "XGBRegressor",
                "Best CV Experiment": "P06-26-XGB-RARE-LOG1P",
                "Best CV MAE (INR)": "₹98,889",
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
                "Phase 06 Diagnostic Plots",
            ]
        )
        with tab_val:
            st.caption(
                "Evaluation Scope: Shortlisted candidates trained on train.csv (10,670) and scored on validation.csv (2,287)."
            )
            st.dataframe(
                val_df[
                    [
                        "experiment_id",
                        "model_family",
                        "preprocessing_mode",
                        "target_transform",
                        "cv_mae_mean",
                        "val_mae",
                        "val_rmse",
                        "val_r2",
                        "val_mdape",
                        "is_provisional_champion",
                    ]
                ].sort_values("val_mae"),
                use_container_width=True,
                hide_index=True,
            )
        with tab_cv:
            st.caption(
                "Evaluation Scope: 5-Fold Cross-Validation strictly inside train.csv (10,670 rows)."
            )
            st.dataframe(
                cv_df[
                    [
                        "cv_mae_rank",
                        "experiment_id",
                        "model_family",
                        "preprocessing_mode",
                        "target_transform",
                        "cv_mae_mean",
                        "cv_rmse_mean",
                        "cv_r2_mean",
                        "cv_mdape_mean",
                        "negative_pred_total",
                    ]
                ].sort_values("cv_mae_rank"),
                use_container_width=True,
                hide_index=True,
            )
        with tab_figs:
            f1, f2 = st.columns(2)
            with f1:
                render_approved_figure(
                    "phase06_cv_mae_comparison.png",
                    caption="Phase 06 (5-Fold Train CV): Mean MAE comparison across candidate pipelines.",
                )
            with f2:
                render_approved_figure(
                    "phase06_actual_vs_predicted.png",
                    caption="Phase 06 (Validation): Provisional champion P06-25-XGB-BASE-LOG1P actual vs. predicted INR.",
                )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Phase 06 benchmark tables unavailable: {exc}")

    render_takeaway(
        "Moving from raw targets to log1p(selling_price) transformed SVR and linear models and "
        "stabilized tree ensembles. On validation.csv, P06-25-XGB-BASE-LOG1P earned provisional "
        "champion status (val MAE ₹1,00,071.25), advancing XGBoost, CatBoost, and Random Forest to Optuna tuning.",
        source_ref="Phase 06 · reports/model_benchmark_report.md, cross_validation_results.csv & validation_model_comparison.csv",
    )
