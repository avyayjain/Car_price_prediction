"""Chapter 07 — Hyperparameter Optimisation & Final Evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_optuna_history_chart,
    build_phase07_test_diagnostic_charts,
    build_phase07_validation_chart,
    cached_integrity_status,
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
from cardekho.currency import format_inr_as_eur, format_inr_as_eur_compact


def render() -> None:
    """Render Chapter 07."""
    render_chapter_header(
        get_chapter_meta(7),
        "Running 130 Optuna TPE trials strictly inside train.csv 5-fold CV, locking P07-TUNED-XGB-T012 "
        "on validation.csv, refitting on 12,957 non-test rows, and scoring test.csv strictly once "
        "(monetary metrics displayed in EUR).",
    )

    val_gain_eur = format_inr_as_eur(100_071.25 - 97_431.17, decimals=2)

    render_metric_strip(
        [
            MetricCardSpec(
                "Test MAE (Final)",
                format_inr_as_eur(90_195.75, decimals=2),
                "Test",
                "Single-pass holdout (n = 2,287)",
            ),
            MetricCardSpec(
                "Test RMSE / R²",
                f"{format_inr_as_eur(177_981.96, decimals=2)} / 0.9493",
                "Test",
                f"0 negative predictions (min {format_inr_as_eur(85_682.09, decimals=0)})",
            ),
            MetricCardSpec("Test MdAPE", "9.54%", "Test", "Typical relative median error"),
            MetricCardSpec(
                "Validation MAE",
                format_inr_as_eur(97_431.17, decimals=2),
                "Validation",
                f"Beat P06 benchmark {format_inr_as_eur(100_071.25, decimals=2)} (+{val_gain_eur})",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    with st.expander(
        "Optimisation Governance: Optuna TPE, Pruning & Pre-Test Selection Lock", expanded=False
    ):
        st.markdown(
            f"""
            1. **Optuna TPE (`seed=42`, `MedianPruner(n_startup_trials=10, n_warmup_steps=2)`):**
               Executed `60` XGBoost (`17` pruned), `30` CatBoost (`5` pruned), and `40` Random Forest
               (`17` pruned) trials minimizing 5-fold CV MAE strictly on `train.csv` (`10,670` rows).
            2. **Validation Isolation:** `validation.csv` (`2,287` rows) was never touched inside Optuna;
               it was used once to benchmark the top tuned challengers against preserved Phase 06
               champion `P06-25-XGB-BASE-LOG1P`.
            3. **Pre-Test Lock (`model_selection_lock.json`):** `P07-TUNED-XGB-T012` won
               (`val_mae = {format_inr_as_eur(97_431.17, decimals=2)}`, `3/4` secondary wins over benchmark)
               and was locked with `test_set_accessed = false` **before** touching `test.csv`.
            4. **Train + Validation Refit & Single Test Pass:** The exact locked pipeline was refitted on
               all `12,957` non-test rows (`4.17s`), serialized to `models/final_model.joblib`, and evaluated
               once on `test.csv`.
            """
        )

    tab_sel, tab_test, tab_opt = st.tabs(
        [
            "Validation Selection vs. Test Scope",
            "Segment Error Transparency",
            "Optuna Search & Diagnostics",
        ]
    )

    with tab_sel:
        try:
            comp_df = cached_report_csv("phase07_candidate_comparison.csv")
            st.plotly_chart(build_phase07_validation_chart(comp_df), use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Candidate comparison chart unavailable: {exc}")

        scope_df = pd.DataFrame(
            [
                {
                    "Evaluation Partition": "Train 5-Fold CV (10,670 rows)",
                    "MAE (EUR)": format_inr_as_eur(95_614.06, decimals=2),
                    "RMSE (EUR)": format_inr_as_eur(243_286.71, decimals=2),
                    "R²": "0.9186",
                    "MdAPE": "9.50%",
                    "Neg Preds": "0",
                },
                {
                    "Evaluation Partition": "Validation Holdout (2,287 rows)",
                    "MAE (EUR)": format_inr_as_eur(97_431.17, decimals=2),
                    "RMSE (EUR)": format_inr_as_eur(638_098.87, decimals=2),
                    "R²": "0.6826",
                    "MdAPE": "9.46%",
                    "Neg Preds": "0",
                },
                {
                    "Evaluation Partition": "Test Holdout — Single Use (2,287 rows)",
                    "MAE (EUR)": format_inr_as_eur(90_195.75, decimals=2),
                    "RMSE (EUR)": format_inr_as_eur(177_981.96, decimals=2),
                    "R²": "0.9493",
                    "MdAPE": "9.54%",
                    "Neg Preds": "0",
                },
            ]
        )
        st.markdown("#### `P07-TUNED-XGB-T012` Performance Across Evaluation Scopes")
        st.dataframe(scope_df, use_container_width=True, hide_index=True)

        render_caution(
            f"Why Validation RMSE ({format_inr_as_eur_compact(638_098.87)}) Differs From Test RMSE ({format_inr_as_eur_compact(177_981.96)})",
            "Notice that median relative error (MdAPE) is virtually identical across CV (9.50%), "
            "Validation (9.46%), and Test (9.54%). However, validation.csv happens to contain rare "
            f"ultra-luxury vehicles up to {format_inr_as_eur_compact(39_500_000)} (Ferrari GTC4Lusso), where "
            "extreme absolute residuals inflate squared-error RMSE and reduce R², whereas test.csv maxes "
            f"out at {format_inr_as_eur_compact(9_200_000)}.",
        )

    with tab_test:
        st.markdown(
            "#### Documented Test Set Segment Diagnostics (`final_test_evaluation_report.md` · EUR)"
        )
        st.caption(
            "These precomputed metrics from Phase 07 show openly where the model excels vs. where "
            "absolute EUR or percentage error widens—without claiming uniform performance across price tiers."
        )
        q_df = pd.DataFrame(
            [
                {
                    "Price Quartile": "Q1 Budget",
                    "n_cars": 574,
                    "Median Actual (EUR)": format_inr_as_eur(290_000, decimals=0),
                    "MAE (EUR)": format_inr_as_eur(45_473.96, decimals=2),
                    "MdAPE": "13.30%",
                },
                {
                    "Price Quartile": "Q2 Lower-Mid",
                    "n_cars": 570,
                    "Median Actual (EUR)": format_inr_as_eur(475_000, decimals=0),
                    "MAE (EUR)": format_inr_as_eur(56_413.72, decimals=2),
                    "MdAPE": "9.69%",
                },
                {
                    "Price Quartile": "Q3 Upper-Mid",
                    "n_cars": 571,
                    "Median Actual (EUR)": format_inr_as_eur(665_000, decimals=0),
                    "MAE (EUR)": format_inr_as_eur(66_245.02, decimals=2),
                    "MdAPE": "8.00%",
                },
                {
                    "Price Quartile": "Q4 Premium",
                    "n_cars": 572,
                    "Median Actual (EUR)": format_inr_as_eur(1_200_000, decimals=0),
                    "MAE (EUR)": format_inr_as_eur(192_646.69, decimals=2),
                    "MdAPE": "8.98%",
                },
            ]
        )
        age_err_df = pd.DataFrame(
            [
                {
                    "Age Band": "0-2 yrs",
                    "n_cars": 215,
                    "MAE (EUR)": format_inr_as_eur(92_666.00, decimals=2),
                    "MdAPE": "6.97%",
                },
                {
                    "Age Band": "3-5 yrs",
                    "n_cars": 928,
                    "MAE (EUR)": format_inr_as_eur(81_669.34, decimals=2),
                    "MdAPE": "7.58%",
                },
                {
                    "Age Band": "6-10 yrs",
                    "n_cars": 948,
                    "MAE (EUR)": format_inr_as_eur(101_215.65, decimals=2),
                    "MdAPE": "12.12%",
                },
                {
                    "Age Band": "11+ yrs",
                    "n_cars": 196,
                    "MAE (EUR)": format_inr_as_eur(74_555.67, decimals=2),
                    "MdAPE": "16.47%",
                },
            ]
        )
        sc1, sc2 = st.columns(2)
        with sc1:
            st.dataframe(q_df, use_container_width=True, hide_index=True)
        with sc2:
            st.dataframe(age_err_df, use_container_width=True, hide_index=True)

        try:
            test_pred_df = cached_report_csv("phase07_test_predictions.csv")
            fig_scatter, fig_resid = build_phase07_test_diagnostic_charts(test_pred_df)
            f1, f2 = st.columns(2)
            with f1:
                st.plotly_chart(fig_scatter, use_container_width=True)
            with f2:
                st.plotly_chart(fig_resid, use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Test diagnostic charts unavailable: {exc}")

    with tab_opt:
        try:
            opt_df = cached_report_csv("optuna_trial_results.csv")
            st.caption(
                f"Loaded {len(opt_df)} recorded Optuna trials across XGBRegressor, CatBoostRegressor, "
                "and RandomForestRegressor (train.csv 5-fold CV only, converted to EUR)."
            )
            o1, o2 = st.columns(2)
            with o1:
                st.plotly_chart(build_optuna_history_chart(opt_df), use_container_width=True)
            with o2:
                render_approved_figure(
                    "phase07_parameter_importance.png",
                    caption="Phase 07: Optuna fANOVA hyperparameter sensitivity over CV MAE (dimensionless relative importance).",
                )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Optuna trial CSV unavailable: {exc}")

    integrity = cached_integrity_status()
    if integrity.is_ready_for_inference:
        st.caption(
            f"Verified Immutable Bundle: `final_model.joblib` SHA-256 `{integrity.model_sha256}` · "
            f"`model_selection_lock.json` SHA-256 `{integrity.lock_sha256}`."
        )

    render_takeaway(
        f"Optuna tuning reduced validation MAE by {val_gain_eur} over the Phase 06 baseline while preserving "
        "tight generalization across CV (9.50%), Validation (9.46%), and Test (9.54% MdAPE, "
        f"{format_inr_as_eur(90_195.75, decimals=2)} MAE, R² 0.9493)—with absolute MAE notably higher in "
        f"Q4 Premium listings ({format_inr_as_eur_compact(192_646.69)}).",
        source_ref="Phase 07 · reports/optuna_optimization_report.md, final_model_selection_decision.md & final_test_evaluation_report.md",
    )
