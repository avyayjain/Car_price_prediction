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
from cardekho.currency import (
    convert_inr_columns_to_eur,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)


def render() -> None:
    """Render Chapter 07."""
    render_chapter_header(
        get_chapter_meta(7),
        "Advancing XGBoost, Random Forest, and CatBoost into 130 Optuna TPE trials inside train.csv CV "
        "(while keeping SVR RBF as an untuned Phase 06 benchmark candidate), locking P07-TUNED-XGB-T012 "
        "on validation.csv, refitting on 12,957 non-test rows, and scoring test.csv strictly once.",
    )

    val_gain_eur = format_inr_as_eur(100_071.25 - 97_431.17, decimals=2)

    render_metric_strip(
        [
            MetricCardSpec(
                "Optuna Shortlist",
                "3 of Top 4",
                "5-Fold CV",
                "XGBoost (60), Random Forest (40), CatBoost (30); SVR benchmark-only",
            ),
            MetricCardSpec(
                "Validation MAE (Locked)",
                format_inr_as_eur(97_431.17, decimals=2),
                "Validation",
                f"Best among all 6 candidates (+{val_gain_eur} over P06 benchmark)",
            ),
            MetricCardSpec(
                "Test MAE (Single-Use)",
                format_inr_as_eur(90_195.75, decimals=2),
                "Test",
                f"RMSE {format_inr_as_eur(177_981.96, decimals=2)} · R² 0.9493 (n = 2,287)",
            ),
            MetricCardSpec(
                "Test MdAPE / Min Pred",
                "9.54% / >€0",
                "Test",
                f"0 negative predictions (min {format_inr_as_eur(85_682.09, decimals=0)})",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    with st.expander(
        "Optimisation Governance: Optuna Shortlist, Why SVR Stayed Benchmark-Only & Selection Lock",
        expanded=False,
    ):
        st.markdown(
            f"""
            1. **Optuna TPE (`seed=42`, `MedianPruner(n_startup_trials=10, n_warmup_steps=2)`):**
               Only the top tree-ensemble families proceeded to Phase 07 tuning: **`XGBRegressor` (`60` trials,
               `17` pruned, `141.48s`)**, **`RandomForestRegressor` (`40` trials, `17` pruned, `1,332.39s`)**,
               and **`CatBoostRegressor` (`30` trials, `5` pruned, `2,907.71s`)**—all optimizing 5-fold CV MAE
               strictly inside `train.csv` (`10,670` rows).
            2. **Why `SVR (RBF)` Remained an Untuned Benchmark Candidate:** Although `P06-14-SVR-ROBUST-LOG1P`
               matched baseline XGBoost closely in Phase 06 5-fold CV (`{format_inr_as_eur(99_009.78, decimals=2)}`),
               its kernel training/scoring cost (`43.61s` 5-fold fit, `1.77s` validation scoring), larger
               CV-to-Validation gap (`+3.16%`), and weaker validation tail RMSE (`{format_inr_as_eur(806_281.12, decimals=2)}`)
               kept SVR outside the Phase 07 Optuna shortlist. No Optuna trials were run for SVR.
            3. **Validation Isolation & Pre-Test Lock (`model_selection_lock.json`):** `validation.csv` (`2,287` rows)
               was untouched during Optuna and scored once across 6 post-tuning candidates. `P07-TUNED-XGB-T012`
               won on primary Validation MAE (`{format_inr_as_eur(97_431.17, decimals=2)}`) and balanced multi-metric
               efficiency, and was locked with `test_set_accessed = false` **before** touching `test.csv`.
            4. **Train + Validation Refit & Single Test Pass:** The exact locked pipeline was refitted once on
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

            st.markdown(
                "#### Phase 07 Validation Candidate Comparison (`validation.csv`, n = 2,287)"
            )
            comp_eur = convert_inr_columns_to_eur(
                comp_df.sort_values("val_mae"),
                {
                    "cv_mae_mean": "CV MAE (EUR)",
                    "val_mae": "Val MAE (EUR)",
                    "val_rmse": "Val RMSE (EUR)",
                },
            )
            comp_disp = comp_eur[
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
                    "mae_rel_gap_pct",
                    "train_fit_time_sec",
                    "selection_status",
                ]
            ].copy()
            for col in (
                "CV MAE (EUR)",
                "Val MAE (EUR)",
                "Val RMSE (EUR)",
                "mae_rel_gap_pct",
                "train_fit_time_sec",
            ):
                comp_disp[col] = comp_disp[col].round(2)
            comp_disp["val_r2"] = comp_disp["val_r2"].round(4)
            comp_disp["val_mdape"] = comp_disp["val_mdape"].round(2)
            st.dataframe(comp_disp, use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Candidate comparison chart unavailable: {exc}")

        st.info(
            f"**Why `P07-TUNED-XGB-T012` Was Selected (Candid Multi-Metric Assessment):** "
            f"`P07-TUNED-XGB-T012` did not win every single validation metric in isolation—for example, "
            f"`P07-TUNED-CAT-T022` recorded lower Validation RMSE (`{format_inr_as_eur(574_511.85, decimals=2)}`, "
            f"R² `0.7427`) and `P07-CFG-CAT-OHE-LOG1P` achieved `9.30%` MdAPE. However, `P07-TUNED-XGB-T012` "
            f"delivered the **best primary Validation MAE (`{format_inr_as_eur(97_431.17, decimals=2)}`)**, "
            "tight CV-to-Validation generalization (`+1.90%` vs `+4.90%` for CatBoost-OHE), a strict "
            "log1p/expm1 positive-prediction guarantee (missing in raw `P07-CFG-XGB-BASE-RAW`), and "
            "faster training/scoring (`6.13s` fit / `0.053s` predict vs `23.87s` for tuned CatBoost and "
            f"`0.221s` predict / `{format_inr_as_eur(101_490.92, decimals=2)}` Val MAE for `P07-TUNED-RF-T023`)."
        )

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
                f"Loaded {len(opt_df)} recorded Optuna trials across XGBRegressor (60 trials), "
                "RandomForestRegressor (40 trials), and CatBoostRegressor (30 trials) using "
                "train.csv 5-fold CV only (monetary metrics converted to EUR). SVR (RBF) was "
                "explicitly kept outside the Phase 07 tuning shortlist (0 Optuna trials)."
            )
            opt_rows = []
            for fam, label, role in (
                ("XGBRegressor", "XGBoost (Selected Family)", "Tuned -> P07-TUNED-XGB-T012"),
                ("RandomForestRegressor", "Random Forest", "Tuned -> P07-TUNED-RF-T023"),
                ("CatBoostRegressor", "CatBoost (Native)", "Tuned -> P07-TUNED-CAT-T022"),
            ):
                fam_sub = opt_df.loc[opt_df["model_family"] == fam]
                comp_sub = fam_sub.loc[fam_sub["state"] == "COMPLETE"]
                best_cv_mae_inr = float(comp_sub["objective_cv_mae_inr"].min())
                opt_rows.append(
                    {
                        "Model Family": label,
                        "Total Trials": str(len(fam_sub)),
                        "Pruned Trials": str(int((fam_sub["state"] == "PRUNED").sum())),
                        "Best 5-Fold CV MAE (EUR)": format_inr_as_eur(best_cv_mae_inr, decimals=2),
                        "Study Runtime (s)": f"{float(fam_sub['runtime_sec'].sum()):.1f}",
                        "Phase 07 Status": role,
                    }
                )
            opt_rows.append(
                {
                    "Model Family": "SVR (RBF)",
                    "Total Trials": "0",
                    "Pruned Trials": "0",
                    "Best 5-Fold CV MAE (EUR)": "Not tuned in Phase 07",
                    "Study Runtime (s)": "—",
                    "Phase 07 Status": "Excluded from tuning shortlist (Phase 06 benchmark candidate)",
                }
            )
            st.dataframe(pd.DataFrame(opt_rows), use_container_width=True, hide_index=True)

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
        f"Optuna tuned XGBoost, Random Forest, and CatBoost (130 trials total) while leaving SVR RBF "
        f"as an untuned benchmark. P07-TUNED-XGB-T012 reduced validation MAE by {val_gain_eur} over Phase 06 "
        "and generalized cleanly to single-use test evaluation "
        f"({format_inr_as_eur(90_195.75, decimals=2)} MAE, 9.54% MdAPE, R² 0.9493)—with absolute MAE "
        f"higher in Q4 Premium listings ({format_inr_as_eur_compact(192_646.69)}).",
        source_ref="Phase 07 · reports/optuna_optimization_report.md, final_model_selection_decision.md & final_test_evaluation_report.md",
    )
