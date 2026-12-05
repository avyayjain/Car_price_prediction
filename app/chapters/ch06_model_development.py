"""Chapter 06 — Regression Model Development & Benchmarking."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_cv_benchmark_chart,
    build_top4_phase06_comparison_chart,
    build_validation_shortlist_chart,
    cached_report_csv,
)
from app.components.metric_cards import (
    MetricCardSpec,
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
    """Render Chapter 06."""
    render_chapter_header(
        get_chapter_meta(6),
        "Benchmarking seven distinct regression model families across 33 controlled experiments "
        "(raw vs. log1p target formulation) to narrow the field to four leading non-linear contenders: "
        "XGBoost, SVR (RBF), Random Forest, and CatBoost (all monetary errors displayed in EUR).",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Leading 4 Families",
                "XGB · SVR · RF · CAT",
                "Shortlist",
                "All 4 achieved 5-fold CV R² 0.863–0.909 with log1p",
            ),
            MetricCardSpec(
                "Top Phase 06 CV MAE",
                format_inr_as_eur(98_888.54, decimals=2),
                "5-Fold CV",
                f"XGB-RARE-LOG1P vs XGB-BASE {format_inr_as_eur(98_998.52, decimals=2)}",
            ),
            MetricCardSpec(
                "Provisional Champion",
                format_inr_as_eur(100_071.25, decimals=2),
                "Validation",
                "P06-25-XGB-BASE-LOG1P (MdAPE 9.77%, 0.80s fit)",
            ),
            MetricCardSpec(
                "Excluded Baselines",
                "3 Families",
                "5-Fold CV",
                f"Dummy ({format_inr_as_eur(400_524, decimals=0)}), Linear (377 neg raw), Single DT",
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
            - **Why `log1p(selling_price)` Was Investigated:** Compresses the heavy right tail (`skew 10.05 -> 0.57`),
              prevents luxury listings from dominating training loss, and guarantees strictly positive forecasts via `expm1`
              (eliminating all `377` negative predictions produced by unscaled `LinearRegression(raw)`).
            """
        )

    st.markdown("### Top 4 Leading Model Families (Core Project Narrative)")
    st.caption(
        "Cross-validation metrics below come strictly from 5-fold CV inside `train.csv` (10,670 rows). "
        "Validation holdout metrics (`validation.csv`, 2,287 rows) are kept strictly separate below—no test set ranking is performed here."
    )

    try:
        cv_df = cached_report_csv("cross_validation_results.csv")
        val_df = cached_report_csv("validation_model_comparison.csv")

        top4_cv_ids = (
            "P06-26-XGB-RARE-LOG1P",
            "P06-25-XGB-BASE-LOG1P",
            "P06-14-SVR-ROBUST-LOG1P",
            "P06-20-RF-BASE-LOG1P",
            "P06-31-CAT-NATIVE-LOG1P",
        )
        top4_cv = cv_df.loc[cv_df["experiment_id"].isin(top4_cv_ids)].copy()
        top4_cv = convert_inr_columns_to_eur(
            top4_cv.sort_values("cv_mae_mean"),
            {
                "cv_mae_mean": "CV MAE (EUR)",
                "cv_rmse_mean": "CV RMSE (EUR)",
            },
        )
        top4_cv["CV MAE (EUR)"] = top4_cv["CV MAE (EUR)"].round(2)
        top4_cv["CV RMSE (EUR)"] = top4_cv["CV RMSE (EUR)"].round(2)
        top4_cv["CV R²"] = top4_cv["cv_r2_mean"].round(4)
        top4_cv["CV MdAPE (%)"] = top4_cv["cv_mdape_mean"].round(2)
        top4_cv["5-Fold Train Time (s)"] = top4_cv["fit_time_total_sec"].round(2)

        st.markdown(
            "#### 1. Best Phase 06 Experiments — 5-Fold Training Cross-Validation (`train.csv`)"
        )
        st.dataframe(
            top4_cv[
                [
                    "model_family",
                    "experiment_id",
                    "preprocessing_mode",
                    "target_transform",
                    "CV MAE (EUR)",
                    "CV RMSE (EUR)",
                    "CV R²",
                    "CV MdAPE (%)",
                    "5-Fold Train Time (s)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.plotly_chart(build_top4_phase06_comparison_chart(val_df), use_container_width=True)

        st.markdown("#### 2. Validation Holdout Comparison (`validation.csv`, Separate From CV)")
        st.caption(
            "Validation Scope: Each shortlisted Phase 06 configuration was refitted once on the full "
            "`train.csv` split (`10,670` rows) and scored once on unseen `validation.csv` (`2,287` rows)."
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
                "mae_rel_gap_pct",
                "train_fit_time_sec",
                "is_provisional_champion",
            ]
        ].copy()
        for col in (
            "CV MAE (EUR)",
            "Val MAE (EUR)",
            "Val RMSE (EUR)",
            "mae_rel_gap_pct",
            "train_fit_time_sec",
        ):
            val_display[col] = val_display[col].round(2)
        val_display["val_r2"] = val_display["val_r2"].round(4)
        val_display["val_mdape"] = val_display["val_mdape"].round(2)
        st.dataframe(val_display, use_container_width=True, hide_index=True)
    except Exception as exc:  # noqa: BLE001
        cv_df = pd.DataFrame()
        val_df = pd.DataFrame()
        st.warning(f"Phase 06 benchmark tables unavailable: {exc}")

    st.markdown("### Deep Dive: Why Each Top 4 Family Behaved As It Did")
    t_xgb, t_svr, t_rf, t_cat = st.tabs(
        [
            "1. XGBoost (Final Selected Family)",
            "2. SVR (RBF)",
            "3. Random Forest",
            "4. CatBoost",
        ]
    )

    with t_xgb:
        st.markdown(
            f"""
            - **How It Works:** Gradient boosting builds decision trees sequentially where each new tree learns
              the negative gradient residuals left by earlier trees.
            - **Why It Fits Tabular Vehicle Data:** Mixed numeric/encoded attributes (`max_power`, `vehicle_age`,
              `engine`, `km_driven`, `brand`, `model`) interact non-linearly without requiring smooth distance metrics
              or manual interaction terms.
            - **Why `log1p` Mattered:** `P06-24-XGB-BASE-RAW` achieved strong CV RMSE (`{format_inr_as_eur(240_375.86, decimals=2)}`),
              but `log1p` reduced CV MAE (`{format_inr_as_eur(98_998.52, decimals=2)}`) and lowered MdAPE from
              `10.15%` to `9.72%`, giving more balanced relative accuracy across budget and mid-tier cars.
            - **Why It Became Final Model:** `P06-25-XGB-BASE-LOG1P` won Phase 06 validation (`{format_inr_as_eur(100_071.25, decimals=2)}` MAE,
              `0.80s` train fit, `+1.08%` CV->Val gap), and after 60-trial Optuna tuning (`P07-TUNED-XGB-T012`),
              improved further to `{format_inr_as_eur(97_431.17, decimals=2)}` Validation MAE and `9.46%` MdAPE.
            """
        )

    with t_svr:
        st.markdown(
            f"""
            - **How It Works:** Support Vector Regression (`SVR`) with a Radial Basis Function (`RBF`) kernel fits
              a smooth non-linear epsilon-insensitive tube in high-dimensional scaled feature space.
            - **Why Scaling & `log1p` Were Essential:** On raw INR prices (`P06-12-SVR-STD-RAW`), `SVR(rbf, C=10)`
              collapsed (`CV MAE {format_inr_as_eur(397_911.65, decimals=2)}`, `R² -0.0609`). Switching to
              `log1p` + `RobustScaler` (`P06-14-SVR-ROBUST-LOG1P`) cut CV MAE by 75% to
              **`{format_inr_as_eur(99_009.78, decimals=2)}`** (`CV R² 0.8630`, `CV MdAPE 9.67%`)—virtually
              tying baseline XGBoost in CV (`rank #3` of 33 runs)!
            - **Why It Was Not Selected:** Kernel evaluation scaled quadratically/cubically with sample size: 5-fold CV
              took **`43.61s` fit + `9.26s` predict** (`0.80s` / `0.03s` for XGBoost validation), its CV-to-Validation
              MAE gap widened to `+3.16%` (`{format_inr_as_eur(102_138.92, decimals=2)}`), and validation tail RMSE
              degraded to `{format_inr_as_eur(806_281.12, decimals=2)}` (`Val R² 0.4932`). It remained a strong benchmark
              candidate rather than entering Phase 07 tuning.
            """
        )

    with t_rf:
        st.markdown(
            f"""
            - **How It Works:** Bagging trains `150` deep decision trees in parallel on bootstrap resamples and averages
              their predictions to reduce variance without sequential error-chasing.
            - **Role as Boosting Benchmark:** Under identical `config_a_baseline + log1p` features (`P06-20-RF-BASE-LOG1P`),
              Random Forest delivered `{format_inr_as_eur(103_377.16, decimals=2)}` CV MAE (`CV R² 0.8855`, `CV MdAPE 9.87%`,
              `10.01s` 5-fold fit) and showed strong outlier stability on validation (`Val RMSE {format_inr_as_eur(586_548.02, decimals=2)}`,
              `Val R² 0.7318`, `Val MdAPE 9.58%`, tight `+1.91%` CV->Val MAE gap).
            - **Why XGBoost Was Preferred:** Both before and after Phase 07 Optuna tuning (`P07-TUNED-RF-T023` Validation MAE
              `{format_inr_as_eur(101_490.92, decimals=2)}` vs `P07-TUNED-XGB-T012` `{format_inr_as_eur(97_431.17, decimals=2)}`),
              sequential gradient boosting achieved consistently lower average error and faster inference (`0.05s` vs `0.22s`).
            """
        )

    with t_cat:
        st.markdown(
            f"""
            - **How It Works:** CatBoost builds symmetric (oblivious) gradient-boosted trees and computes ordered
              target statistics directly on high-cardinality string columns (`brand`, `model`) without one-hot explosion.
            - **Native Categoricals vs. OHE:** Native encoding (`P06-31-CAT-NATIVE-LOG1P`) beat OHE (`P06-29-CAT-OHE-LOG1P`)
              in Phase 06 5-fold CV (`{format_inr_as_eur(105_582.20, decimals=2)}` vs `{format_inr_as_eur(107_173.94, decimals=2)}` MAE),
              but ordered permutation statistics required **`47.23s` 5-fold fit time** (`3.91s` for OHE).
            - **Validation & Tuning Outcome:** Phase 06 native CatBoost saw a `+4.12%` CV->Val gap (`{format_inr_as_eur(109_934.16, decimals=2)}`
              Val MAE). After 30 Optuna trials in Phase 07 (`P07-TUNED-CAT-T022`), validation MAE improved to
              `{format_inr_as_eur(99_823.30, decimals=2)}` with the lowest validation RMSE (`{format_inr_as_eur(574_511.85, decimals=2)}`),
              yet still trailed `P07-TUNED-XGB-T012` on primary Validation MAE, Validation MdAPE, and fit/runtime efficiency (`23.87s` vs `6.13s`).
            """
        )

    st.markdown("### Other Models Tested and Why They Were Excluded")
    st.markdown(
        f"""
        - **`DummyRegressor` (`P06-01/02/03`, Excluded Baseline Floor):** Predicts a constant median or mean price
          (`{format_inr_as_eur(555_000, decimals=0)}` in CV) without using vehicle features (`CV MAE {format_inr_as_eur(400_524, decimals=2)}`,
          `CV R² -0.0662`, `CV MdAPE 37.18%`). It proves that all learned models cut error by roughly `75%`, but has zero
          predictive utility on individual cars.
        - **`LinearRegression` (`P06-04..P06-11`, Excluded Parametric Family):** Assumes an additive global hyperplane unless
          hand-crafted non-linear terms are added. Its best `log1p` configuration (`P06-07-LINEAR-CLIPSTD-LOG1P`,
          `CV MAE {format_inr_as_eur(113_276.95, decimals=2)}`, `Val MAE {format_inr_as_eur(121_634.68, decimals=2)}`,
          `Val MdAPE 10.72%`) still trailed every Top 4 family. Worse, the raw-target variant (`P06-04-LINEAR-STD-RAW`)
          produced **`377` impossible negative price predictions** (down to `{format_inr_as_eur(-2_541_895.27, decimals=0)}`),
          disqualifying raw linear regression for a customer-facing estimator.
        - **`DecisionTreeRegressor` (`P06-16/17/18`, Excluded Single-Tree Model):** Captures non-linear thresholds,
          but a single unbagged tree suffers high variance and step-function instability (`P06-16-DT-BASE-RAW` `CV MAE {format_inr_as_eur(122_345.65, decimals=2)}`,
          `Val MAE {format_inr_as_eur(122_376.50, decimals=2)}`, `Val MdAPE 10.86%`), systematically trailing Random Forest
          and gradient-boosted ensembles.
        - **Within-Family Variants Excluded:** Across the 33 runs, inferior configurations inside every family—including raw-target
          `SVR`/`CatBoost`, aggressive rare-grouping on linear models (`P06-08`), numeric `PCA` (`P06-11`), and extra engineered
          ratios (`P06-15/22/23/27/28/32/33`) that added features without reliably beating `config_a_baseline`—were pruned before tuning.
        """
    )

    if not cv_df.empty and not val_df.empty:
        with st.expander(
            "Full 33-Experiment Cross-Validation Leaderboard & Visual Comparison (train.csv + validation.csv)",
            expanded=False,
        ):
            st.plotly_chart(build_cv_benchmark_chart(cv_df, top_n=16), use_container_width=True)
            st.plotly_chart(build_validation_shortlist_chart(val_df), use_container_width=True)

            st.caption(
                "Complete 33-run Phase 06 CV archive strictly inside train.csv (10,670 rows, all 7 families). "
                "MAE and RMSE converted once to EUR; R², MdAPE, negative-prediction counts, and fit time preserved."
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
                    "fit_time_total_sec",
                    "negative_pred_total",
                ]
            ].copy()
            for col in ("CV MAE (EUR)", "CV RMSE (EUR)", "fit_time_total_sec"):
                cv_display[col] = cv_display[col].round(2)
            cv_display["cv_r2_mean"] = cv_display["cv_r2_mean"].round(4)
            cv_display["cv_mdape_mean"] = cv_display["cv_mdape_mean"].round(2)
            st.dataframe(cv_display, use_container_width=True, hide_index=True)

    render_takeaway(
        "Phase 06 distilled 33 experiments across 7 families into a clear Top 4 shortlist (XGBoost, SVR RBF, "
        "Random Forest, and CatBoost) while eliminating Dummy, Linear (377 negative raw predictions), and single "
        "Decision Tree baselines. Provisional champion P06-25-XGB-BASE-LOG1P "
        f"(Val MAE {format_inr_as_eur(100_071.25, decimals=2)}) led XGBoost, CatBoost, and Random Forest into Phase 07 Optuna tuning.",
        source_ref="Phase 06 · reports/model_benchmark_report.md, cross_validation_results.csv & validation_model_comparison.csv",
    )
