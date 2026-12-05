"""Chapter 11 — Conclusions, Limitations & Future Research."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.metric_cards import (
    MetricCardSpec,
    render_caution,
    render_metric_strip,
    render_takeaway,
)
from app.components.navigation import get_chapter_meta, open_predictor
from app.components.presentation_header import render_chapter_header
from cardekho.currency import (
    EXCHANGE_RATE_DISCLOSURE,
    INDIAN_MARKET_ORIGIN_NOTE,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)


def render() -> None:
    """Render Chapter 11."""
    render_chapter_header(
        get_chapter_meta(11),
        "Synthesizing why XGBoost, SVR (RBF), Random Forest, and CatBoost led the project, why "
        "P07-TUNED-XGB-T012 became the locked production estimator, what excluded models taught us, "
        "and the trade-offs, limitations, and next steps.",
    )

    c0_eur = format_inr_as_eur_compact(500_000)
    c2_eur = format_inr_as_eur_compact(950_000)
    c1_eur = format_inr_as_eur_compact(1_750_000)

    render_metric_strip(
        [
            MetricCardSpec(
                "Final Champion",
                "XGBoost (T012)",
                "Test",
                "Selected from Top 4 shortlist (config_a_baseline + log1p)",
            ),
            MetricCardSpec(
                "Single-Use Test MAE",
                format_inr_as_eur(90_195.75, decimals=2),
                "Test",
                "9.54% MdAPE · R² 0.9493 · 0 negative preds",
            ),
            MetricCardSpec(
                "Top Feature Trio",
                "Power · Age · Engine",
                "OOF + Val",
                "Confirmed across SHAP, Perm & Ablation",
            ),
            MetricCardSpec(
                "Market Clusters",
                "3 Segments",
                "Non-Test",
                f"{c0_eur} · {c2_eur} · {c1_eur} post-hoc medians",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    st.markdown("### Why the Top 4 Were Shortlisted, Why XGBoost Won & Lessons Learned")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            f"""
            - **Why the Top 4 Were Shortlisted:** Across `33` Phase 06 experiments on `train.csv`, only
              **XGBoost**, **SVR (RBF)**, **Random Forest**, and **CatBoost** crossed `0.86+` CV R²
              with sub-`10.1%` MdAPE and non-linear interaction capacity once `log1p(selling_price)`
              stabilized heavy right skew (`skew 10.05 -> 0.57`).
            - **Why `XGBoost (P07-TUNED-XGB-T012)` Was Selected:** After tuning XGBoost, Random Forest,
              and CatBoost across `130` Optuna trials (leaving SVR untuned due to kernel scaling cost
              and a `+3.16%` CV->Val gap), XGBoost achieved the **best primary Validation MAE**
              (`{format_inr_as_eur(97_431.17, decimals=2)}`), tight generalization (`+1.90%` CV->Val
              gap), strict positive forecasts via `log1p/expm1`, fast scoring (`0.053s`), and native
              TreeSHAP explainability—without claiming it won every secondary metric (tuned CatBoost had
              lower Validation RMSE at `{format_inr_as_eur(574_511.85, decimals=2)}`).
            """
        )
    with s2:
        st.markdown(
            f"""
            - **What the Excluded Families & Variants Taught Us:**
              - `DummyRegressor` (`{format_inr_as_eur(400_524, decimals=0)}` CV MAE) quantified genuine
                signal (~75% error reduction).
              - `LinearRegression` proved additive planes miss non-linear depreciation (`{format_inr_as_eur(113_277, decimals=0)}`
                best CV MAE) and raw targets produced **`377` negative predictions** (down to
                `{format_inr_as_eur(-2_541_895.27, decimals=0)}`), validating why `log1p` is essential.
              - Single `DecisionTreeRegressor` (`{format_inr_as_eur(122_346, decimals=0)}` CV MAE) showed
                how ensemble averaging/boosting reduces single-tree instability.
              - Extra engineered ratios and numeric PCA generally added complexity without beating
                simple `config_a_baseline` on tree ensembles.
            """
        )

    st.markdown("### Trade-Offs: Accuracy, Computational Cost, Interpretability & Complexity")
    tradeoff_df = pd.DataFrame(
        [
            {
                "Model Family": "XGBoost (P07-TUNED-XGB-T012)",
                "Validation MAE (EUR)": format_inr_as_eur(97_431.17, decimals=2),
                "Computational Cost": "Fast (`6.13s` fit / `0.053s` val pred; `141s` Optuna)",
                "Interpretability": "High post-hoc (exact fast TreeSHAP + permutation)",
                "Model Complexity & Role": "Moderate (1,461 depth-7 trees, OHE + log1p) · Final Selected",
            },
            {
                "Model Family": "CatBoost (P07-TUNED-CAT-T022)",
                "Validation MAE (EUR)": format_inr_as_eur(99_823.30, decimals=2),
                "Computational Cost": "High tuning cost (`23.87s` fit; `2,908s` Optuna)",
                "Interpretability": "Moderate (SHAP supported; ordered cat encoding)",
                "Model Complexity & Role": "Moderate-High (ordered target stats, native cat) · Runner-Up",
            },
            {
                "Model Family": "Random Forest (P07-TUNED-RF-T023)",
                "Validation MAE (EUR)": format_inr_as_eur(101_490.92, decimals=2),
                "Computational Cost": "Moderate-Slow (`9.57s` fit / `0.221s` pred; `1,332s` Optuna)",
                "Interpretability": "Moderate (TreeSHAP heavier on 665 deep trees)",
                "Model Complexity & Role": "High memory footprint (665 depth-30 bagged trees) · Runner-Up",
            },
            {
                "Model Family": "SVR (RBF) (P06-14-SVR-ROBUST-LOG1P)",
                "Validation MAE (EUR)": format_inr_as_eur(102_138.92, decimals=2),
                "Computational Cost": "Slow kernel scaling (`43.61s` 5-fold CV / `1.77s` val pred)",
                "Interpretability": "Low (opaque support-vector distances; slow KernelSHAP)",
                "Model Complexity & Role": "High inference coupling + scaling sensitivity · Benchmark Only",
            },
            {
                "Model Family": "Excluded Baselines (Linear / DT / Dummy)",
                "Validation MAE (EUR)": f"{format_inr_as_eur(121_634.68, decimals=2)}+",
                "Computational Cost": "Minimal (`<0.15s` fit)",
                "Interpretability": "Directly transparent weights/rules or constant floor",
                "Model Complexity & Role": "Too constrained or unstable (`377` neg raw linear preds) · Excluded",
            },
        ]
    )
    st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Simplicity & Generalization Lessons")
        st.markdown(
            """
            - **Target Transformation (`log1p`):** Stabilized error across mass-market listings
              and guaranteed strictly positive predictions (`0` negative values across CV, Val, Test).
            - **Baseline Features Won:** `config_a_baseline` (11 raw predictors + OHE = 167 features)
              beat engineered ratios and PCA on tree ensembles.
            - **Non-Test Market Intelligence:** Spec-only clustering identified three cohorts, and
              `70.11%` of non-test listings priced within `±15%` of out-of-sample model expectations.
            """
        )
    with c2:
        st.markdown("### Practical Business Applications")
        st.markdown(
            """
            - **Buyer & Seller Price Screening:** Compare dealer or private asking quotes against
              specification-based EUR model estimates and the empirical `±15%` reference band before
              negotiating.
            - **Inventory Desk Triage:** Route incoming used-car listings automatically into
              *Budget Manual Petrol*, *Mainstream Diesel Utility*, or *Premium Luxury Automatic*
              procurement workflows using the Phase 08 `K=3` spec taxonomy.
            - **Risk-Aware Valuation Review:** Pair age-cohort MdAPE benchmarks (`6.97%` for `0–2`
              yr cars vs. `16.47%` for `11+` yr cars) with physical inspection checklists before
              underwriting or bidding on older vehicles.
            """
        )

    st.markdown("### Explicit Currency, Data & Methodological Limitations")
    render_caution(
        "Mandatory Scope, Currency & Interpretive Boundaries",
        f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE} All stakeholders must also "
        "recognize eight concrete limitations present in this dataset and model:",
    )
    lim_col1, lim_col2 = st.columns(2)
    with lim_col1:
        st.markdown(
            """
            1. **No city-level or regional data:** Indian used-car demand varies widely across metro vs. tier-2/3 cities.
            2. **No verified physical vehicle condition:** Body dents, paintwork, tyre wear, and interior condition are absent.
            3. **No accident or insurance claim history:** Major structural repairs strongly reduce resale price.
            4. **No service or maintenance history:** Authorized-service records and ownership count are missing.
            """
        )
    with lim_col2:
        st.markdown(
            """
            5. **No original ex-showroom purchase price:** True percentage retention from new MSRP cannot be measured.
            6. **No repeated observations of the same vehicles:** Cross-sectional listings lack VIN-level longitudinal tracking.
            7. **No proof of causal depreciation or brand premiums:** Observed age and brand differences remain conditional associations.
            8. **No independently verified market transaction price:** Listings record advertised asking prices (`selling_price`), not negotiated sale prices.
            """
        )

    st.markdown("### Future Research & Production Roadmap")
    st.markdown(
        """
        - **Richer Listing Telemetry:** Capture city/RTO state, trim variant edition, verified inspection grades, ownership count, and listing timestamps.
        - **Conformal / Quantile Prediction Intervals:** Calibrate distribution-free prediction intervals per price tier and age cohort (`Q4 Premium` vs `Q1 Budget`) rather than single point estimates.
        - **Longitudinal VIN Tracking & Drift Monitoring:** Track repeat listings over time to estimate genuine depreciation trajectories and trigger scheduled retraining on fresh market snapshots.
        """
    )

    if st.button(
        "Launch Live Price Predictor (Chapter 10) →", type="primary", key="_conc_open_pred"
    ):
        open_predictor(st.session_state)
        st.rerun()

    render_takeaway(
        "Combining strict split governance, interpretable non-linear gradient boosting, transparent "
        "ECB EUR presentation conversion, and candid limitation reporting produces a credible "
        "decision-support tool ready for academic defense, technical review, and disciplined buyer/dealer exploration.",
        source_ref="Phases 00–09 · docs/PROJECT_STATUS.md & reports/phase08_business_intelligence_report.md",
    )
