"""Chapter 09 — Market Intelligence (Clustering, Age, Brand & Price Signals)."""

from __future__ import annotations

import streamlit as st

from app.components.charts import (
    build_age_curve_chart,
    build_brand_resale_chart,
    build_cluster_price_chart,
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
    EXCHANGE_RATE_DISCLOSURE,
    INDIAN_MARKET_ORIGIN_NOTE,
    convert_inr_columns_to_eur,
    format_inr_as_eur_compact,
)


def render() -> None:
    """Render Chapter 09."""
    render_chapter_header(
        get_chapter_meta(9),
        "Translating non-test predictions and unsupervised vehicle specs into four practical market "
        "intelligence pillars: segment clustering, cross-sectional age curves, brand comparison, and "
        "±15% pricing signals (monetary metrics converted to EUR).",
    )

    c0_med = format_inr_as_eur_compact(500_000)
    c1_med = format_inr_as_eur_compact(1_750_000)

    render_metric_strip(
        [
            MetricCardSpec(
                "Spec Clusters (k=3)",
                f"{c0_med} – {c1_med}",
                "Non-Test",
                "MiniBatchKMeans Silhouette 0.4703 (EUR medians)",
            ),
            MetricCardSpec(
                "Age Correlation", "rho = -0.4809", "Non-Test", "p < 1e-100 across 12,957 listings"
            ),
            MetricCardSpec(
                "Matched Brands", "11 / 31", "Non-Test", "Valid (brand, model) overlap >=40%"
            ),
            MetricCardSpec(
                "Near-Reference (±15%)", "70.11%", "OOF + Val", "12.98% below · 16.91% above"
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)
    st.caption(f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE}")

    t_clus, t_age, t_brand, t_sig = st.tabs(
        [
            "1. Spec Clustering (k=3)",
            "2. Cross-Sectional Age Curves",
            "3. Brand Resale Comparison",
            "4. Price Deviation Signals (±15%)",
        ]
    )

    with t_clus:
        st.markdown(
            "Clustering used **only vehicle specifications** (`vehicle_age`, `km_driven`, `mileage`, "
            "`engine`, `max_power`, `seats`, plus compact √dim-scaled `brand`, `fuel_type`, "
            "`transmission_type`, `seller_type`)—**strictly excluding `selling_price` and `model`**. "
            "Target price was overlaid purely post-hoc in EUR to profile segment economics."
        )
        try:
            clus_df = cached_report_csv("cluster_profiles.csv")
            clus_eur = convert_inr_columns_to_eur(
                clus_df,
                {
                    "post_hoc_median_selling_price_inr": "Median Price (EUR)",
                    "post_hoc_iqr_selling_price_inr": "IQR Spread (EUR)",
                    "post_hoc_mean_selling_price_inr": "Mean Price (EUR)",
                },
            )
            for col in ("Median Price (EUR)", "IQR Spread (EUR)", "Mean Price (EUR)"):
                clus_eur[col] = clus_eur[col].round(2)
            st.dataframe(
                clus_eur[
                    [
                        "cluster_id",
                        "descriptive_segment_label",
                        "n_vehicles",
                        "share_pct",
                        "median_vehicle_age",
                        "median_km_driven",
                        "median_max_power",
                        "Median Price (EUR)",
                        "IQR Spread (EUR)",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_cluster_price_chart(clus_df), use_container_width=True)
            with c2:
                render_approved_figure(
                    "cluster_visualization.png",
                    caption="Phase 08: Illustrative 2D PCA projection (not proof of hard geometric cluster separation).",
                )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Cluster profile CSV unavailable: {exc}")

    with t_age:
        age_view = st.radio(
            "Age Curve Mode",
            options=["Observed Cross-Sectional Data", "Model-Estimated Fixed Spec"],
            horizontal=True,
            key="_chap09_age_mode",
        )
        try:
            age_df = cached_report_csv("age_price_analysis.csv")
            st.plotly_chart(
                build_age_curve_chart(age_df, view_mode=age_view), use_container_width=True
            )
            band_df = age_df.loc[age_df["analysis_level"] == "observed_age_band"]
            band_eur = convert_inr_columns_to_eur(
                band_df,
                {
                    "median_price_inr": "Median (EUR)",
                    "median_ci95_low_inr": "95% CI Low (EUR)",
                    "median_ci95_high_inr": "95% CI High (EUR)",
                    "q25_price_inr": "Q25 (EUR)",
                    "q75_price_inr": "Q75 (EUR)",
                },
            )
            for col in (
                "Median (EUR)",
                "95% CI Low (EUR)",
                "95% CI High (EUR)",
                "Q25 (EUR)",
                "Q75 (EUR)",
            ):
                band_eur[col] = band_eur[col].round(2)

            st.markdown(
                "#### Observed Age-Band Summary in EUR (Bootstrap 95% CI & Q25/Q75 Quartiles)"
            )
            st.dataframe(
                band_eur[
                    [
                        "age_or_group",
                        "n_cars",
                        "Median (EUR)",
                        "95% CI Low (EUR)",
                        "95% CI High (EUR)",
                        "Q25 (EUR)",
                        "Q75 (EUR)",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            full_age_export = convert_inr_columns_to_eur(
                age_df,
                {
                    "median_price_inr": "median_price_eur",
                    "median_ci95_low_inr": "median_ci95_low_eur",
                    "median_ci95_high_inr": "median_ci95_high_eur",
                    "mean_price_inr": "mean_price_eur",
                    "mean_ci95_low_inr": "mean_ci95_low_eur",
                    "mean_ci95_high_inr": "mean_ci95_high_eur",
                    "q25_price_inr": "q25_price_eur",
                    "q75_price_inr": "q75_price_eur",
                },
                drop_source=True,
            )
            st.download_button(
                label="Download Age-Price Analysis (CSV · EUR)",
                data=full_age_export.to_csv(index=False),
                file_name="age_price_analysis_eur.csv",
                mime="text/csv",
                key="_dl_age_eur",
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Age-price CSV unavailable: {exc}")

        render_caution(
            "Cross-Sectional Age Association Is Not Longitudinal Depreciation",
            "Because CarDekho has no repeated VIN observations, original ex-showroom purchase price, "
            "or listing dates, these figures describe cross-sectional price variation across older vs. "
            "newer listings—not true year-over-year depreciation of an individual vehicle.",
        )

    with t_brand:
        st.markdown(
            "Naively swapping `brand` while holding `model='Swift'` creates impossible cars (`Hyundai Swift`). "
            "Phase 08 required `n >= 30` listings **and** `>= 40%` valid `(brand, model)` spec overlap (`±30%` cc, "
            "`±35%` BHP), qualifying **11 mainstream brands** while keeping **6 luxury/niche** brands and **14 low-support** "
            "brands observational only."
        )
        try:
            brand_df = cached_report_csv("brand_resale_intelligence.csv")
            st.plotly_chart(build_brand_resale_chart(brand_df), use_container_width=True)

            obs_lux = brand_df.loc[
                brand_df["comparison_mode"] == "observational_only_luxury_or_niche"
            ]
            obs_lux_eur = convert_inr_columns_to_eur(
                obs_lux,
                {"observed_median_price_inr": "Observed Median (EUR)"},
            )
            obs_lux_eur["Observed Median (EUR)"] = obs_lux_eur["Observed Median (EUR)"].round(2)
            st.markdown(
                "#### High-Support Brands Kept Observational (`< 40%` Mainstream Spec Overlap · EUR)"
            )
            st.dataframe(
                obs_lux_eur[
                    [
                        "brand",
                        "n_cars",
                        "matched_reference_coverage_pct",
                        "Observed Median (EUR)",
                        "median_vehicle_age",
                        "median_max_power",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

            brand_export = convert_inr_columns_to_eur(
                brand_df,
                {
                    "observed_median_price_inr": "observed_median_price_eur",
                    "observed_median_ci95_low_inr": "observed_median_ci95_low_eur",
                    "observed_median_ci95_high_inr": "observed_median_ci95_high_eur",
                    "observed_mean_price_inr": "observed_mean_price_eur",
                    "adjusted_counterfactual_median_inr": "adjusted_counterfactual_median_eur",
                    "adjusted_cf_ci95_low_inr": "adjusted_cf_ci95_low_eur",
                    "adjusted_cf_ci95_high_inr": "adjusted_cf_ci95_high_eur",
                },
                drop_source=True,
            )
            st.download_button(
                label="Download Brand Resale Intelligence (CSV · EUR)",
                data=brand_export.to_csv(index=False),
                file_name="brand_resale_intelligence_eur.csv",
                mime="text/csv",
                key="_dl_brand_eur",
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Brand resale CSV unavailable: {exc}")

    with t_sig:
        st.markdown("#### Model-Estimated Price Deviation Formula & `±15%` Reference Band")
        st.latex(
            r"\text{pct\_deviation} = \frac{\text{actual\_price} - \text{predicted\_price}}{\text{predicted\_price}} \times 100"
        )
        st.markdown(
            """
            Computed strictly out-of-sample across `12,957` non-test listings (`10,670` 5-fold CV OOF + `2,287` train-only
            validation predictions—zero in-sample `final_model.joblib` leakage). Because conversion scales both
            numerator and denominator equally, **`pct_deviation` percentages remain invariant under EUR conversion**:
            - **`below_reference` (`< -15%`):** `1,682` listings (`12.98%`)
            - **`near_reference` (`[-15%, +15%]`):** `9,084` listings (`70.11%`)
            - **`above_reference` (`> +15%`):** `2,191` listings (`16.91%`)
            - **Large Deviations (`|dev| >= 30%`):** `886` listings (`6.84%`)
            """
        )
        try:
            sig_df = cached_report_csv("market_pricing_signals.csv")
            counts = (
                sig_df.groupby(["partition", "pricing_signal_label"], as_index=False)
                .size()
                .rename(columns={"size": "listing_count"})
            )
            st.dataframe(counts, use_container_width=True, hide_index=True)

            sig_eur = convert_inr_columns_to_eur(
                sig_df,
                {
                    "actual_price_inr": "actual_price_eur",
                    "predicted_price_inr": "predicted_price_eur",
                },
                drop_source=True,
            )
            sig_eur["actual_price_eur"] = sig_eur["actual_price_eur"].round(2)
            sig_eur["predicted_price_eur"] = sig_eur["predicted_price_eur"].round(2)

            st.markdown("#### Sample Non-Test Market Pricing Signals (EUR)")
            st.dataframe(
                sig_eur.head(25)[
                    [
                        "record_id",
                        "partition",
                        "brand",
                        "vehicle_age",
                        "actual_price_eur",
                        "predicted_price_eur",
                        "pct_deviation",
                        "pricing_signal_label",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                label="Download Market Pricing Signals (CSV · EUR)",
                data=sig_eur.to_csv(index=False),
                file_name="market_pricing_signals_eur.csv",
                mime="text/csv",
                key="_dl_signals_eur",
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Pricing signals CSV unavailable: {exc}")

        s1, s2 = st.columns(2)
        with s1:
            render_approved_figure(
                "price_deviation_distribution.png",
                caption="Phase 08 (OOF + Val): Distribution of percentage deviations anchored to ±15% band (currency-invariant %).",
            )
        with s2:
            render_approved_figure(
                "price_deviation_by_vehicle_age.png",
                caption="Phase 08 (OOF + Val): Relative deviation dispersion widens across older vehicle cohorts (currency-invariant %).",
            )

        render_caution(
            "Model-Estimated Signals Are Not Verified Market Valuations",
            "A 'below_reference' signal does not prove a bargain or arbitrage opportunity—it may reflect "
            "unobserved body damage, accident history, pending repairs, or regional pricing differences.",
        )

    render_takeaway(
        "Unsupervised clustering cleanly segments budget, diesel-utility, and luxury-automatic cohorts "
        "without target leakage, while matched brand checks and out-of-sample ±15% bands powered by the "
        "selected XGBoost model (chosen ahead of SVR RBF, Random Forest, and CatBoost) provide "
        "principled—strictly non-causal—EUR resale screening context.",
        source_ref="Phase 08 · reports/clustering_report.md, age_price_report.md, brand_resale_report.md & market_pricing_report.md",
    )
