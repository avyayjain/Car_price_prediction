"""Chapter 09 — Market Intelligence (Clustering, Age, Brand & Price Signals)."""

from __future__ import annotations

import streamlit as st

from app.components.charts import (
    build_age_curve_chart,
    build_brand_resale_chart,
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


def render() -> None:
    """Render Chapter 09."""
    render_chapter_header(
        get_chapter_meta(9),
        "Translating non-test predictions and unsupervised vehicle specs into four practical market "
        "intelligence pillars: segment clustering, cross-sectional age curves, brand comparison, and ±15% pricing signals.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Spec Clusters (k=3)",
                "₹5.0L – ₹17.5L",
                "Non-Test",
                "MiniBatchKMeans Silhouette 0.4703",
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
            "Target price was overlaid purely post-hoc to profile segment economics."
        )
        try:
            clus_df = cached_report_csv("cluster_profiles.csv")
            st.dataframe(
                clus_df[
                    [
                        "cluster_id",
                        "descriptive_segment_label",
                        "n_vehicles",
                        "share_pct",
                        "median_vehicle_age",
                        "median_km_driven",
                        "median_max_power",
                        "post_hoc_median_selling_price_inr",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Cluster profile CSV unavailable: {exc}")

        c1, c2 = st.columns(2)
        with c1:
            render_approved_figure(
                "cluster_price_profiles.png",
                caption="Phase 08: Post-hoc selling_price distributions across the 3 spec-driven clusters.",
            )
        with c2:
            render_approved_figure(
                "cluster_visualization.png",
                caption="Phase 08: Illustrative 2D PCA projection (not proof of hard geometric cluster separation).",
            )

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
            st.markdown(
                "#### Observed Age-Band Summary (`median_ci95_*` = Bootstrap 95% CI; `q25/q75` = Quartiles)"
            )
            st.dataframe(
                band_df[
                    [
                        "age_or_group",
                        "n_cars",
                        "median_price_inr",
                        "median_ci95_low_inr",
                        "median_ci95_high_inr",
                        "q25_price_inr",
                        "q75_price_inr",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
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
            st.markdown(
                "#### High-Support Brands Kept Observational (`< 40%` Mainstream Spec Overlap)"
            )
            st.dataframe(
                obs_lux[
                    [
                        "brand",
                        "n_cars",
                        "matched_reference_coverage_pct",
                        "observed_median_price_inr",
                        "median_vehicle_age",
                        "median_max_power",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Brand resale CSV unavailable: {exc}")

        render_approved_figure(
            "brand_adjusted_price_comparison.png",
            caption="Phase 08: Unadjusted observed brand medians vs. valid matched-spec counterfactual estimates (non-causal).",
        )

    with t_sig:
        st.markdown("#### Model-Estimated Price Deviation Formula & `±15%` Reference Band")
        st.latex(
            r"\text{pct\_deviation} = \frac{\text{actual\_price} - \text{predicted\_price}}{\text{predicted\_price}} \times 100"
        )
        st.markdown(
            """
            Computed strictly out-of-sample across `12,957` non-test listings (`10,670` 5-fold CV OOF + `2,287` train-only
            validation predictions—zero in-sample `final_model.joblib` leakage):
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
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Pricing signals CSV unavailable: {exc}")

        s1, s2 = st.columns(2)
        with s1:
            render_approved_figure(
                "price_deviation_distribution.png",
                caption="Phase 08 (OOF + Val): Distribution of percentage deviations anchored to ±15% band.",
            )
        with s2:
            render_approved_figure(
                "price_deviation_by_vehicle_age.png",
                caption="Phase 08 (OOF + Val): Relative deviation dispersion widens across older vehicle cohorts.",
            )

        render_caution(
            "Model-Estimated Signals Are Not Verified Market Valuations",
            "A 'below_reference' signal does not prove a bargain or arbitrage opportunity—it may reflect "
            "unobserved body damage, accident history, pending repairs, or regional pricing differences.",
        )

    render_takeaway(
        "Unsupervised clustering cleanly segments budget, diesel-utility, and luxury-automatic cohorts "
        "without target leakage, while matched brand checks and out-of-sample ±15% bands provide "
        "principled—strictly non-causal—resale screening context.",
        source_ref="Phase 08 · reports/clustering_report.md, age_price_report.md, brand_resale_report.md & market_pricing_report.md",
    )
