"""Chapter 05 — Feature Engineering & Preprocessing Experiments."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import render_approved_figure
from app.components.metric_cards import (
    MetricCardSpec,
    render_caution,
    render_metric_strip,
    render_takeaway,
)
from app.components.navigation import get_chapter_meta
from app.components.presentation_header import render_chapter_header


def render() -> None:
    """Render Chapter 05."""
    render_chapter_header(
        get_chapter_meta(5),
        "Evaluating 6 domain-engineered features, 10 preprocessing configurations, univariate "
        "selectors, and numerical PCA inside training folds—then testing empirically whether complexity helps.",
    )

    render_metric_strip(
        [
            MetricCardSpec(
                "Candidate Features", "6", "5-Fold CV", "Inside fold-safe DomainFeatureEngineer"
            ),
            MetricCardSpec(
                "Prep Configurations",
                "10 (A–J)",
                "5-Fold CV",
                "Scalers, clipping, rare-OHE, imputation",
            ),
            MetricCardSpec(
                "PCA 95% Variance", "5 of 6", "5-Fold CV", "Base numeric dims barely compress"
            ),
            MetricCardSpec(
                "Selected Config",
                "config_a_baseline",
                "Validation",
                "167 cols (11 raw predictors + OHE)",
            ),
        ]
    )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    t_fe, t_prep, t_sel = st.tabs(
        ["Candidate Engineered Features", "Preprocessing Configs (A–J)", "Feature Selection & PCA"]
    )

    with t_fe:
        st.markdown("#### Six Candidate Domain Features Evaluated Inside `DomainFeatureEngineer`")
        fe_df = pd.DataFrame(
            [
                {
                    "Feature": "km_per_year",
                    "Formula": "km_driven / vehicle_age (NaN if age==0)",
                    "Train Skewness": "37.51",
                    "Purpose": "Annualized usage intensity",
                },
                {
                    "Feature": "log1p_km_driven",
                    "Formula": "log1p(km_driven)",
                    "Train Skewness": "-1.00 (from 31.30)",
                    "Purpose": "Compress odometer right tail",
                },
                {
                    "Feature": "log1p_engine",
                    "Formula": "log1p(engine)",
                    "Train Skewness": "0.69 (from 1.68)",
                    "Purpose": "Compress engine cc skew",
                },
                {
                    "Feature": "log1p_max_power",
                    "Formula": "log1p(max_power)",
                    "Train Skewness": "0.75 (from 2.43)",
                    "Purpose": "Compress BHP right tail",
                },
                {
                    "Feature": "age_x_km",
                    "Formula": "vehicle_age * km_driven",
                    "Train Skewness": "9.71",
                    "Purpose": "Joint age × mileage wear term",
                },
                {
                    "Feature": "power_to_engine_ratio",
                    "Formula": "max_power / engine",
                    "Train Skewness": "0.28",
                    "Purpose": "Specific power output (BHP/cc)",
                },
            ]
        )
        st.dataframe(fe_df, use_container_width=True, hide_index=True)
        render_approved_figure(
            "phase05_engineered_distributions.png",
            caption="Phase 05 (train.csv only): Distributions of raw vs. log1p-compressed and ratio candidate features.",
        )

    with t_prep:
        st.markdown(
            "Ten preprocessing pipelines (`config_a` through `config_j`) evaluated imputation "
            "(median numeric, `most_frequent` vs `'Unknown'` categorical), missingness indicators, "
            "`StandardScaler` vs `RobustScaler`, rare-category OHE (`min_frequency=20`, reducing ~160 cols "
            "to ~94 cols), and fold-fitted `1%–99%` quantile clipping."
        )
        render_approved_figure(
            "phase05_preprocessing_dims.png",
            caption="Phase 05: Output dimensionality across preprocessing configurations inside 5-fold CV.",
        )

    with t_sel:
        c1, c2 = st.columns(2)
        with c1:
            render_approved_figure(
                "phase05_feature_selection_stability.png",
                caption="Phase 05: 5-fold Jaccard stability across VarianceThreshold, f_regression, and mutual_info_regression.",
            )
        with c2:
            render_approved_figure(
                "phase05_pca_explained_variance.png",
                caption="Phase 05: Numeric PCA explained variance (95% threshold still retains 5 of 6 base dimensions).",
            )

    render_caution(
        "Experimental Candidates vs. Final Locked Pipeline",
        "Not every engineered feature or selector improved validation accuracy. Because tree ensembles "
        "handle monotonic feature scaling natively and rare luxury indicators carry strong price "
        "signal, controlled Phase 06–07 benchmarking selected clean `config_a_baseline` (median "
        "numeric imputation + standard OneHotEncoder on the 11 raw predictors = 167 columns) over "
        "engineered, rare-grouped, or PCA-compressed variants.",
    )

    render_takeaway(
        "Feature engineering and PCA benefited linear/SVR baselines, whereas gradient-boosted "
        "trees performed best on raw unclipped `config_a_baseline` without sacrificing rare-brand indicators.",
        source_ref="Phase 05 · reports/feature_engineering_report.md, preprocessing_experiments.md & dimensionality_reduction_report.md",
    )
