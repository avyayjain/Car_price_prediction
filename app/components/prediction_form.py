"""Stateful Live Price Prediction form, dependent Brand-Model controls, and EUR result panel."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, MutableMapping
from typing import Any

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_top4_prediction_comparison_chart,
    cached_comparison_registry,
    cached_integrity_status,
    cached_load_final_model,
    cached_reference_schema,
)
from app.components.metric_cards import render_caution
from cardekho.app_validation import (
    PredictionResult,
    Top4ComparisonResult,
    build_input_df_from_summary,
    compare_top4_models,
    format_eur,
    get_models_for_brand,
    predict_vehicle_price,
    resolve_brand_model_selection,
    validate_vehicle_inputs,
)
from cardekho.currency import CURRENCY_CONFIG, EXCHANGE_RATE_DISCLOSURE, INDIAN_MARKET_ORIGIN_NOTE

DEFAULT_ASKING_PRICE_EUR = 5000

PRED_STATE_KEYS = (
    "pred_brand",
    "pred_model",
    "pred_vehicle_age",
    "pred_km_driven",
    "pred_seller_type",
    "pred_fuel_type",
    "pred_transmission_type",
    "pred_mileage",
    "pred_engine",
    "pred_max_power",
    "pred_seats",
    "pred_asking_price",
    "pred_use_asking",
    "pred_last_result",
)


def _get_default_inputs(reference_schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return clean default form inputs anchored to the primary Maruti Swift preset."""
    presets = reference_schema.get("sample_presets", [])
    if presets:
        return dict(presets[0]["inputs"])

    brands = reference_schema.get("brands", ["Maruti"])
    brand = brands[0]
    models = get_models_for_brand(brand, reference_schema)
    model = models[0] if models else "Swift"
    return {
        "brand": brand,
        "model": model,
        "vehicle_age": 5,
        "km_driven": 45000,
        "seller_type": "Dealer",
        "fuel_type": "Petrol",
        "transmission_type": "Manual",
        "mileage": 20.4,
        "engine": 1197,
        "max_power": 81.8,
        "seats": 5,
    }


def init_prediction_state(
    state: MutableMapping[str, Any],
    reference_schema: Mapping[str, Any],
) -> str | None:
    """Initialize Live Price Prediction session keys if unset and reconcile brand-model state."""
    defaults = _get_default_inputs(reference_schema)
    key_map = {
        "pred_brand": defaults["brand"],
        "pred_model": defaults["model"],
        "pred_vehicle_age": int(defaults["vehicle_age"]),
        "pred_km_driven": int(defaults["km_driven"]),
        "pred_seller_type": defaults["seller_type"],
        "pred_fuel_type": defaults["fuel_type"],
        "pred_transmission_type": defaults["transmission_type"],
        "pred_mileage": float(defaults["mileage"]),
        "pred_engine": int(defaults["engine"]),
        "pred_max_power": float(defaults["max_power"]),
        "pred_seats": int(defaults["seats"]),
        "pred_asking_price": DEFAULT_ASKING_PRICE_EUR,
        "pred_use_asking": False,
        "pred_last_result": None,
    }
    for k, v in key_map.items():
        if k not in state:
            state[k] = v
    return sync_brand_model_state(state, reference_schema)


def sync_brand_model_state(
    state: MutableMapping[str, Any],
    reference_schema: Mapping[str, Any],
) -> str | None:
    """Ensure ``pred_model`` is compatible with ``pred_brand`` and return reset notice."""
    brand = str(state["pred_brand"]) if "pred_brand" in state else ""
    current_model = state["pred_model"] if "pred_model" in state else None
    resolved_model, was_reset, note = resolve_brand_model_selection(
        brand,
        str(current_model) if current_model is not None else None,
        reference_schema,
    )
    if was_reset and resolved_model:
        state["pred_model"] = resolved_model
        state["pred_last_result"] = None
    return note


def apply_inputs_to_state(
    state: MutableMapping[str, Any],
    inputs: Mapping[str, Any],
) -> None:
    """Populate form state from a preset or reference model profile."""
    state["pred_brand"] = str(inputs["brand"])
    state["pred_model"] = str(inputs["model"])
    state["pred_vehicle_age"] = int(inputs["vehicle_age"])
    state["pred_km_driven"] = int(inputs["km_driven"])
    state["pred_seller_type"] = str(inputs["seller_type"])
    state["pred_fuel_type"] = str(inputs["fuel_type"])
    state["pred_transmission_type"] = str(inputs["transmission_type"])
    state["pred_mileage"] = float(inputs["mileage"])
    state["pred_engine"] = int(inputs["engine"])
    state["pred_max_power"] = float(inputs["max_power"])
    state["pred_seats"] = int(inputs["seats"])
    state["pred_last_result"] = None


def reset_prediction_state(
    state: MutableMapping[str, Any],
    reference_schema: Mapping[str, Any],
) -> None:
    """Restore all prediction inputs and cleared output back to clean initial defaults."""
    defaults = _get_default_inputs(reference_schema)
    apply_inputs_to_state(state, defaults)
    state["pred_asking_price"] = DEFAULT_ASKING_PRICE_EUR
    state["pred_use_asking"] = False
    state["pred_last_result"] = None


def _apply_selected_model_profile(reference_schema: Mapping[str, Any]) -> None:
    """Callback to populate median specs for the currently selected Brand and Model."""
    brand = str(st.session_state["pred_brand"]) if "pred_brand" in st.session_state else ""
    model = str(st.session_state["pred_model"]) if "pred_model" in st.session_state else ""
    prof_key = f"{brand}||{model}"
    prof = reference_schema["model_profiles"].get(prof_key)
    if prof is not None:
        apply_inputs_to_state(st.session_state, prof)


def _apply_preset_inputs(inputs: Mapping[str, Any]) -> None:
    """Callback to apply a quick sample preset before widget instantiation."""
    apply_inputs_to_state(st.session_state, inputs)


def _handle_reset_inputs(reference_schema: Mapping[str, Any]) -> None:
    """Callback to reset all prediction form inputs before widget instantiation."""
    reset_prediction_state(st.session_state, reference_schema)


def build_prediction_download_payload(result: PredictionResult) -> str:
    """Serialize a EUR valuation summary JSON payload with ECB exchange-rate metadata."""
    payload: dict[str, Any] = {
        "model_experiment_id": "P07-TUNED-XGB-T012",
        "display_currency": CURRENCY_CONFIG.display_currency,
        "predicted_selling_price_eur": round(result.predicted_price_eur, 2),
        "formatted_price_eur": result.formatted_price_eur,
        "asking_price_eur": (
            round(result.asking_price_eur, 2) if result.asking_price_eur is not None else None
        ),
        "pct_deviation": (
            round(result.pct_deviation, 2) if result.pct_deviation is not None else None
        ),
        "pricing_signal_label": result.pricing_signal_label,
        "vehicle_inputs": result.input_summary,
        "exchange_rate": {
            "base_currency": CURRENCY_CONFIG.base_currency,
            "display_currency": CURRENCY_CONFIG.display_currency,
            "inr_per_eur": CURRENCY_CONFIG.inr_per_eur,
            "source": CURRENCY_CONFIG.source,
            "effective_date": CURRENCY_CONFIG.effective_date,
        },
        "market_origin_note": INDIAN_MARKET_ORIGIN_NOTE,
    }
    return json.dumps(payload, indent=2)


def _format_signed_eur_diff(diff_eur: float) -> str:
    """Format a signed EUR monetary difference cleanly without negative zero."""
    if abs(diff_eur) < 0.005:
        return format_eur(0.0, decimals=2)
    formatted = format_eur(abs(diff_eur), decimals=2)
    return f"+{formatted}" if diff_eur > 0 else f"-{formatted}"


def build_top4_comparison_table(comparison: Top4ComparisonResult) -> pd.DataFrame:
    """Format Top4ComparisonResult into the presentation comparison dataframe."""
    rows: list[dict[str, str]] = []
    for entry in comparison.entries:
        if (
            entry.is_available
            and entry.abs_diff_eur is not None
            and entry.pct_diff_vs_xgb is not None
        ):
            diff_eur_str = (
                "Reference (€0.00)"
                if entry.is_final_selected
                else _format_signed_eur_diff(entry.abs_diff_eur)
            )
            diff_pct_str = "0.00%" if entry.is_final_selected else f"{entry.pct_diff_vs_xgb:+.2f}%"
            status_str = entry.model_status
        else:
            diff_eur_str = "Unavailable"
            diff_pct_str = "Unavailable"
            status_str = f"{entry.model_status} (Unavailable)"

        rows.append(
            {
                "Model": entry.display_name,
                "Predicted Price (€)": entry.formatted_price_eur,
                "Diff vs. XGBoost (€)": diff_eur_str,
                "Diff vs. XGBoost (%)": diff_pct_str,
                "Model Status": status_str,
                "Explanation": entry.explanation,
            }
        )
    return pd.DataFrame(rows)


def build_top4_provenance_table(comparison: Top4ComparisonResult) -> pd.DataFrame:
    """Format verified model-artifact origin, training scope, and full SHA-256 metadata."""
    origin_labels = {
        "frozen_phase07_final_model": "Frozen Phase 07 Final Model",
        "newly_refitted_comparison_artifact_not_recovered_original": (
            "Newly Refitted Comparison Artifact (Not Original Phase 06/07 Object)"
        ),
    }
    rows: list[dict[str, str]] = []
    for entry in comparison.entries:
        if entry.is_available:
            origin_str = origin_labels.get(
                entry.artifact_origin or "",
                entry.artifact_origin or "Verified Local Artifact",
            )
            scope_str = (
                entry.training_scope.strip()
                if entry.training_scope and entry.training_scope.strip()
                else "Unspecified"
            )
            sha_str = entry.artifact_sha256 if entry.artifact_sha256 else "Unavailable"
        else:
            origin_str = "Unavailable"
            scope_str = "Not loaded"
            sha_str = "—"

        rows.append(
            {
                "Model": entry.display_name,
                "Experiment ID": entry.experiment_id,
                "Pipeline": f"{entry.preprocessing_mode} + {entry.target_transform}",
                "Training Scope": scope_str,
                "Artifact Origin": origin_str,
                "Artifact SHA-256": sha_str,
            }
        )
    return pd.DataFrame(rows)


def build_top4_provenance_html(prov_df: pd.DataFrame) -> str:
    """Render the 6-column provenance table with full wrapping and zero horizontal clipping."""
    col_widths = ("11%", "17%", "17%", "15%", "20%", "20%")
    colgroup = "".join(f"<col style='width:{w};'>" for w in col_widths)
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in prov_df.columns)

    body_rows: list[str] = []
    for _, row in prov_df.iterrows():
        cells: list[str] = []
        for idx, col in enumerate(prov_df.columns):
            val = html.escape(str(row[col]))
            if idx == 0:
                css_cls = "prov-model"
            elif idx in (1, 2):
                css_cls = "prov-code"
            elif idx == 5:
                css_cls = "prov-sha"
            else:
                css_cls = ""
            cls_attr = f" class='{css_cls}'" if css_cls else ""
            cells.append(f"<td{cls_attr}>{val}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        "<div class='provenance-table-wrap' data-testid='top4-provenance-table'>"
        "<table class='provenance-table'>"
        f"<colgroup>{colgroup}</colgroup>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _render_top4_comparison_section(result: PredictionResult) -> None:
    """Render optional collapsed-by-default Compare Top 4 Models panel."""
    with st.expander("Compare Top 4 Models", expanded=False):
        st.info(
            "**Final Selected Model: XGBoost (`P07-TUNED-XGB-T012`)** — All other candidates "
            "below are benchmark comparison models evaluated under their exact Phase 06/07 "
            "preprocessing and `log1p`/`expm1` target inverse transformation rules."
        )
        try:
            input_df = build_input_df_from_summary(result.input_summary)
            registry = cached_comparison_registry()
            comparison = compare_top4_models(result, input_df, registry)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Top 4 comparison could not be initialized cleanly: {exc}")
            return

        comp_df = build_top4_comparison_table(comparison)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.plotly_chart(
            build_top4_prediction_comparison_chart(comparison),
            use_container_width=True,
        )

        st.markdown("##### Loaded Model Provenance & Historical Benchmark Boundary")
        prov_df = build_top4_provenance_table(comparison)
        st.markdown(build_top4_provenance_html(prov_df), unsafe_allow_html=True)

        for note in comparison.comparison_notes:
            st.caption(note)

        if comparison.unavailable_count > 0:
            missing_entries = [e for e in comparison.entries if not e.is_available]
            bullets = "\n".join(
                f"- **{e.display_name} (`{e.experiment_id}`):** {e.unavailable_reason} "
                f"*{e.requirements_note}*"
                for e in missing_entries
            )
            st.warning(
                "Some benchmark model families cannot generate live predictions because validated "
                "comparison artifacts are missing or failed verification. No model is retrained, "
                "refitted, or approximated inside the Streamlit runtime:\n" + bullets
            )


def _render_prediction_output(result: PredictionResult) -> None:
    """Render formatted EUR valuation result panel, cohort context, and disclaimers."""
    st.markdown(
        "<div class='prediction-result-panel'>"
        "<div class='chapter-eyebrow'>"
        "Model-Estimated Valuation (P07-TUNED-XGB-T012 · Final Selected Model · EUR Display)"
        "</div>"
        f"<div class='prediction-price'>{html.escape(result.formatted_price_eur)} "
        f"<span style='font-size:1.15rem; font-weight:600; color:#475569;'>"
        f"({html.escape(result.formatted_compact_eur)})</span></div>"
        "<div style='color:#334155; font-size:0.93rem;'>"
        "Point estimate produced internally by the frozen <code>XGBRegressor</code> pipeline "
        "(<code>log1p</code> / <code>expm1</code>) from the 11 approved predictors and converted "
        f"to EUR at the display boundary ({html.escape(CURRENCY_CONFIG.rate_label)}). "
        "This is a statistical estimate, not a guaranteed transaction or dealer quote."
        "</div></div>",
        unsafe_allow_html=True,
    )

    if result.asking_price_eur is not None and result.pct_deviation is not None:
        sig = str(result.pricing_signal_label)
        sig_desc = {
            "below_reference": (
                "Below -15% reference band (model-estimated lower asking price — "
                "inspect condition carefully)"
            ),
            "near_reference": (
                "Within ±15% reference band (aligned with specification-based model estimate)"
            ),
            "above_reference": (
                "Above +15% reference band (asking price exceeds model point estimate by >15%)"
            ),
        }.get(sig, sig)
        st.info(
            f"**Asking Price Comparison (`{format_eur(result.asking_price_eur, decimals=0)}`):** "
            f"Deviation = `{result.pct_deviation:+.2f}%` · Signal: **`{sig}`** — {sig_desc}."
        )

    _render_top4_comparison_section(result)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Vehicle Input Summary")
        summary_rows = [
            {"Predictor": k, "Entered Value": str(v)} for k, v in result.input_summary.items()
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### Reference Cohort Error & Top Drivers")
        if result.age_band_context:
            ctx = result.age_band_context
            cohort_mae = str(ctx["formatted_test_mae_eur"])
            st.markdown(
                f"- **Relevant Age Cohort (`{ctx['age_band']}`):** Historical Test MdAPE was "
                f"**{ctx['test_mdape_pct']:.2f}%** (Test MAE **{cohort_mae}**); "
                f"non-test OOF/Val MdAPE was **{ctx['oof_val_mdape_pct']:.2f}%**. "
                "Individual vehicle dispersion varies substantially by unobserved condition "
                "and price tier."
            )
        st.markdown(
            "- **Top Global Model Drivers (Phase 08 SHAP / Permutation):** "
            "`max_power` (`0.304` log1p), `vehicle_age` (`0.244`), `engine` (`0.116`), "
            "`km_driven` (`0.047`), and `transmission_type` (`0.045`)."
        )

    st.download_button(
        label="Download Valuation Summary (JSON · EUR)",
        data=build_prediction_download_payload(result),
        file_name="cardekho_valuation_eur.json",
        mime="application/json",
        key="_download_pred_json",
    )

    render_caution(
        "Important Valuation & Market-Origin Disclaimer",
        f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE} Additionally, the CarDekho "
        "dataset does not include physical body/interior condition, accident or insurance history, "
        "service maintenance records, city/state registration location, trim-level optional "
        "equipment, or verified offline transaction prices.",
    )


def render_live_prediction_section() -> None:
    """Render the complete interactive Chapter 10 prediction form and EUR output view."""
    try:
        schema = cached_reference_schema()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load UI reference schema: {exc}")
        return

    integrity = cached_integrity_status()
    if not integrity.is_ready_for_inference:
        st.error(
            "Model artifacts could not be bootstrapped or failed SHA-256 integrity verification, "
            "so live inference and Top 4 comparison are disabled."
        )
        for err in integrity.errors:
            st.warning(err)
        st.info(
            "For local development, keep all four verified `.joblib` binaries under `models/` or "
            "set `HF_TOKEN` and `HF_REPO_ID` in a local project-root `.env` file. For Streamlit "
            "Community Cloud, set `HF_TOKEN` and `HF_REPO_ID` in App Secrets (see "
            "`docs/USER_GUIDE.md`). Chapters 01-09 and 11 remain fully interactive."
        )
        return

    reset_notice = init_prediction_state(st.session_state, schema)
    bounds = schema["numeric_bounds"]
    cat_opts = schema["categorical_options"]
    brands: list[str] = list(schema["brands"])

    st.caption(f"{EXCHANGE_RATE_DISCLOSURE} {INDIAN_MARKET_ORIGIN_NOTE}")

    # Quick Presets & Reset bar (callbacks update widget-backed state before widgets run)
    st.markdown("#### Quick Presets & Controls")
    presets = schema.get("sample_presets", [])
    ctrl_cols = st.columns([2, 2, 2, 1.4])
    for idx, preset in enumerate(presets[:3]):
        with ctrl_cols[idx]:
            st.button(
                preset["label"],
                key=f"_preset_btn_{idx}",
                on_click=_apply_preset_inputs,
                args=(preset["inputs"],),
                use_container_width=True,
            )
    with ctrl_cols[3]:
        st.button(
            "Reset Inputs",
            key="_reset_pred_btn",
            on_click=_handle_reset_inputs,
            args=(schema,),
            use_container_width=True,
        )

    st.markdown("<div class='section-spacer'></div>", unsafe_allow_html=True)

    # Dependent Brand -> Model selector (already reconciled before widgets are instantiated)
    st.markdown("#### 1. Vehicle Identity (Dependent Brand & Model Selection)")
    id_c1, id_c2, id_c3 = st.columns([2.2, 2.2, 1.6])
    with id_c1:
        selected_brand = st.selectbox(
            "Brand",
            options=brands,
            key="pred_brand",
            help="Selecting a brand filters available models to verified dataset pairs.",
        )

    valid_models = get_models_for_brand(selected_brand, schema)

    with id_c2:
        st.selectbox(
            "Model",
            options=valid_models,
            key="pred_model",
            help="Only models paired with the chosen brand in non-test reference data are listed.",
        )

    with id_c3:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "Fill Typical Specs",
            key="_fill_model_profile_btn",
            on_click=_apply_selected_model_profile,
            args=(schema,),
            use_container_width=True,
            help="Populate medians for this model (age, engine, power, mileage, fuel, gear).",
        )

    if reset_notice:
        st.info(reset_notice)

    st.markdown("#### 2. Usage, Powertrain & Technical Specifications")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        age_max = int(bounds["vehicle_age"]["max"])
        age_med = int(bounds["vehicle_age"]["median"])
        st.number_input(
            "Vehicle Age (years)",
            min_value=-1,
            max_value=50,
            step=1,
            key="pred_vehicle_age",
            help=f"Observed range: 0 to {age_max} years (median {age_med}).",
        )
        km_p01 = int(bounds["km_driven"]["p01"])
        km_p99 = int(bounds["km_driven"]["p99"])
        st.number_input(
            "Kilometres Driven (km)",
            min_value=-1000,
            max_value=6_000_000,
            step=1000,
            key="pred_km_driven",
            help=f"Typical 1%-99% range: {km_p01:,}–{km_p99:,} km.",
        )
        st.selectbox(
            "Seller Type",
            options=list(cat_opts["seller_type"]),
            key="pred_seller_type",
        )
        st.selectbox(
            "Number of Seats",
            options=[int(s) for s in cat_opts["seats"]],
            key="pred_seats",
        )

    with col_b:
        st.selectbox(
            "Fuel Type",
            options=list(cat_opts["fuel_type"]),
            key="pred_fuel_type",
        )
        st.selectbox(
            "Transmission Type",
            options=list(cat_opts["transmission_type"]),
            key="pred_transmission_type",
        )
        mil_p01 = bounds["mileage"]["p01"]
        mil_p99 = bounds["mileage"]["p99"]
        st.number_input(
            "Mileage (km/l or km/kg)",
            min_value=0.0,
            max_value=70.0,
            step=0.2,
            format="%.2f",
            key="pred_mileage",
            help=f"Observed 1%-99% range: {mil_p01:.1f}–{mil_p99:.1f}.",
        )

    with col_c:
        eng_p01 = int(bounds["engine"]["p01"])
        eng_p99 = int(bounds["engine"]["p99"])
        st.number_input(
            "Engine Capacity (cc)",
            min_value=0,
            max_value=9000,
            step=50,
            key="pred_engine",
            help=f"Observed 1%-99% range: {eng_p01:,}–{eng_p99:,} cc.",
        )
        pwr_p01 = bounds["max_power"]["p01"]
        pwr_p99 = bounds["max_power"]["p99"]
        st.number_input(
            "Maximum Power (BHP)",
            min_value=0.0,
            max_value=1200.0,
            step=2.0,
            format="%.1f",
            key="pred_max_power",
            help=f"Observed 1%-99% range: {pwr_p01:.1f}–{pwr_p99:.1f} BHP.",
        )
        use_asking = st.checkbox(
            "Compare with a seller's asking price (optional)",
            key="pred_use_asking",
        )
        asking_val_eur: float | None = None
        if use_asking:
            asking_val_eur = float(
                st.number_input(
                    "Seller Asking Price (EUR)",
                    min_value=100,
                    max_value=1_000_000,
                    step=100,
                    key="pred_asking_price",
                )
            )

    payload = {
        "brand": st.session_state["pred_brand"],
        "model": st.session_state["pred_model"],
        "vehicle_age": st.session_state["pred_vehicle_age"],
        "km_driven": st.session_state["pred_km_driven"],
        "seller_type": st.session_state["pred_seller_type"],
        "fuel_type": st.session_state["pred_fuel_type"],
        "transmission_type": st.session_state["pred_transmission_type"],
        "mileage": st.session_state["pred_mileage"],
        "engine": st.session_state["pred_engine"],
        "max_power": st.session_state["pred_max_power"],
        "seats": st.session_state["pred_seats"],
    }

    validation = validate_vehicle_inputs(payload, schema)

    if not validation.is_valid:
        for err in validation.errors:
            st.error(err)
    elif validation.warnings:
        for warn in validation.warnings:
            st.warning(warn)

    predict_clicked = st.button(
        "Estimate Selling Price (EUR)",
        type="primary",
        disabled=not validation.is_valid,
        use_container_width=True,
        key="_run_predict_btn",
    )

    if predict_clicked and validation.is_valid and validation.cleaned_df is not None:
        try:
            model, _, _ = cached_load_final_model()
            result = predict_vehicle_price(
                model,
                validation.cleaned_df,
                warnings=validation.warnings,
                asking_price_eur=asking_val_eur,
            )
            st.session_state["pred_last_result"] = result
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed safely: {exc}")
            st.session_state["pred_last_result"] = None

    last_result = (
        st.session_state["pred_last_result"] if "pred_last_result" in st.session_state else None
    )
    if isinstance(last_result, PredictionResult):
        _render_prediction_output(last_result)
