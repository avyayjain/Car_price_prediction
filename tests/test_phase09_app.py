"""Phase 09 tests for artifact integrity, EUR currency display, validation, and AppTest UI."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from app.components.charts import (
    build_age_curve_chart,
    build_brand_resale_chart,
    build_cv_benchmark_chart,
    build_optuna_history_chart,
    build_price_distribution_chart,
    build_top4_phase06_comparison_chart,
    build_top4_prediction_comparison_chart,
)
from app.components.navigation import (
    MAX_CHAPTER_INDEX,
    MODE_EXPLORE,
    MODE_PRESENTATION,
    NAV_FOCUS_KEY,
    NAV_INDEX_KEY,
    NAV_MODE_KEY,
    go_home,
    init_navigation_state,
    next_chapter,
    open_predictor,
    prev_chapter,
    select_chapter,
    set_navigation_mode,
    start_presentation,
    toggle_focus_mode,
)
from app.components.prediction_form import (
    DEFAULT_ASKING_PRICE_EUR,
    build_prediction_download_payload,
    build_top4_comparison_table,
    build_top4_provenance_html,
    build_top4_provenance_table,
    init_prediction_state,
    reset_prediction_state,
    sync_brand_model_state,
)
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVR
from streamlit.testing.v1 import AppTest

from cardekho.app_data import (
    APPROVED_REPORT_SCHEMAS,
    EXPECTED_FINAL_METADATA_SHA256,
    EXPECTED_FINAL_MODEL_SHA256,
    EXPECTED_SELECTION_LOCK_SHA256,
    ArtifactIntegrityError,
    assert_non_test_path,
    compute_file_sha256,
    get_figure_path,
    load_approved_report_csv,
    load_comparison_model_registry,
    load_final_model_verified,
    load_reference_schema,
    verify_artifact_integrity,
)
from cardekho.app_validation import (
    APPROVED_PREDICTOR_COLUMNS,
    PredictionResult,
    Top4ComparisonResult,
    build_input_df_from_summary,
    compare_top4_models,
    predict_vehicle_price,
    resolve_brand_model_selection,
    validate_vehicle_inputs,
)
from cardekho.cleaning_rules import (
    CATEGORICAL_DOMAIN_COLUMNS,
    DOMAIN_FEATURE_COLUMNS,
)
from cardekho.comparison_artifacts import (
    ARTIFACT_ORIGIN_LABEL,
    CAT_T022_PARAMS,
    RF_T023_PARAMS,
    TEST_DATA_INTEGRITY_STATEMENT,
    TRAINING_SCOPE_LABEL,
    get_benchmark_comparison_build_specs,
    refit_and_save_comparison_artifacts,
)
from cardekho.config import load_config
from cardekho.currency import (
    CURRENCY_CONFIG,
    EXCHANGE_RATE_DISCLOSURE,
    INDIAN_MARKET_ORIGIN_NOTE,
    convert_eur_to_inr,
    convert_inr_columns_to_eur,
    convert_inr_series_to_eur,
    convert_inr_to_eur,
    format_eur,
    format_eur_compact,
    format_inr_as_eur,
    format_inr_as_eur_compact,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec, _catboost_base_params
from cardekho.modeling import build_model_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _local_comparison_binaries_present() -> bool:
    """Return True iff all gitignored local Option A comparison binaries & metadata exist."""
    comp_dir = REPO_ROOT / "models" / "comparison"
    return all(
        (comp_dir / build.artifact_filename).exists()
        and (comp_dir / f"{Path(build.artifact_filename).stem}_metadata.json").exists()
        for build in get_benchmark_comparison_build_specs()
    )


class _SyntheticPredictor:
    """Minimal read-only synthetic estimator exposing .predict() without fitting."""

    feature_names_in_ = np.asarray(DOMAIN_FEATURE_COLUMNS, dtype=object)

    def __init__(self, output_value: float = 525_000.0) -> None:
        self._output_value = output_value

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert list(df.columns) == list(DOMAIN_FEATURE_COLUMNS)
        return np.full(len(df), self._output_value, dtype=np.float64)


def _valid_synthetic_payload() -> dict[str, Any]:
    return {
        "brand": "Maruti",
        "model": "Swift",
        "vehicle_age": 5,
        "km_driven": 45_000,
        "seller_type": "Dealer",
        "fuel_type": "Petrol",
        "transmission_type": "Manual",
        "mileage": 20.4,
        "engine": 1197,
        "max_power": 81.8,
        "seats": 5,
    }


def _collect_rendered_ui_text(at: AppTest) -> str:
    """Collect visible markdown, caption, info, error, and metric text from an AppTest run."""
    parts: list[str] = []
    for elem in at.markdown:
        parts.append(str(elem.value))
    for elem in at.caption:
        parts.append(str(elem.value))
    for elem in at.info:
        parts.append(str(elem.value))
    for elem in at.warning:
        parts.append(str(elem.value))
    for elem in at.metric:
        parts.append(f"{elem.label} {elem.value} {elem.delta}")
    return "\n".join(parts)


def test_central_currency_configuration_single_source_of_truth() -> None:
    """Verify ECB rate metadata is centralized in currency.py and UI contains zero INR symbols."""
    assert CURRENCY_CONFIG.base_currency == "INR"
    assert CURRENCY_CONFIG.display_currency == "EUR"
    assert CURRENCY_CONFIG.currency_symbol == "€"
    assert CURRENCY_CONFIG.inr_per_eur == pytest.approx(100.427)
    assert CURRENCY_CONFIG.effective_date == "4 December 2026"
    assert CURRENCY_CONFIG.iso_date == "2026-12-04"
    assert "European Central Bank" in CURRENCY_CONFIG.source
    assert "1 EUR = 100.427 INR" in EXCHANGE_RATE_DISCLOSURE
    assert "4 December 2026" in EXCHANGE_RATE_DISCLOSURE
    assert "historical Indian used-car listings" in INDIAN_MARKET_ORIGIN_NOTE

    # Ensure literal 100.427 exists strictly in src/cardekho/currency.py across src/ and app/
    currency_path = (REPO_ROOT / "src" / "cardekho" / "currency.py").resolve()
    code_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "app").rglob("*.py"))
    for py_file in code_files:
        text = py_file.read_text(encoding="utf-8")
        if py_file.resolve() != currency_path:
            assert "100.427" not in text, (
                f"Hardcoded exchange rate found outside currency.py in {py_file}"
            )

    # Ensure UI modules contain zero ₹ symbols or Lakh/Crore currency labels
    ui_files = list((REPO_ROOT / "app").rglob("*.py")) + [
        REPO_ROOT / "src" / "cardekho" / "app_data.py",
        REPO_ROOT / "src" / "cardekho" / "app_validation.py",
        currency_path,
    ]
    for ui_file in ui_files:
        text = ui_file.read_text(encoding="utf-8")
        assert "\u20b9" not in text, f"Unexpected '₹' symbol found in {ui_file}"
        assert "Lakh" not in text, f"Unexpected 'Lakh' label found in {ui_file}"
        assert "Crore" not in text, f"Unexpected 'Crore' label found in {ui_file}"


def test_inr_to_eur_conversion_and_formatting() -> None:
    """Verify exact INR-to-EUR conversions, edge cases, Series/DataFrame helpers, and EUR labels."""
    assert convert_inr_to_eur(90_195.75) == pytest.approx(90_195.75 / 100.427)
    assert convert_inr_to_eur(556_000.0) == pytest.approx(556_000.0 / 100.427)
    assert convert_inr_to_eur(0.0) == 0.0

    neg_zero = convert_inr_to_eur(-0.0)
    assert neg_zero == 0.0
    assert math.copysign(1.0, neg_zero) > 0.0

    neg_val = convert_inr_to_eur(-125_000.0)
    assert neg_val == pytest.approx(-125_000.0 / 100.427)

    roundtrip = convert_eur_to_inr(convert_inr_to_eur(640_000.0))
    assert roundtrip == pytest.approx(640_000.0)

    for bad_input in (True, False, float("nan"), float("inf"), float("-inf"), "bad", None):
        with pytest.raises(ValueError):
            convert_inr_to_eur(bad_input)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        convert_inr_to_eur(1000.0, rate=0.0)

    # Formatting checks
    assert format_eur(898.1225) == "€898.12"
    assert format_eur(5536.36, decimals=0) == "€5,536"
    assert format_eur(-1244.68, decimals=0) == "-€1,245"
    assert format_eur(-0.0, decimals=2) == "€0.00"
    assert format_eur(-0.001, decimals=0) == "€0"
    assert format_eur_compact(898.12) == "€898"
    assert format_eur_compact(5_536.36) == "€5.54k"
    assert format_eur_compact(393_320.52) == "€393.32k"
    assert format_eur_compact(1_250_000.0) == "€1.25M"
    assert format_eur_compact(-5_536.36) == "-€5.54k"
    assert format_inr_as_eur(90_195.75, decimals=2) == "€898.12"
    assert format_inr_as_eur_compact(556_000.0) == "€5.54k"

    # Series & DataFrame conversion helpers
    s = pd.Series([100_427.0, -0.0, float("nan"), -200_854.0])
    s_eur = convert_inr_series_to_eur(s)
    assert s_eur.iloc[0] == pytest.approx(1000.0)
    assert s_eur.iloc[1] == 0.0
    assert math.copysign(1.0, float(s_eur.iloc[1])) > 0.0
    assert np.isnan(s_eur.iloc[2])
    assert s_eur.iloc[3] == pytest.approx(-2000.0)

    with pytest.raises(ValueError):
        convert_inr_series_to_eur(pd.Series([True, False]))
    with pytest.raises(ValueError):
        convert_inr_series_to_eur(pd.Series([100.0, float("inf")]))

    df_in = pd.DataFrame({"price_inr": [100_427.0, 200_854.0], "pct_deviation": [12.5, -18.0]})
    df_out = convert_inr_columns_to_eur(df_in, {"price_inr": "price_eur"}, drop_source=True)
    assert "price_inr" not in df_out.columns
    assert list(df_out["price_eur"]) == pytest.approx([1000.0, 2000.0])
    assert list(df_out["pct_deviation"]) == pytest.approx([12.5, -18.0])


def test_artifact_integrity_and_locked_model_hashes_unchanged() -> None:
    """Verify Phase 07 model, metadata, and lock SHA-256 hashes remain untouched."""
    report = verify_artifact_integrity(REPO_ROOT)
    assert report.is_ready_for_inference
    assert report.model_sha256 == EXPECTED_FINAL_MODEL_SHA256
    assert report.metadata_sha256 == EXPECTED_FINAL_METADATA_SHA256
    assert report.lock_sha256 == EXPECTED_SELECTION_LOCK_SHA256
    assert report.experiment_id == "P07-TUNED-XGB-T012"

    model, metadata, _ = load_final_model_verified(REPO_ROOT)
    assert metadata["experiment_id"] == "P07-TUNED-XGB-T012"
    assert list(model.feature_names_in_) == list(APPROVED_PREDICTOR_COLUMNS)
    assert len(APPROVED_PREDICTOR_COLUMNS) == 11


def test_artifact_integrity_detects_missing_and_tampered_files(tmp_path: Path) -> None:
    """Verify integrity check fails cleanly on missing or corrupted artifacts."""
    models_dir = tmp_path / "models"
    configs_dir = tmp_path / "configs"
    models_dir.mkdir(parents=True)
    configs_dir.mkdir(parents=True)

    shutil.copy2(
        REPO_ROOT / "models" / "final_model_metadata.json",
        models_dir / "final_model_metadata.json",
    )
    shutil.copy2(
        REPO_ROOT / "models" / "model_selection_lock.json",
        models_dir / "model_selection_lock.json",
    )
    shutil.copy2(
        REPO_ROOT / "configs" / "app_reference_schema.json",
        configs_dir / "app_reference_schema.json",
    )

    missing_report = verify_artifact_integrity(tmp_path)
    assert not missing_report.is_ready_for_inference
    assert not missing_report.model_exists
    with pytest.raises(FileNotFoundError):
        load_final_model_verified(tmp_path)

    fake_model = models_dir / "final_model.joblib"
    fake_model.write_bytes(b"corrupted-binary")
    tampered_report = verify_artifact_integrity(tmp_path)
    assert tampered_report.model_exists
    assert not tampered_report.model_hash_verified
    with pytest.raises(ArtifactIntegrityError):
        load_final_model_verified(tmp_path)


def test_brand_model_compatibility_and_reset() -> None:
    """Verify dependent brand-model resolution resets incompatible models cleanly."""
    schema = load_reference_schema(REPO_ROOT)
    model_ok, reset_ok, note_ok = resolve_brand_model_selection("Maruti", "Swift", schema)
    assert model_ok == "Swift"
    assert not reset_ok
    assert note_ok is None

    resolved, was_reset, note = resolve_brand_model_selection("Hyundai", "Swift", schema)
    assert was_reset
    assert resolved in schema["brand_to_models"]["Hyundai"]
    assert resolved != "Swift"
    assert note is not None

    state: dict[str, Any] = {}
    init_prediction_state(state, schema)
    state["pred_brand"] = "Hyundai"
    state["pred_model"] = "Swift"
    sync_note = sync_brand_model_state(state, schema)
    assert sync_note is not None
    assert state["pred_model"] in schema["brand_to_models"]["Hyundai"]


def test_valid_and_invalid_input_validation_rules() -> None:
    """Verify valid 11-predictor schema passes and invalid/non-finite inputs are blocked."""
    schema = load_reference_schema(REPO_ROOT)
    valid = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert valid.is_valid
    assert valid.cleaned_df is not None
    assert list(valid.cleaned_df.columns) == list(APPROVED_PREDICTOR_COLUMNS)
    assert valid.cleaned_df.shape == (1, 11)

    bad_cases = [
        {"vehicle_age": -1},
        {"km_driven": -50},
        {"mileage": 0.0},
        {"engine": 0},
        {"max_power": -10.0},
        {"max_power": float("nan")},
        {"mileage": float("inf")},
        {"seats": 0},
        {"seats": 3},
        {"brand": "Hyundai", "model": "Swift"},
    ]
    for patch in bad_cases:
        payload = _valid_synthetic_payload()
        payload.update(patch)
        res = validate_vehicle_inputs(payload, schema)
        assert not res.is_valid, f"Expected failure for {patch}"
        assert res.errors

    incomplete = _valid_synthetic_payload()
    incomplete.pop("engine")
    res_missing = validate_vehicle_inputs(incomplete, schema)
    assert not res_missing.is_valid


def test_synthetic_and_real_prediction_and_eur_boundary_conversion() -> None:
    """Verify internal inference remains in INR and converts strictly once to EUR on exit."""
    schema = load_reference_schema(REPO_ROOT)
    res = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert res.cleaned_df is not None

    syn_out = predict_vehicle_price(
        _SyntheticPredictor(640_000.0),
        res.cleaned_df,
        asking_price_eur=5_000.0,
    )
    assert syn_out.predicted_price_inr == pytest.approx(640_000.0)
    expected_eur = 640_000.0 / 100.427
    assert syn_out.predicted_price_eur == pytest.approx(expected_eur)
    assert syn_out.formatted_price_eur == "€6,373"
    assert syn_out.formatted_compact_eur == "€6.37k"
    assert syn_out.asking_price_eur == pytest.approx(5_000.0)
    assert syn_out.asking_price_inr == pytest.approx(5_000.0 * 100.427)
    # Percentage deviation must be invariant between INR and EUR scales
    expected_pct_dev = ((5_000.0 - expected_eur) / expected_eur) * 100.0
    assert syn_out.pct_deviation == pytest.approx(expected_pct_dev)
    assert syn_out.pricing_signal_label == "below_reference"
    assert syn_out.age_band_context is not None
    assert syn_out.age_band_context["test_mae_eur"] == pytest.approx(81_669.34 / 100.427)
    assert syn_out.age_band_context["formatted_test_mae_eur"] == format_eur(81_669.34 / 100.427)

    # Download JSON payload preserves EUR values + metadata disclosure
    payload_json = json.loads(build_prediction_download_payload(syn_out))
    assert payload_json["display_currency"] == "EUR"
    assert payload_json["predicted_selling_price_eur"] == pytest.approx(round(expected_eur, 2))
    assert payload_json["asking_price_eur"] == pytest.approx(5_000.0)
    assert payload_json["pct_deviation"] == pytest.approx(round(expected_pct_dev, 2))
    assert payload_json["exchange_rate"]["inr_per_eur"] == pytest.approx(100.427)
    assert payload_json["exchange_rate"]["effective_date"] == "4 December 2026"

    # Providing both asking_price_inr and asking_price_eur must raise
    with pytest.raises(ValueError, match="not both"):
        predict_vehicle_price(
            _SyntheticPredictor(640_000.0),
            res.cleaned_df,
            asking_price_inr=500_000.0,
            asking_price_eur=5_000.0,
        )

    # Reject zero, negative, NaN, inf predictions
    for bad_pred in (0.0, -1500.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="non-positive|non-finite"):
            predict_vehicle_price(_SyntheticPredictor(bad_pred), res.cleaned_df)

    # Real frozen model inference check: internal INR positive & single-step EUR conversion
    real_model, _, _ = load_final_model_verified(REPO_ROOT)
    real_out = predict_vehicle_price(real_model, res.cleaned_df)
    assert np.isfinite(real_out.predicted_price_inr)
    assert real_out.predicted_price_inr > 0.0
    assert real_out.predicted_price_eur == pytest.approx(
        real_out.predicted_price_inr / CURRENCY_CONFIG.inr_per_eur
    )


def test_metric_invariance_and_chart_eur_outputs() -> None:
    """Verify non-monetary metrics stay invariant and Plotly charts expose EUR titles/axes."""
    cand_df = load_approved_report_csv("phase07_candidate_comparison.csv", project_root=REPO_ROOT)
    cand_eur = convert_inr_columns_to_eur(
        cand_df,
        {"val_mae": "val_mae_eur", "val_rmse": "val_rmse_eur"},
        drop_source=True,
    )
    assert np.allclose(cand_eur["val_r2"].to_numpy(), cand_df["val_r2"].to_numpy())
    assert np.allclose(cand_eur["val_mdape"].to_numpy(), cand_df["val_mdape"].to_numpy())
    assert np.allclose(
        cand_eur["val_mae_eur"].to_numpy(),
        cand_df["val_mae"].to_numpy() / CURRENCY_CONFIG.inr_per_eur,
    )

    sig_df = load_approved_report_csv("market_pricing_signals.csv", project_root=REPO_ROOT)
    sig_sub = sig_df.head(50)
    sig_eur = convert_inr_columns_to_eur(
        sig_sub,
        {"actual_price_inr": "actual_price_eur", "predicted_price_inr": "predicted_price_eur"},
        drop_source=True,
    )
    recomputed_inr_pct = (
        (sig_sub["actual_price_inr"] - sig_sub["predicted_price_inr"])
        / sig_sub["predicted_price_inr"]
        * 100.0
    )
    recomputed_eur_pct = (
        (sig_eur["actual_price_eur"] - sig_eur["predicted_price_eur"])
        / sig_eur["predicted_price_eur"]
        * 100.0
    )
    assert np.allclose(recomputed_eur_pct.to_numpy(), recomputed_inr_pct.to_numpy(), atol=1e-12)
    assert np.allclose(
        np.round(recomputed_eur_pct.to_numpy(), 2),
        sig_eur["pct_deviation"].to_numpy(),
        atol=1e-6,
    )

    # Check representative Plotly charts have EUR labels and zero INR / ₹ symbols
    cv_df = load_approved_report_csv("cross_validation_results.csv", project_root=REPO_ROOT)
    opt_df = load_approved_report_csv("optuna_trial_results.csv", project_root=REPO_ROOT)
    age_df = load_approved_report_csv("age_price_analysis.csv", project_root=REPO_ROOT)
    brand_df = load_approved_report_csv("brand_resale_intelligence.csv", project_root=REPO_ROOT)

    figs = [
        build_price_distribution_chart(sig_df),
        build_cv_benchmark_chart(cv_df),
        build_optuna_history_chart(opt_df),
        build_age_curve_chart(age_df, view_mode="Observed Cross-Sectional Data"),
        build_age_curve_chart(age_df, view_mode="Model-Estimated Fixed Spec"),
        build_brand_resale_chart(brand_df),
    ]
    for fig in figs:
        fig_json = fig.to_json()
        assert "\u20b9" not in fig_json
        assert "EUR" in fig_json


def test_report_csv_loaders_reject_missing_and_malformed_files(tmp_path: Path) -> None:
    """Verify all approved report CSVs load cleanly and missing/malformed CSVs raise errors."""
    for rel_path in APPROVED_REPORT_SCHEMAS:
        df = load_approved_report_csv(rel_path, project_root=REPO_ROOT)
        assert not df.empty

    with pytest.raises(FileNotFoundError):
        load_approved_report_csv("does_not_exist.csv", project_root=REPO_ROOT)

    with pytest.raises(FileNotFoundError):
        get_figure_path("nonexistent_figure.png", project_root=REPO_ROOT)

    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True)
    bad_csv = rep_dir / "cluster_profiles.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        load_approved_report_csv("cluster_profiles.csv", project_root=tmp_path)


def test_navigation_state_and_reset_controls() -> None:
    """Verify Presentation/Explore navigation transitions and prediction input reset."""
    state: dict[str, Any] = {}
    init_navigation_state(state)
    assert state[NAV_INDEX_KEY] == 0
    assert state[NAV_MODE_KEY] == MODE_PRESENTATION
    assert state[NAV_FOCUS_KEY] is False

    assert start_presentation(state) == 1
    assert next_chapter(state) == 2
    assert prev_chapter(state) == 1
    assert prev_chapter(state) == 0
    assert prev_chapter(state) == 0

    assert open_predictor(state) == 10
    assert select_chapter(state, MAX_CHAPTER_INDEX) == MAX_CHAPTER_INDEX
    assert next_chapter(state) == MAX_CHAPTER_INDEX

    assert set_navigation_mode(state, MODE_EXPLORE) == MODE_EXPLORE
    assert toggle_focus_mode(state) is True
    assert toggle_focus_mode(state) is False
    assert go_home(state) == 0

    schema = load_reference_schema(REPO_ROOT)
    init_prediction_state(state, schema)
    assert state["pred_asking_price"] == DEFAULT_ASKING_PRICE_EUR
    state["pred_vehicle_age"] = 14
    state["pred_km_driven"] = 180_000
    state["pred_last_result"] = "stale"
    reset_prediction_state(state, schema)
    assert state["pred_vehicle_age"] != 14
    assert state["pred_asking_price"] == DEFAULT_ASKING_PRICE_EUR
    assert state["pred_last_result"] is None


def test_zero_test_csv_access_and_no_training_in_app_code() -> None:
    """Verify strict governance: test.csv is never loaded and no model fitting in app code."""
    with pytest.raises(PermissionError):
        assert_non_test_path(REPO_ROOT / "data" / "processed" / "test.csv")
    with pytest.raises(PermissionError):
        load_approved_report_csv("data/processed/test.csv", project_root=REPO_ROOT)

    app_py_files = list((REPO_ROOT / "app").rglob("*.py")) + [
        REPO_ROOT / "src" / "cardekho" / "app_data.py",
        REPO_ROOT / "src" / "cardekho" / "app_validation.py",
        REPO_ROOT / "src" / "cardekho" / "currency.py",
        REPO_ROOT / "src" / "cardekho" / "model_artifact_bootstrap.py",
    ]
    for py_file in app_py_files:
        text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"fit", "fit_transform", "create_study"}, (
                    f"Forbidden training/tuning call '.{node.func.attr}()' found in {py_file}"
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "run_phase07_pipeline", (
                    f"Forbidden pipeline training call in {py_file}"
                )


def test_streamlit_apptest_navigation_and_eur_live_predictor() -> None:
    """Exercise all chapters via AppTest, verifying EUR displays, disclosures, and predictor."""
    app_path = str(REPO_ROOT / "app" / "Home.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    landing_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in landing_text
    assert "€898.12" in landing_text
    assert "100.427" in landing_text
    assert "4 December 2026" in landing_text

    # Click Start Presentation CTA on Landing -> Chapter 01
    at.button(key="_hero_start_pres").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 1

    # Walk linearly forward through all chapters 01..11 checking zero exceptions and zero ₹
    for idx in range(1, MAX_CHAPTER_INDEX):
        chapter_text = _collect_rendered_ui_text(at)
        assert "\u20b9" not in chapter_text, f"Unexpected '₹' found on Chapter {idx}"
        assert "100.427" in chapter_text, f"Missing ECB disclosure on Chapter {idx}"
        at.button(key=f"_bottom_next_{idx}").click().run()
        assert not at.exception, f"Exception advancing to Chapter {idx + 1}: {at.exception}"
        assert at.session_state[NAV_INDEX_KEY] == idx + 1

    ch11_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in ch11_text
    assert "€898.12" in ch11_text

    # Jump to Chapter 10 Live Predictor and verify EUR prediction + asking-price check
    at.button(key="_nav_btn_10").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 10
    at.checkbox(key="pred_use_asking").check().run()
    at.button(key="_run_predict_btn").click().run()
    assert not at.exception
    result = at.session_state["pred_last_result"]
    assert isinstance(result, PredictionResult)
    assert result.formatted_price_eur.startswith("€")
    assert result.asking_price_eur == pytest.approx(float(DEFAULT_ASKING_PRICE_EUR))
    pred_ui_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in pred_ui_text
    assert result.formatted_price_eur in pred_ui_text
    assert "EUR" in pred_ui_text

    # Inject invalid negative age -> Predict button must disable and show error
    at.number_input(key="pred_vehicle_age").set_value(-1).run()
    assert not at.exception
    assert len(at.error) >= 1

    # Reset inputs -> restores valid defaults and clears errors/result
    at.button(key="_reset_pred_btn").click().run()
    assert not at.exception
    assert at.session_state["pred_vehicle_age"] >= 0
    assert at.session_state["pred_asking_price"] == DEFAULT_ASKING_PRICE_EUR
    assert at.session_state["pred_last_result"] is None


def test_streamlit_apptest_typical_profile_presets_and_reset() -> None:
    """Verify Fill Typical Specs, Brand->Model switch, Quick Presets, and Reset via callbacks."""
    schema = load_reference_schema(REPO_ROOT)
    app_path = str(REPO_ROOT / "app" / "Home.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate directly to Chapter 10 Live Predictor
    at.button(key="_hero_open_pred").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 10

    # Switch brand from Maruti -> Hyundai; Model must reset compatibly without exception
    at.selectbox(key="pred_brand").select("Hyundai").run()
    assert not at.exception
    assert at.session_state["pred_brand"] == "Hyundai"
    assert at.session_state["pred_model"] in schema["brand_to_models"]["Hyundai"]

    # Choose Creta, mutate specs & generate prediction, then click Fill Typical Specs callback
    at.selectbox(key="pred_model").select("Creta").run()
    assert not at.exception
    at.number_input(key="pred_vehicle_age").set_value(18).run()
    at.number_input(key="pred_km_driven").set_value(210_000).run()
    at.button(key="_run_predict_btn").click().run()
    assert not at.exception
    assert at.session_state["pred_last_result"] is not None

    at.button(key="_fill_model_profile_btn").click().run()
    assert not at.exception
    creta_profile = schema["model_profiles"]["Hyundai||Creta"]
    assert at.session_state["pred_brand"] == "Hyundai"
    assert at.session_state["pred_model"] == "Creta"
    assert at.session_state["pred_vehicle_age"] == creta_profile["vehicle_age"]
    assert at.session_state["pred_km_driven"] == creta_profile["km_driven"]
    assert at.session_state["pred_engine"] == creta_profile["engine"]
    assert at.session_state["pred_last_result"] is None

    # Click BMW preset callback and verify full specification & result-clearing behavior
    bmw_preset = schema["sample_presets"][2]["inputs"]
    at.button(key="_preset_btn_2").click().run()
    assert not at.exception
    assert at.session_state["pred_brand"] == bmw_preset["brand"]
    assert at.session_state["pred_model"] == bmw_preset["model"]
    assert at.session_state["pred_engine"] == bmw_preset["engine"]
    assert at.session_state["pred_last_result"] is None

    # Run prediction with asking price enabled, then click Reset Inputs callback
    at.checkbox(key="pred_use_asking").check().run()
    at.button(key="_run_predict_btn").click().run()
    assert not at.exception
    assert at.session_state["pred_last_result"] is not None

    at.button(key="_reset_pred_btn").click().run()
    assert not at.exception
    default_preset = schema["sample_presets"][0]["inputs"]
    assert at.session_state["pred_brand"] == default_preset["brand"]
    assert at.session_state["pred_model"] == default_preset["model"]
    assert at.session_state["pred_vehicle_age"] == default_preset["vehicle_age"]
    assert at.session_state["pred_asking_price"] == DEFAULT_ASKING_PRICE_EUR
    assert at.session_state["pred_use_asking"] is False
    assert at.session_state["pred_last_result"] is None


def test_test_csv_checksum_untouched() -> None:
    """Confirm data/processed/test.csv hash matches Phase 04/07 baseline (never modified)."""
    test_path = REPO_ROOT / "data" / "processed" / "test.csv"
    if test_path.exists():
        digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
        assert digest == "0768be6ed361309d9f421acc50b5d7dbd7802e39ade9e4dbf1a89d3dd8dd9b10"
        assert (
            compute_file_sha256(REPO_ROOT / "models" / "final_model.joblib")
            == EXPECTED_FINAL_MODEL_SHA256
        )


def test_streamlit_apptest_persistent_header_presentation_and_explore() -> None:
    """Verify persistent top header and native Streamlit toolbar config across modes."""
    streamlit_cfg = (REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'toolbarMode = "auto"' in streamlit_cfg
    assert 'toolbarMode = "minimal"' not in streamlit_cfg

    theme_css = (REPO_ROOT / "app" / "styles" / "theme.css").read_text(encoding="utf-8")
    assert ".app-top-header" in theme_css
    assert "padding-top: 4.5rem !important;" in theme_css
    assert "visibility: visible;" in theme_css
    assert "opacity: 1;" in theme_css

    app_path = str(REPO_ROOT / "app" / "Home.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Landing (Presentation mode)
    landing_html = "\n".join(str(el.value) for el in at.markdown)
    assert "data-testid='app-top-header'" in landing_html
    assert "CarDekho Used-Car Price Intelligence" in landing_html
    assert "Presentation Mode" in landing_html
    assert "Overview" in landing_html

    # Navigate to Chapter 01 in Presentation mode
    at.button(key="_hero_start_pres").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 1
    assert at.session_state[NAV_MODE_KEY] == MODE_PRESENTATION
    ch01_html = "\n".join(str(el.value) for el in at.markdown)
    assert "data-testid='app-top-header'" in ch01_html
    assert "Presentation Mode" in ch01_html
    assert "Chapter 01 of 11" in ch01_html

    # Switch to Explore mode and jump to Chapter 07 via sidebar Explore radio
    at.sidebar.radio(key="_widget_nav_mode").set_value(MODE_EXPLORE).run()
    assert not at.exception
    assert at.session_state[NAV_MODE_KEY] == MODE_EXPLORE
    at.sidebar.radio(key="_widget_explore_chapter").set_value("07 · Tuning & Test").run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 7
    ch07_explore_html = "\n".join(str(el.value) for el in at.markdown)
    assert "data-testid='app-top-header'" in ch07_explore_html
    assert "Explore Mode" in ch07_explore_html
    assert "Chapter 07 of 11" in ch07_explore_html

    # Toggle Focus (distraction-free) view and exit back cleanly
    at.sidebar.toggle(key="_widget_focus_mode").set_value(True).run()
    assert not at.exception
    assert at.session_state[NAV_FOCUS_KEY] is True
    ch07_focus_html = "\n".join(str(el.value) for el in at.markdown)
    assert "data-testid='app-top-header'" in ch07_focus_html
    assert "Focus View" in ch07_focus_html
    assert "Explore Mode" in ch07_focus_html

    at.button(key="_exit_focus_btn").click().run()
    assert not at.exception
    assert at.session_state[NAV_FOCUS_KEY] is False


def _synthetic_training_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Return tiny synthetic 18-row DataFrame strictly for unit-testing comparison pipelines."""
    rows: list[dict[str, Any]] = []
    targets: list[float] = []
    specs = [
        (
            "Maruti",
            "Swift",
            3,
            25_000,
            "Dealer",
            "Petrol",
            "Manual",
            21.2,
            1197,
            81.8,
            5,
            620_000.0,
        ),
        (
            "Maruti",
            "Swift",
            6,
            62_000,
            "Individual",
            "Petrol",
            "Manual",
            20.4,
            1197,
            81.8,
            5,
            450_000.0,
        ),
        (
            "Hyundai",
            "Creta",
            4,
            42_000,
            "Dealer",
            "Diesel",
            "Automatic",
            17.5,
            1493,
            113.4,
            5,
            1_150_000.0,
        ),
        (
            "Hyundai",
            "i20",
            5,
            48_000,
            "Individual",
            "Petrol",
            "Manual",
            18.6,
            1197,
            82.0,
            5,
            590_000.0,
        ),
        (
            "Honda",
            "City",
            5,
            52_000,
            "Dealer",
            "Petrol",
            "Automatic",
            18.0,
            1497,
            117.3,
            5,
            840_000.0,
        ),
        (
            "BMW",
            "3",
            3,
            28_000,
            "Dealer",
            "Diesel",
            "Automatic",
            16.5,
            1995,
            188.0,
            5,
            2_850_000.0,
        ),
    ]
    for mult in (1.0, 0.94, 1.07):
        for b, m, age, km, sel, fuel, trn, mil, eng, pwr, seats, y in specs:
            rows.append(
                {
                    "brand": b,
                    "model": m,
                    "vehicle_age": int(age),
                    "km_driven": int(km * mult),
                    "seller_type": sel,
                    "fuel_type": fuel,
                    "transmission_type": trn,
                    "mileage": float(mil),
                    "engine": int(eng),
                    "max_power": float(pwr),
                    "seats": int(seats),
                }
            )
            targets.append(float(y * (1.0 / mult)))
    return pd.DataFrame(rows, columns=list(APPROVED_PREDICTOR_COLUMNS)), pd.Series(targets)


def _fit_tiny_top4_comparison_dir(comp_dir: Path) -> None:
    """Persist validated SVR, RF, and CatBoost benchmark pipelines in a temp dir."""
    comp_dir.mkdir(parents=True, exist_ok=True)
    x_syn, y_syn = _synthetic_training_frame()

    svr_spec = ModelExperimentSpec(
        experiment_id="P06-14-SVR-ROBUST-LOG1P",
        model_family="SVR",
        model_variant="SVR(rbf,C=10)",
        preprocessing_mode="config_c_robust",
        target_transform="log1p",
        estimator_params=(("kernel", "rbf"), ("C", 10.0), ("gamma", "scale"), ("epsilon", 0.05)),
        rationale="Synthetic test SVR",
    )
    rf_spec = ModelExperimentSpec(
        experiment_id="P07-TUNED-RF-T023",
        model_family="RandomForestRegressor",
        model_variant="RF(n=5)",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        estimator_params=(("n_estimators", 5), ("max_depth", 8), ("random_state", RANDOM_STATE)),
        rationale="Synthetic test RF",
    )
    cat_spec = ModelExperimentSpec(
        experiment_id="P07-TUNED-CAT-T022",
        model_family="CatBoostRegressor",
        model_variant="CatBoost(iter=5)",
        preprocessing_mode="native_catboost_base",
        target_transform="log1p",
        estimator_params=_catboost_base_params(
            iterations=5,
            learning_rate=0.1,
            depth=4,
            cat_features=CATEGORICAL_DOMAIN_COLUMNS,
        ),
        rationale="Synthetic test CatBoost",
    )

    for fname, spec in (
        ("svr_rbf.joblib", svr_spec),
        ("random_forest.joblib", rf_spec),
        ("catboost.joblib", cat_spec),
    ):
        pipe = build_model_pipeline(spec)
        pipe.fit(x_syn, y_syn)
        out_path = comp_dir / fname
        joblib.dump(pipe, out_path)
        art_sha = compute_file_sha256(out_path)
        meta_path = out_path.with_name(f"{out_path.stem}_metadata.json")
        meta_path.write_text(
            json.dumps(
                {
                    "experiment_id": spec.experiment_id,
                    "preprocessing_mode": spec.preprocessing_mode,
                    "target_transform": spec.target_transform,
                    "training_scope": TRAINING_SCOPE_LABEL,
                    "artifact_origin": ARTIFACT_ORIGIN_LABEL,
                    "approved_predictor_names": list(APPROVED_PREDICTOR_COLUMNS),
                    "artifact_sha256": art_sha,
                    "test_set_accessed": False,
                    "test_data_usage_statement": TEST_DATA_INTEGRITY_STATEMENT,
                }
            ),
            encoding="utf-8",
        )


def test_top4_comparison_with_all_four_validated_artifacts(tmp_path: Path) -> None:
    """Verify Top 4 live comparison, preprocessing, log1p/expm1, EUR diff & chart."""
    comp_dir = tmp_path / "comparison"
    _fit_tiny_top4_comparison_dir(comp_dir)

    schema = load_reference_schema(REPO_ROOT)
    val_res = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert val_res.is_valid
    assert val_res.cleaned_df is not None

    xgb_model, _, _ = load_final_model_verified(REPO_ROOT)
    xgb_result = predict_vehicle_price(xgb_model, val_res.cleaned_df)
    input_df = build_input_df_from_summary(xgb_result.input_summary)
    assert list(input_df.columns) == list(APPROVED_PREDICTOR_COLUMNS)

    registry = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=comp_dir)
    assert len(registry) == 4
    assert all(item.is_available for item in registry)

    comparison = compare_top4_models(xgb_result, input_df, registry)
    assert isinstance(comparison, Top4ComparisonResult)
    assert comparison.available_count == 4
    assert comparison.unavailable_count == 0
    assert [e.display_name for e in comparison.entries] == [
        "XGBoost",
        "SVR (RBF)",
        "Random Forest",
        "CatBoost",
    ]

    xgb_entry = comparison.entries[0]
    assert xgb_entry.is_final_selected is True
    assert xgb_entry.model_status == "Final selected model"
    assert xgb_entry.predicted_price_inr == pytest.approx(xgb_result.predicted_price_inr)
    assert xgb_entry.predicted_price_eur == pytest.approx(xgb_result.predicted_price_eur)
    assert xgb_entry.abs_diff_eur == 0.0
    assert xgb_entry.pct_diff_vs_xgb == 0.0

    # Verify each benchmark model applied exact log1p/expm1 inverse transform and single EUR step
    for item, entry in zip(registry[1:], comparison.entries[1:], strict=True):
        assert entry.is_available
        assert entry.is_final_selected is False
        assert entry.model_status == "Benchmark candidate"
        assert item.estimator is not None
        log_pred = float(item.estimator.regressor_.predict(input_df)[0])
        expected_inr = float(np.expm1(log_pred))
        expected_eur = expected_inr / CURRENCY_CONFIG.inr_per_eur
        expected_abs_diff = expected_eur - xgb_result.predicted_price_eur
        expected_pct_diff = (expected_abs_diff / xgb_result.predicted_price_eur) * 100.0

        assert entry.predicted_price_inr == pytest.approx(expected_inr)
        assert entry.predicted_price_eur == pytest.approx(expected_eur)
        assert entry.abs_diff_eur == pytest.approx(expected_abs_diff)
        assert entry.pct_diff_vs_xgb == pytest.approx(expected_pct_diff)

    table_df = build_top4_comparison_table(comparison)
    assert list(table_df["Model"]) == ["XGBoost", "SVR (RBF)", "Random Forest", "CatBoost"]
    assert table_df.loc[0, "Model Status"] == "Final selected model"
    assert table_df.loc[0, "Diff vs. XGBoost (%)"] == "0.00%"
    assert not (table_df["Predicted Price (€)"] == "Unavailable").any()

    chart_json = build_top4_prediction_comparison_chart(comparison).to_json()
    assert "\u20b9" not in chart_json
    assert "EUR" in chart_json
    assert "XGBoost (Final)" in chart_json


def test_top4_comparison_handles_unavailable_invalid_and_test_paths(tmp_path: Path) -> None:
    """Verify live registry behavior (4-model local or clean-clone fallback) & failure safety."""
    schema = load_reference_schema(REPO_ROOT)
    val_res = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert val_res.cleaned_df is not None

    xgb_model, _, _ = load_final_model_verified(REPO_ROOT)
    xgb_result = predict_vehicle_price(xgb_model, val_res.cleaned_df)
    input_df = build_input_df_from_summary(xgb_result.input_summary)

    # 1. Live repository registry (4 models locally; 1+3 Unavailable on clean clone)
    live_reg = load_comparison_model_registry(REPO_ROOT)
    live_comp = compare_top4_models(xgb_result, input_df, live_reg)
    if _local_comparison_binaries_present():
        assert live_comp.available_count == 4
        assert live_comp.unavailable_count == 0
        for idx, entry in enumerate(live_comp.entries):
            assert entry.is_available is True
            assert entry.predicted_price_inr is not None and entry.predicted_price_inr > 0
            assert entry.predicted_price_eur is not None and entry.predicted_price_eur > 0
            assert entry.formatted_price_eur.startswith("€")
            assert entry.artifact_sha256 is not None and len(entry.artifact_sha256) == 64
            assert entry.training_scope == TRAINING_SCOPE_LABEL
            if idx == 0:
                assert entry.artifact_origin == "frozen_phase07_final_model"
            else:
                assert entry.artifact_origin == ARTIFACT_ORIGIN_LABEL

        prov_df = build_top4_provenance_table(live_comp)
        assert list(prov_df["Model"]) == ["XGBoost", "SVR (RBF)", "Random Forest", "CatBoost"]
        assert "Frozen Phase 07 Final Model" in prov_df.loc[0, "Artifact Origin"]
        assert (
            prov_df.loc[1, "Artifact Origin"]
            == "Newly Refitted Comparison Artifact (Not Original Phase 06/07 Object)"
        )
        for row_idx in range(4):
            assert len(str(prov_df.loc[row_idx, "Artifact SHA-256"])) == 64
            assert "..." not in str(prov_df.loc[row_idx, "Artifact SHA-256"])
    else:
        assert live_comp.available_count == 1
        assert live_comp.unavailable_count == 3
        assert live_comp.entries[0].is_available is True
        assert all(not entry.is_available for entry in live_comp.entries[1:])

    # 2. Empty comparison directory -> only XGBoost available, 3 benchmark models Unavailable
    empty_dir = tmp_path / "empty_comparison"
    empty_dir.mkdir(parents=True, exist_ok=True)
    empty_reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=empty_dir)
    empty_comp = compare_top4_models(xgb_result, input_df, empty_reg)
    assert empty_comp.available_count == 1
    assert empty_comp.unavailable_count == 3
    assert empty_comp.entries[0].is_available is True
    assert empty_comp.entries[0].predicted_price_eur == pytest.approx(
        xgb_result.predicted_price_eur
    )
    for entry in empty_comp.entries[1:]:
        assert entry.is_available is False
        assert entry.formatted_price_eur == "Unavailable"
        assert entry.unavailable_reason is not None
        assert entry.requirements_note is not None

    # 3. Partial availability: only SVR exists and validates; RF + CatBoost remain Unavailable
    partial_dir = tmp_path / "partial"
    _fit_tiny_top4_comparison_dir(partial_dir)
    (partial_dir / "random_forest.joblib").unlink()
    (partial_dir / "catboost.joblib").unlink()
    partial_reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=partial_dir)
    partial_comp = compare_top4_models(xgb_result, input_df, partial_reg)
    assert partial_comp.available_count == 2
    assert partial_comp.unavailable_count == 2
    assert partial_comp.entries[1].display_name == "SVR (RBF)"
    assert partial_comp.entries[1].is_available is True

    # 4. Wrong preprocessing / missing log1p wrapper must be rejected safely
    bad_svr = Pipeline(steps=[("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    bad_svr_path = partial_dir / "svr_rbf.joblib"
    joblib.dump(bad_svr, bad_svr_path)
    rejected_reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=partial_dir)
    assert rejected_reg[1].is_available is False
    assert rejected_reg[1].unavailable_reason is not None

    # 5. Unsafe test_set_accessed metadata flag & tampered SHA-256 must be rejected
    full_dir = tmp_path / "unsafe_meta"
    _fit_tiny_top4_comparison_dir(full_dir)
    (full_dir / "random_forest_metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": "P07-TUNED-RF-T023",
                "preprocessing_mode": "config_a_baseline",
                "target_transform": "log1p",
                "approved_predictor_names": list(APPROVED_PREDICTOR_COLUMNS),
                "artifact_sha256": compute_file_sha256(full_dir / "random_forest.joblib"),
                "test_set_accessed": True,
            }
        ),
        encoding="utf-8",
    )
    (full_dir / "catboost_metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": "P07-TUNED-CAT-T022",
                "preprocessing_mode": "native_catboost_base",
                "target_transform": "log1p",
                "approved_predictor_names": list(APPROVED_PREDICTOR_COLUMNS),
                "artifact_sha256": "0" * 64,
                "test_set_accessed": False,
            }
        ),
        encoding="utf-8",
    )
    unsafe_reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=full_dir)
    assert unsafe_reg[2].is_available is False
    assert "test.csv" in str(unsafe_reg[2].unavailable_reason)
    assert unsafe_reg[3].is_available is False
    assert "SHA-256" in str(unsafe_reg[3].unavailable_reason)

    # 6. Blocking test.csv path overrides
    with pytest.raises(PermissionError):
        load_comparison_model_registry(
            REPO_ROOT,
            artifact_paths_override={"svr": REPO_ROOT / "data" / "processed" / "test.csv"},
        )


def test_comparison_artifacts_build_specs_and_metadata_audit() -> None:
    """Verify Option A specs, test-data integrity wording, and local metadata when present."""
    specs = get_benchmark_comparison_build_specs()
    assert [(b.model_key, b.artifact_filename, b.spec.experiment_id) for b in specs] == [
        ("svr", "svr_rbf.joblib", "P06-14-SVR-ROBUST-LOG1P"),
        ("random_forest", "random_forest.joblib", "P07-TUNED-RF-T023"),
        ("catboost", "catboost.joblib", "P07-TUNED-CAT-T022"),
    ]
    assert specs[0].spec.preprocessing_mode == "config_c_robust"
    assert specs[1].spec.preprocessing_mode == "config_a_baseline"
    assert specs[2].spec.preprocessing_mode == "native_catboost_base"
    assert all(b.spec.target_transform == "log1p" for b in specs)

    builder_source = (REPO_ROOT / "src" / "cardekho" / "comparison_artifacts.py").read_text(
        encoding="utf-8"
    )
    assert (
        "The test dataset was not parsed, loaded into a DataFrame, analysed, or used for "
        in builder_source
    )
    assert "Raw file bytes were read solely for SHA-256 integrity" in builder_source
    tree = ast.parse(builder_source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower_val = node.value.lower()
            if "test.csv" in lower_val:
                assert (
                    "not parsed, loaded into a dataframe" in lower_val
                    or "raw file bytes" in lower_val
                )
        if isinstance(node, ast.Call):
            for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    assert "test.csv" not in arg.value.lower()

    if _local_comparison_binaries_present():
        comp_dir = REPO_ROOT / "models" / "comparison"
        for build in specs:
            art_path = comp_dir / build.artifact_filename
            meta_path = art_path.with_name(f"{art_path.stem}_metadata.json")
            assert art_path.exists(), f"Missing Option A artifact: {art_path}"
            assert meta_path.exists(), f"Missing Option A metadata: {meta_path}"

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert meta["artifact_origin"] == ARTIFACT_ORIGIN_LABEL
            assert meta["is_original_phase06_07_object"] is False
            assert meta["experiment_id"] == build.spec.experiment_id
            assert meta["preprocessing_mode"] == build.spec.preprocessing_mode
            assert meta["target_transform"] == "log1p"
            assert meta["training_scope"] == TRAINING_SCOPE_LABEL
            assert meta["train_validation_row_count"] == 12957
            assert meta["test_set_accessed"] is False
            assert meta["test_data_usage_statement"] == TEST_DATA_INTEGRITY_STATEMENT
            assert meta["approved_predictor_names"] == list(APPROVED_PREDICTOR_COLUMNS)
            assert meta["feature_schema"]["approved_predictor_names"] == list(
                APPROVED_PREDICTOR_COLUMNS
            )
            assert meta["artifact_sha256"] == compute_file_sha256(art_path)
            assert isinstance(meta["hyperparameters"], dict) and meta["hyperparameters"]
            assert isinstance(meta["package_versions"], dict) and meta["package_versions"]
            if build.model_key == "random_forest":
                assert meta["serialization_compression"] == "zlib (compress=3)"


def test_exact_frozen_comparison_hyperparameters() -> None:
    """Verify exact frozen Phase 06/07 hyperparameters on build specs & local metadata."""
    specs_by_key = {b.model_key: b.spec for b in get_benchmark_comparison_build_specs()}

    svr_params = specs_by_key["svr"].params_dict()
    assert svr_params["kernel"] == "rbf"
    assert svr_params["C"] == pytest.approx(10.0)
    assert svr_params["gamma"] == "scale"
    assert svr_params["epsilon"] == pytest.approx(0.1)
    assert svr_params["cache_size"] == 1000

    rf_params = specs_by_key["random_forest"].params_dict()
    for key, val in RF_T023_PARAMS.items():
        if isinstance(val, float):
            assert rf_params[key] == pytest.approx(val)
        else:
            assert rf_params[key] == val

    cat_params = specs_by_key["catboost"].params_dict()
    for key, val in CAT_T022_PARAMS.items():
        if isinstance(val, float):
            assert cat_params[key] == pytest.approx(val)
        else:
            assert cat_params[key] == val

    if _local_comparison_binaries_present():
        comp_dir = REPO_ROOT / "models" / "comparison"
        svr_meta = json.loads((comp_dir / "svr_rbf_metadata.json").read_text(encoding="utf-8"))
        assert svr_meta["hyperparameters"]["kernel"] == "rbf"
        assert svr_meta["hyperparameters"]["C"] == pytest.approx(10.0)
        assert svr_meta["hyperparameters"]["epsilon"] == pytest.approx(0.1)

        rf_meta = json.loads((comp_dir / "random_forest_metadata.json").read_text(encoding="utf-8"))
        for key, val in RF_T023_PARAMS.items():
            assert rf_meta["hyperparameters"][key] == (
                pytest.approx(val) if isinstance(val, float) else val
            )

        cat_meta = json.loads((comp_dir / "catboost_metadata.json").read_text(encoding="utf-8"))
        for key, val in CAT_T022_PARAMS.items():
            assert cat_meta["hyperparameters"][key] == (
                pytest.approx(val) if isinstance(val, float) else val
            )


def test_refit_and_save_comparison_artifacts_isolated_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise refit_and_save_comparison_artifacts end-to-end on synthetic train/val CSVs."""
    x_syn, y_syn = _synthetic_training_frame()
    syn_df = x_syn.copy()
    syn_df.insert(0, "record_id", [f"SYN-{i:04d}" for i in range(len(syn_df))])
    syn_df["selling_price"] = y_syn.to_numpy()

    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    train_csv = proc_dir / "train.csv"
    val_csv = proc_dir / "validation.csv"
    syn_df.iloc[:10].to_csv(train_csv, index=False)
    syn_df.iloc[10:].to_csv(val_csv, index=False)

    train_sha = compute_file_sha256(train_csv)
    val_sha = compute_file_sha256(val_csv)

    monkeypatch.setattr("cardekho.comparison_artifacts.EXPECTED_TRAIN_SHA256", train_sha)
    monkeypatch.setattr("cardekho.comparison_artifacts.EXPECTED_VALIDATION_SHA256", val_sha)
    monkeypatch.setattr(
        "cardekho.comparison_artifacts.EXPECTED_COMBINED_TRAIN_VAL_ROWS",
        len(syn_df),
    )

    base_cfg = load_config(REPO_ROOT / "configs" / "config.yaml")
    syn_cfg = replace(
        base_cfg,
        data=replace(base_cfg.data, processed_dir=proc_dir),
        artifacts=replace(base_cfg.artifacts, models_dir=tmp_path / "models"),
        logging=replace(base_cfg.logging, log_file=tmp_path / "logs" / "refit.log"),
    )

    out_dir = tmp_path / "refit_out"
    summary = refit_and_save_comparison_artifacts(syn_cfg, output_dir=out_dir)
    assert set(summary) == {"svr", "random_forest", "catboost"}

    for key, info in summary.items():
        art_path = Path(info["artifact_path"])
        meta_path = Path(info["metadata_path"])
        assert art_path.exists()
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["test_set_accessed"] is False
        assert meta["test_data_usage_statement"] == TEST_DATA_INTEGRITY_STATEMENT
        assert meta["artifact_sha256"] == compute_file_sha256(art_path)
        assert meta["approved_predictor_names"] == list(APPROVED_PREDICTOR_COLUMNS)
        if key == "random_forest":
            assert meta["serialization_compression"] == "zlib (compress=3)"
            # Verify zlib magic header (0x78) confirms compression is active on RF artifact
            assert art_path.read_bytes()[:1] == b"\x78"

    reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=out_dir)
    assert all(item.is_available for item in reg)


def test_strict_metadata_and_artifact_rejection_cases(tmp_path: Path) -> None:
    """Verify strict rejection for corrupted binaries, bad metadata, and disallowed scalers."""
    x_syn, y_syn = _synthetic_training_frame()

    def _base_valid_dir(sub: str) -> Path:
        d = tmp_path / sub
        _fit_tiny_top4_comparison_dir(d)
        return d

    # 1. Corrupted / unpickleable .joblib
    d_corrupt = _base_valid_dir("corrupt")
    (d_corrupt / "svr_rbf.joblib").write_bytes(b"corrupted-not-a-joblib-stream")
    reg_corrupt = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_corrupt)
    assert reg_corrupt[1].is_available is False
    assert "Failed loading/validating" in str(reg_corrupt[1].unavailable_reason)

    # 2. Missing companion metadata JSON
    d_missing_meta = _base_valid_dir("missing_meta")
    (d_missing_meta / "random_forest_metadata.json").unlink()
    reg_missing_meta = load_comparison_model_registry(
        REPO_ROOT, comparison_dir_override=d_missing_meta
    )
    assert reg_missing_meta[2].is_available is False
    assert "Missing required companion metadata JSON" in str(reg_missing_meta[2].unavailable_reason)

    # 3. Empty {} companion metadata JSON
    d_empty_meta = _base_valid_dir("empty_meta")
    (d_empty_meta / "catboost_metadata.json").write_text("{}", encoding="utf-8")
    reg_empty_meta = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_empty_meta)
    assert reg_empty_meta[3].is_available is False
    assert "empty" in str(reg_empty_meta[3].unavailable_reason).lower()

    # 4. experiment_id mismatch
    d_bad_exp = _base_valid_dir("bad_exp")
    svr_meta = json.loads((d_bad_exp / "svr_rbf_metadata.json").read_text(encoding="utf-8"))
    svr_meta["experiment_id"] = "WRONG-EXP-999"
    (d_bad_exp / "svr_rbf_metadata.json").write_text(json.dumps(svr_meta), encoding="utf-8")
    reg_bad_exp = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_bad_exp)
    assert reg_bad_exp[1].is_available is False
    assert "experiment_id mismatch" in str(reg_bad_exp[1].unavailable_reason)

    # 5. approved_predictor_names mismatch & missing
    d_bad_preds = _base_valid_dir("bad_preds")
    rf_meta = json.loads((d_bad_preds / "random_forest_metadata.json").read_text(encoding="utf-8"))
    rf_meta["approved_predictor_names"] = ["brand", "model"]
    (d_bad_preds / "random_forest_metadata.json").write_text(json.dumps(rf_meta), encoding="utf-8")
    cb_meta = json.loads((d_bad_preds / "catboost_metadata.json").read_text(encoding="utf-8"))
    cb_meta.pop("approved_predictor_names", None)
    (d_bad_preds / "catboost_metadata.json").write_text(json.dumps(cb_meta), encoding="utf-8")
    reg_bad_preds = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_bad_preds)
    assert reg_bad_preds[2].is_available is False
    assert "approved_predictor_names" in str(reg_bad_preds[2].unavailable_reason)
    assert reg_bad_preds[3].is_available is False
    assert "approved_predictor_names" in str(reg_bad_preds[3].unavailable_reason)

    # 6. artifact_sha256 missing or mismatched
    d_bad_sha = _base_valid_dir("bad_sha")
    rf_meta_sha = json.loads(
        (d_bad_sha / "random_forest_metadata.json").read_text(encoding="utf-8")
    )
    rf_meta_sha.pop("artifact_sha256", None)
    (d_bad_sha / "random_forest_metadata.json").write_text(
        json.dumps(rf_meta_sha), encoding="utf-8"
    )
    cb_meta_sha = json.loads((d_bad_sha / "catboost_metadata.json").read_text(encoding="utf-8"))
    cb_meta_sha["artifact_sha256"] = "f" * 64
    (d_bad_sha / "catboost_metadata.json").write_text(json.dumps(cb_meta_sha), encoding="utf-8")
    reg_bad_sha = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_bad_sha)
    assert reg_bad_sha[2].is_available is False
    assert "artifact_sha256" in str(reg_bad_sha[2].unavailable_reason)
    assert reg_bad_sha[3].is_available is False
    assert "SHA-256 mismatch" in str(reg_bad_sha[3].unavailable_reason)

    # 7. test_set_accessed missing (not explicitly False) or True
    d_missing_flag = _base_valid_dir("missing_test_flag")
    svr_meta_flag = json.loads(
        (d_missing_flag / "svr_rbf_metadata.json").read_text(encoding="utf-8")
    )
    svr_meta_flag.pop("test_set_accessed", None)
    (d_missing_flag / "svr_rbf_metadata.json").write_text(
        json.dumps(svr_meta_flag), encoding="utf-8"
    )
    reg_missing_flag = load_comparison_model_registry(
        REPO_ROOT, comparison_dir_override=d_missing_flag
    )
    assert reg_missing_flag[1].is_available is False
    assert "test_set_accessed" in str(reg_missing_flag[1].unavailable_reason)

    # 8. Incorrect preprocessing: StandardScaler & RobustScaler rejected under config_a_baseline
    num_predictors = [c for c in DOMAIN_FEATURE_COLUMNS if c not in CATEGORICAL_DOMAIN_COLUMNS]
    for scaler_name, scaler_cls in (("std", StandardScaler), ("rob", RobustScaler)):
        d_scaler = _base_valid_dir(f"bad_rf_{scaler_name}")
        prep = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("scaler", scaler_cls())]), num_predictors),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(CATEGORICAL_DOMAIN_COLUMNS),
                ),
            ]
        )
        bad_rf = TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("prep", prep),
                    ("regressor", RandomForestRegressor(n_estimators=5, random_state=RANDOM_STATE)),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        bad_rf.fit(x_syn, y_syn)
        rf_art_path = d_scaler / "random_forest.joblib"
        joblib.dump(bad_rf, rf_art_path)
        bad_rf_meta = json.loads(
            (d_scaler / "random_forest_metadata.json").read_text(encoding="utf-8")
        )
        bad_rf_meta["artifact_sha256"] = compute_file_sha256(rf_art_path)
        (d_scaler / "random_forest_metadata.json").write_text(
            json.dumps(bad_rf_meta), encoding="utf-8"
        )
        reg_scaler = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=d_scaler)
        assert reg_scaler[2].is_available is False
        assert "disallowed scaler" in str(reg_scaler[2].unavailable_reason)


def test_provenance_unspecified_fallback_and_full_hash_html(tmp_path: Path) -> None:
    """Verify missing training_scope displays 'Unspecified' and HTML shows complete 64-char SHA."""
    comp_dir = tmp_path / "prov_comp"
    _fit_tiny_top4_comparison_dir(comp_dir)

    svr_meta_path = comp_dir / "svr_rbf_metadata.json"
    svr_meta = json.loads(svr_meta_path.read_text(encoding="utf-8"))
    svr_meta.pop("training_scope", None)
    svr_meta_path.write_text(json.dumps(svr_meta), encoding="utf-8")

    schema = load_reference_schema(REPO_ROOT)
    val_res = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert val_res.cleaned_df is not None
    xgb_model, _, _ = load_final_model_verified(REPO_ROOT)
    xgb_result = predict_vehicle_price(xgb_model, val_res.cleaned_df)
    input_df = build_input_df_from_summary(xgb_result.input_summary)

    reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=comp_dir)
    comp = compare_top4_models(xgb_result, input_df, reg)
    assert comp.entries[1].training_scope == "Unspecified"

    prov_df = build_top4_provenance_table(comp)
    assert list(prov_df.columns) == [
        "Model",
        "Experiment ID",
        "Pipeline",
        "Training Scope",
        "Artifact Origin",
        "Artifact SHA-256",
    ]
    assert prov_df.loc[1, "Training Scope"] == "Unspecified"
    assert (
        prov_df.loc[1, "Artifact Origin"]
        == "Newly Refitted Comparison Artifact (Not Original Phase 06/07 Object)"
    )

    expected_svr_sha = compute_file_sha256(comp_dir / "svr_rbf.joblib")
    assert prov_df.loc[1, "Artifact SHA-256"] == expected_svr_sha
    assert len(str(prov_df.loc[1, "Artifact SHA-256"])) == 64

    prov_html = build_top4_provenance_html(prov_df)
    assert "data-testid='top4-provenance-table'" in prov_html
    assert "Artifact SHA-256" in prov_html
    assert expected_svr_sha in prov_html
    assert "Newly Refitted Comparison Artifact (Not Original Phase 06/07 Object)" in prov_html
    assert "..." not in prov_html


def test_apptest_ch10_compare_top4_renders_four_eur_rows_with_synthetic_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unconditionally verify Chapter 10 renders 4 EUR rows & full SHA provenance in AppTest."""
    comp_dir = tmp_path / "apptest_comp"
    _fit_tiny_top4_comparison_dir(comp_dir)
    syn_reg = load_comparison_model_registry(REPO_ROOT, comparison_dir_override=comp_dir)

    monkeypatch.setattr(
        "app.components.prediction_form.cached_comparison_registry",
        lambda: syn_reg,
    )

    at = AppTest.from_file(str(REPO_ROOT / "app" / "Home.py"), default_timeout=30)
    at.run()
    assert not at.exception

    at.button(key="_hero_open_pred").click().run()
    assert not at.exception
    at.button(key="_run_predict_btn").click().run()
    assert not at.exception

    comp_tables = [
        el.value for el in at.dataframe if "Predicted Price (€)" in list(el.value.columns)
    ]
    assert len(comp_tables) == 1
    comp_df = comp_tables[0]
    assert list(comp_df["Model"]) == ["XGBoost", "SVR (RBF)", "Random Forest", "CatBoost"]
    assert all(str(val).startswith("€") for val in comp_df["Predicted Price (€)"])
    assert not (comp_df["Predicted Price (€)"] == "Unavailable").any()

    rendered_md = "\n".join(str(el.value) for el in at.markdown)
    assert "data-testid='top4-provenance-table'" in rendered_md
    for item in syn_reg:
        assert item.artifact_sha256 is not None and len(item.artifact_sha256) == 64
        assert item.artifact_sha256 in rendered_md


def test_top4_storytelling_claims_and_apptest_chapters() -> None:
    """Verify Top 4 narrative, excluded-models story, and EUR charts across Presentation/Explore."""
    val_df = load_approved_report_csv("validation_model_comparison.csv", project_root=REPO_ROOT)
    top4_chart_json = build_top4_phase06_comparison_chart(val_df).to_json()
    assert "\u20b9" not in top4_chart_json
    assert "EUR" in top4_chart_json
    assert "SVR" in top4_chart_json
    assert "RandomForestRegressor" in top4_chart_json

    app_path = str(REPO_ROOT / "app" / "Home.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Chapter 06 check via Explore mode
    at.sidebar.radio(key="_widget_nav_mode").set_value(MODE_EXPLORE).run()
    at.sidebar.radio(key="_widget_explore_chapter").set_value("06 · Model Benchmark").run()
    assert not at.exception
    ch06_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in ch06_text
    assert "Other Models Tested and Why They Were Excluded" in ch06_text
    assert "DummyRegressor" in ch06_text
    assert "LinearRegression" in ch06_text
    assert "377" in ch06_text
    assert "DecisionTreeRegressor" in ch06_text
    assert "XGBoost" in ch06_text and "SVR" in ch06_text
    assert "Random Forest" in ch06_text and "CatBoost" in ch06_text

    # Chapter 07 check: Optuna 3-family shortlist, SVR 0 trials, candid XGBoost rationale
    at.sidebar.radio(key="_widget_explore_chapter").set_value("07 · Tuning & Test").run()
    assert not at.exception
    ch07_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in ch07_text
    assert "No Optuna trials were run for SVR" in ch07_text
    assert "did not win every single validation metric" in ch07_text

    # Chapter 10 check: fast XGBoost + Compare Top 4 Models expander (strict 4-model bootstrap)
    at.sidebar.radio(key="_widget_explore_chapter").set_value("10 · Live Predictor").run()
    assert not at.exception
    if _local_comparison_binaries_present():
        at.button(key="_run_predict_btn").click().run()
        assert not at.exception
        assert isinstance(at.session_state["pred_last_result"], PredictionResult)
        ch10_text = _collect_rendered_ui_text(at)
        assert "Final Selected Model: XGBoost" in ch10_text
        assert "Loaded Model Provenance & Historical Benchmark Boundary" in ch10_text
        assert "Compare Top 4 Models" in [exp.label for exp in at.expander]
        comp_tables = [
            el.value for el in at.dataframe if "Predicted Price (€)" in list(el.value.columns)
        ]
        assert len(comp_tables) == 1
        comp_df = comp_tables[0]
        assert list(comp_df["Model"]) == ["XGBoost", "SVR (RBF)", "Random Forest", "CatBoost"]
        assert all(str(val).startswith("€") for val in comp_df["Predicted Price (€)"])
        assert "Unavailable" not in ch10_text
        assert "data-testid='top4-provenance-table'" in ch10_text
        assert "Newly Refitted Comparison Artifact (Not Original Phase 06/07 Object)" in ch10_text
    else:
        assert len(at.error) >= 1
        ch10_err_text = "\n".join(str(el.value) for el in [*at.error, *at.warning, *at.info])
        assert "HF_TOKEN" in ch10_err_text or "HF_REPO_ID" in ch10_err_text

    # Chapter 11 check in Presentation mode: synthesis & trade-offs
    at.sidebar.radio(key="_widget_nav_mode").set_value(MODE_PRESENTATION).run()
    at.button(key="_nav_btn_11").click().run()
    assert not at.exception
    ch11_text = _collect_rendered_ui_text(at)
    assert "\u20b9" not in ch11_text
    assert "Trade-Offs: Accuracy, Computational Cost, Interpretability & Complexity" in ch11_text
    assert "XGBoost" in ch11_text and "SVR" in ch11_text
    assert "Random Forest" in ch11_text and "CatBoost" in ch11_text
