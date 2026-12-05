"""Phase 09 tests for artifact integrity, validation, prediction, navigation, and AppTest UI."""

from __future__ import annotations

import ast
import hashlib
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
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
    init_prediction_state,
    reset_prediction_state,
    sync_brand_model_state,
)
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
    load_final_model_verified,
    load_reference_schema,
    verify_artifact_integrity,
)
from cardekho.app_validation import (
    APPROVED_PREDICTOR_COLUMNS,
    format_inr,
    format_inr_compact,
    predict_vehicle_price,
    resolve_brand_model_selection,
    validate_vehicle_inputs,
)
from cardekho.cleaning_rules import DOMAIN_FEATURE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def test_inr_indian_number_formatting() -> None:
    """Verify exact Indian comma grouping and edge cases in format_inr."""
    assert format_inr(90195.75) == "₹90,195.75"
    assert format_inr(1234567.89) == "₹12,34,567.89"
    assert format_inr(39500000, decimals=0) == "₹3,95,00,000"
    assert format_inr(556000, decimals=0) == "₹5,56,000"
    assert format_inr(999, decimals=0) == "₹999"
    assert format_inr(-125000, decimals=0) == "-₹1,25,000"
    assert format_inr_compact(17_500_000) == "₹1.75 Cr"
    assert format_inr_compact(556_000) == "₹5.56 L"
    with pytest.raises(ValueError):
        format_inr(float("nan"))
    with pytest.raises(ValueError):
        format_inr(True)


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

    # Missing binary
    missing_report = verify_artifact_integrity(tmp_path)
    assert not missing_report.is_ready_for_inference
    assert not missing_report.model_exists
    with pytest.raises(FileNotFoundError):
        load_final_model_verified(tmp_path)

    # Tampered binary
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

    # Switching brand while holding Swift must reset away from Swift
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

    # Missing predictor key
    incomplete = _valid_synthetic_payload()
    incomplete.pop("engine")
    res_missing = validate_vehicle_inputs(incomplete, schema)
    assert not res_missing.is_valid


def test_synthetic_and_real_prediction_and_non_finite_guard() -> None:
    """Verify synthetic & loaded model predictions and rejection of non-positive/NaN outputs."""
    schema = load_reference_schema(REPO_ROOT)
    res = validate_vehicle_inputs(_valid_synthetic_payload(), schema)
    assert res.cleaned_df is not None

    syn_out = predict_vehicle_price(
        _SyntheticPredictor(640_000.0),
        res.cleaned_df,
        asking_price_inr=500_000.0,
    )
    assert syn_out.predicted_price_inr == pytest.approx(640_000.0)
    assert syn_out.formatted_price_inr == "₹6,40,000"
    assert syn_out.pricing_signal_label == "below_reference"

    # Reject zero, negative, NaN, inf predictions
    for bad_pred in (0.0, -1500.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="non-positive|non-finite"):
            predict_vehicle_price(_SyntheticPredictor(bad_pred), res.cleaned_df)

    # Real frozen model inference check
    real_model, _, _ = load_final_model_verified(REPO_ROOT)
    real_out = predict_vehicle_price(real_model, res.cleaned_df)
    assert np.isfinite(real_out.predicted_price_inr)
    assert real_out.predicted_price_inr > 0.0


def test_report_csv_loaders_reject_missing_and_malformed_files(tmp_path: Path) -> None:
    """Verify all approved report CSVs load cleanly and missing/malformed CSVs raise errors."""
    for rel_path in APPROVED_REPORT_SCHEMAS:
        df = load_approved_report_csv(rel_path, project_root=REPO_ROOT)
        assert not df.empty

    with pytest.raises(FileNotFoundError):
        load_approved_report_csv("does_not_exist.csv", project_root=REPO_ROOT)

    with pytest.raises(FileNotFoundError):
        get_figure_path("nonexistent_figure.png", project_root=REPO_ROOT)

    # Malformed CSV missing required columns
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
    assert prev_chapter(state) == 0  # clamps at 0

    assert open_predictor(state) == 10
    assert select_chapter(state, MAX_CHAPTER_INDEX) == MAX_CHAPTER_INDEX
    assert next_chapter(state) == MAX_CHAPTER_INDEX  # clamps at 11

    assert set_navigation_mode(state, MODE_EXPLORE) == MODE_EXPLORE
    assert toggle_focus_mode(state) is True
    assert toggle_focus_mode(state) is False
    assert go_home(state) == 0

    schema = load_reference_schema(REPO_ROOT)
    init_prediction_state(state, schema)
    state["pred_vehicle_age"] = 14
    state["pred_km_driven"] = 180_000
    state["pred_last_result"] = "stale"
    reset_prediction_state(state, schema)
    assert state["pred_vehicle_age"] != 14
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


def test_streamlit_apptest_navigation_and_live_predictor() -> None:
    """Exercise the live Streamlit app via AppTest across chapters, invalid inputs, and reset."""
    app_path = str(REPO_ROOT / "app" / "Home.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Click Start Presentation CTA on Landing -> Chapter 01
    at.button(key="_hero_start_pres").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 1

    # Walk linearly forward through all chapters 01..11 via Presentation Next buttons
    for idx in range(1, MAX_CHAPTER_INDEX):
        at.button(key=f"_bottom_next_{idx}").click().run()
        assert not at.exception, f"Exception advancing to Chapter {idx + 1}: {at.exception}"
        assert at.session_state[NAV_INDEX_KEY] == idx + 1

    # Jump to Chapter 10 Live Predictor via sidebar Explore/button and verify valid prediction
    at.button(key="_nav_btn_10").click().run()
    assert not at.exception
    assert at.session_state[NAV_INDEX_KEY] == 10
    at.button(key="_run_predict_btn").click().run()
    assert not at.exception
    assert at.session_state["pred_last_result"] is not None

    # Inject invalid negative age -> Predict button must disable and show error
    at.number_input(key="pred_vehicle_age").set_value(-1).run()
    assert not at.exception
    assert len(at.error) >= 1

    # Reset inputs -> restores valid defaults and clears errors/result
    at.button(key="_reset_pred_btn").click().run()
    assert not at.exception
    assert at.session_state["pred_vehicle_age"] >= 0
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
