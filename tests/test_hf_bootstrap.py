"""Mocked unit and integration tests for Hugging Face private model artifact bootstrap."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import pandas as pd
import pytest
import requests
import streamlit as st
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from sklearn.ensemble import RandomForestRegressor
from streamlit.testing.v1 import AppTest
from xgboost import XGBRegressor

from cardekho.app_data import (
    EXPECTED_COMPARISON_MODEL_SHA256S,
    EXPECTED_FINAL_METADATA_SHA256,
    EXPECTED_FINAL_MODEL_SHA256,
    EXPECTED_SELECTION_LOCK_SHA256,
    ArtifactIntegrityError,
    compute_file_sha256,
    load_comparison_model_registry,
    load_final_model_verified,
    load_reference_schema,
    verify_artifact_integrity,
)
from cardekho.app_validation import (
    APPROVED_PREDICTOR_COLUMNS,
    build_input_df_from_summary,
    compare_top4_models,
    predict_vehicle_price,
    validate_vehicle_inputs,
)
from cardekho.cleaning_rules import CATEGORICAL_DOMAIN_COLUMNS
from cardekho.comparison_artifacts import (
    ARTIFACT_ORIGIN_LABEL,
    TEST_DATA_INTEGRITY_STATEMENT,
    TRAINING_SCOPE_LABEL,
)
from cardekho.model_artifact_bootstrap import (
    APPROVED_HF_REPO_ID,
    DEFAULT_HF_REVISION,
    REMOTE_ARTIFACT_SPECS,
    ArtifactBootstrapError,
    RemoteArtifactSpec,
    ensure_all_model_artifacts,
    load_project_dotenv,
    resolve_hf_credentials,
    sanitize_secret_text,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec, _catboost_base_params
from cardekho.modeling import build_model_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_AUTHORITATIVE_HASHES = {
    "final_model.joblib": "9fe7c8b07865e83d13506480f42dabb5496d116bee3f0121922865c53350ca39",
    "svr_rbf.joblib": "3d03315129d0db37e73c1b2c83033c81e47523b73073ebe1efe63e549c256df5",
    "random_forest.joblib": "cca916621391c79f4b2f528ab0d6ccda46b6369300920ed22b25bff981bc3fc7",
    "catboost.joblib": "bbc0c5839aa4a93dbe4641f3442d72ea70d83b2c187662e476a72cfbd27107b0",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _synthetic_frame() -> tuple[pd.DataFrame, pd.Series]:
    rows = [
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
    expanded_x: list[dict[str, Any]] = []
    expanded_y: list[float] = []
    for mult in (1.0, 0.95, 1.05):
        for b, m, age, km, sel, fuel, trn, mil, eng, pwr, seats, y in rows:
            expanded_x.append(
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
            expanded_y.append(float(y / mult))
    return pd.DataFrame(expanded_x, columns=list(APPROVED_PREDICTOR_COLUMNS)), pd.Series(expanded_y)


def _create_empty_cloud_repo(tmp_path: Path) -> Path:
    """Create a cloud-like repo mirror without data/ directory or .joblib binaries."""
    cloud_root = tmp_path / "cloud_repo"
    (cloud_root / "configs").mkdir(parents=True)
    (cloud_root / "models" / "comparison").mkdir(parents=True)
    (cloud_root / "reports").mkdir(parents=True)

    shutil.copy2(
        REPO_ROOT / "configs" / "app_reference_schema.json",
        cloud_root / "configs" / "app_reference_schema.json",
    )
    shutil.copy2(
        REPO_ROOT / "models" / "final_model_metadata.json",
        cloud_root / "models" / "final_model_metadata.json",
    )
    shutil.copy2(
        REPO_ROOT / "models" / "model_selection_lock.json",
        cloud_root / "models" / "model_selection_lock.json",
    )
    for stem in ("svr_rbf_metadata.json", "random_forest_metadata.json", "catboost_metadata.json"):
        src_meta = REPO_ROOT / "models" / "comparison" / stem
        if src_meta.exists():
            shutil.copy2(src_meta, cloud_root / "models" / "comparison" / stem)
    return cloud_root


def _synthetic_hf_payloads(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Patch authoritative hashes to tiny deterministic byte streams for fast mocked tests."""
    payloads = {
        "final_model.joblib": b"synthetic-xgb-binary-stream",
        "svr_rbf.joblib": b"synthetic-svr-binary-stream",
        "random_forest.joblib": b"synthetic-rf-binary-stream",
        "catboost.joblib": b"synthetic-catboost-binary-stream",
    }
    hashes = {fname: _sha256_bytes(blob) for fname, blob in payloads.items()}
    patched_specs = tuple(
        RemoteArtifactSpec(
            model_key=spec.model_key,
            hf_filename=spec.hf_filename,
            local_rel_path=spec.local_rel_path,
            expected_sha256=hashes[spec.hf_filename],
        )
        for spec in REMOTE_ARTIFACT_SPECS
    )
    monkeypatch.setattr("cardekho.model_artifact_bootstrap.REMOTE_ARTIFACT_SPECS", patched_specs)
    return payloads


def _make_http_error(
    status_code: int,
    message: str = "HTTP error",
    exc_cls: type[HfHubHTTPError] = HfHubHTTPError,
) -> HfHubHTTPError:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = "https://huggingface.co/AvyayJain/cardekho-price-intelligence/resolve/main/model"
    return exc_cls(message, response=resp)


def _patch_final_model_sha(monkeypatch: pytest.MonkeyPatch, model_sha: str) -> None:
    """Patch default final-model SHA-256 while preserving metadata and selection-lock checks."""
    orig_verify = verify_artifact_integrity

    def _wrapped_verify(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("expected_model_sha256", model_sha)
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr("cardekho.app_data.EXPECTED_FINAL_MODEL_SHA256", model_sha)
    monkeypatch.setattr("cardekho.app_data.verify_artifact_integrity", _wrapped_verify)
    monkeypatch.setattr(
        f"{__name__}.verify_artifact_integrity",
        _wrapped_verify,
    )


def test_approved_repo_id_root_filenames_and_authoritative_hashes() -> None:
    """Tests 1-3: Approved HF repo ID, exact 4 root filenames, and exact SHA-256 digests."""
    assert APPROVED_HF_REPO_ID == "AvyayJain/cardekho-price-intelligence"
    assert DEFAULT_HF_REVISION == "main"
    assert [spec.hf_filename for spec in REMOTE_ARTIFACT_SPECS] == [
        "final_model.joblib",
        "svr_rbf.joblib",
        "random_forest.joblib",
        "catboost.joblib",
    ]
    for spec in REMOTE_ARTIFACT_SPECS:
        assert "/" not in spec.hf_filename and "\\" not in spec.hf_filename
        assert spec.expected_sha256 == EXPECTED_AUTHORITATIVE_HASHES[spec.hf_filename]
    assert EXPECTED_FINAL_MODEL_SHA256 == EXPECTED_AUTHORITATIVE_HASHES["final_model.joblib"]
    assert EXPECTED_COMPARISON_MODEL_SHA256S == {
        "svr": EXPECTED_AUTHORITATIVE_HASHES["svr_rbf.joblib"],
        "random_forest": EXPECTED_AUTHORITATIVE_HASHES["random_forest.joblib"],
        "catboost": EXPECTED_AUTHORITATIVE_HASHES["catboost.joblib"],
    }


def test_hf_bootstrap_download_verifies_four_artifacts_and_rejects_wrong_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests 1-3: Mocked HF download fetches exact 4 root files and verifies SHA-256."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "hf_cache"
    payloads = _synthetic_hf_payloads(monkeypatch)
    calls: list[dict[str, Any]] = []

    def _fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        fname = kwargs["filename"]
        out_path = Path(kwargs["local_dir"]) / fname
        out_path.write_bytes(payloads[fname])
        return str(out_path)

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _fake_download)

    # Wrong repo ID must be rejected immediately with zero download attempts
    with pytest.raises(ArtifactBootstrapError, match="Unsupported HF_REPO_ID"):
        ensure_all_model_artifacts(
            cloud_root,
            cache_dir=cache_dir,
            repo_id_override="someone-else/wrong-repo",
            token_override="hf_FakeTokenValueForTesting001",
        )
    assert calls == []

    # Approved repo ID succeeds for all 4 root filenames
    res = ensure_all_model_artifacts(
        cloud_root,
        cache_dir=cache_dir,
        repo_id_override=APPROVED_HF_REPO_ID,
        token_override="hf_FakeTokenValueForTesting001",
    )
    assert res.source == "huggingface_cache"
    assert res.repo_id == APPROVED_HF_REPO_ID
    assert res.revision == "main"
    assert [c["filename"] for c in calls] == [
        "final_model.joblib",
        "svr_rbf.joblib",
        "random_forest.joblib",
        "catboost.joblib",
    ]
    assert all(c["repo_id"] == APPROVED_HF_REPO_ID for c in calls)
    for fname, raw_bytes in payloads.items():
        cached_file = cache_dir / fname
        assert cached_file.is_file()
        assert compute_file_sha256(cached_file) == _sha256_bytes(raw_bytes)


def test_hf_bootstrap_rejects_mismatched_downloaded_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 4: Downloaded file failing SHA-256 verification is rejected and not cached."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "hf_cache"
    _synthetic_hf_payloads(monkeypatch)

    def _tampered_download(**kwargs: Any) -> str:
        out_path = Path(kwargs["local_dir"]) / kwargs["filename"]
        out_path.write_bytes(b"corrupted-downloaded-bytes")
        return str(out_path)

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _tampered_download)

    with pytest.raises(ArtifactBootstrapError, match="failed SHA-256 verification"):
        ensure_all_model_artifacts(
            cloud_root,
            cache_dir=cache_dir,
            repo_id_override=APPROVED_HF_REPO_ID,
            token_override="hf_FakeTokenValueForTesting002",
        )

    assert not (cache_dir / "final_model.joblib").exists()
    assert not list(cache_dir.glob("*.partial"))


def test_hf_bootstrap_missing_secrets_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests 5-9: Missing secrets, auth failure, repo/file/revision 404, and network failures."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "hf_cache"
    monkeypatch.setattr("cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    monkeypatch.delenv("HF_REVISION", raising=False)

    # Test 6: Missing HF_REPO_ID
    monkeypatch.setenv("HF_TOKEN", "hf_FakeEnvToken123456")
    with pytest.raises(ArtifactBootstrapError, match="HF_REPO_ID"):
        resolve_hf_credentials(project_root=cloud_root)

    # Test 5: Missing HF_TOKEN
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_REPO_ID", APPROVED_HF_REPO_ID)
    with pytest.raises(ArtifactBootstrapError, match="HF_TOKEN"):
        resolve_hf_credentials(project_root=cloud_root)

    # Test 7: Auth failures (401 & 403)
    for status in (401, 403):
        monkeypatch.setattr(
            "cardekho.model_artifact_bootstrap.hf_hub_download",
            lambda code=status, **_kwargs: (_ for _ in ()).throw(
                _make_http_error(code, "Unauthorized")
            ),
        )
        with pytest.raises(ArtifactBootstrapError, match=f"HTTP {status}"):
            ensure_all_model_artifacts(
                cloud_root,
                cache_dir=cache_dir,
                repo_id_override=APPROVED_HF_REPO_ID,
                token_override="hf_FakeAuthFailToken999",
            )

    # Test 8: Repo / Revision / Entry not found & HTTP 404
    not_found_cases = [
        (
            _make_http_error(404, "Repository not found", RepositoryNotFoundError),
            "not found or is inaccessible",
        ),
        (
            _make_http_error(404, "Revision missing", RevisionNotFoundError),
            "revision 'main' was not found",
        ),
        (
            EntryNotFoundError("Entry missing"),
            "was not found at the root",
        ),
        (_make_http_error(404, "Not Found"), "HTTP 404"),
    ]
    for exc_obj, expected_substr in not_found_cases:

        def _raise_nf(err: Exception = exc_obj, **_kwargs: Any) -> str:
            raise err

        monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _raise_nf)
        with pytest.raises(ArtifactBootstrapError, match=expected_substr):
            ensure_all_model_artifacts(
                cloud_root,
                cache_dir=cache_dir,
                repo_id_override=APPROVED_HF_REPO_ID,
                token_override="hf_FakeNotFoundToken888",
            )

    # Test 9: Network / timeout / OS errors
    for net_exc in (ConnectionError("DNS failed"), TimeoutError("Timed out"), OSError("Reset")):

        def _raise_net(err: Exception = net_exc, **_kwargs: Any) -> str:
            raise err

        monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _raise_net)
        with pytest.raises(ArtifactBootstrapError, match="Network or download error"):
            ensure_all_model_artifacts(
                cloud_root,
                cache_dir=cache_dir,
                repo_id_override=APPROVED_HF_REPO_ID,
                token_override="hf_FakeNetToken777",
            )


def test_hf_cache_reuse_and_corrupted_cache_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests 10-11: Valid cache reuses with 0 downloads; corrupted entry re-downloads once."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir(parents=True)
    payloads = _synthetic_hf_payloads(monkeypatch)
    monkeypatch.setattr("cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)

    for fname, raw_bytes in payloads.items():
        (cache_dir / fname).write_bytes(raw_bytes)

    # Test 10: All 4 cached & valid -> 0 downloads (works even without HF credentials)
    download_calls: list[str] = []

    def _track_download(**kwargs: Any) -> str:
        fname = kwargs["filename"]
        download_calls.append(fname)
        out_path = Path(kwargs["local_dir"]) / fname
        out_path.write_bytes(payloads[fname])
        return str(out_path)

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _track_download)
    reused = ensure_all_model_artifacts(cloud_root, cache_dir=cache_dir)
    assert reused.source == "huggingface_cache"
    assert download_calls == []

    # Test 11: Corrupt one cached file -> deletes corrupted file and re-downloads only that file
    (cache_dir / "svr_rbf.joblib").write_bytes(b"corrupted-cache-file")
    recovered = ensure_all_model_artifacts(
        cloud_root,
        cache_dir=cache_dir,
        repo_id_override=APPROVED_HF_REPO_ID,
        token_override="hf_FakeCacheRecoveryToken123",
    )
    assert download_calls == ["svr_rbf.joblib"]
    assert recovered.verified_sha256["svr"] == _sha256_bytes(payloads["svr_rbf.joblib"])
    assert compute_file_sha256(cache_dir / "svr_rbf.joblib") == _sha256_bytes(
        payloads["svr_rbf.joblib"]
    )


def test_all_four_models_required_for_registry_and_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 12: Require all 4 models in registry/bootstrap and refuse partial availability."""
    # Test 12a: Partial failure raises ArtifactIntegrityError when require_all_available=True
    with pytest.raises(ArtifactIntegrityError, match="All four comparison models"):
        load_comparison_model_registry(
            REPO_ROOT,
            comparison_dir_override=tmp_path / "missing_comp_dir",
            require_all_available=True,
        )

    # Test 12b: Partial local artifacts without HF credentials refuses inference cleanly
    partial_repo = _create_empty_cloud_repo(tmp_path)
    payloads = _synthetic_hf_payloads(monkeypatch)
    (partial_repo / "models" / "final_model.joblib").write_bytes(payloads["final_model.joblib"])
    monkeypatch.setattr("cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    with pytest.raises(ArtifactBootstrapError, match="HF_REPO_ID"):
        ensure_all_model_artifacts(partial_repo, cache_dir=tmp_path / "empty_cache")


def test_local_development_workflow_preserved_without_hf_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 13: Local dev fallback returns source='local' with zero HF secrets/downloads."""
    if all((REPO_ROOT / spec.local_rel_path).is_file() for spec in REMOTE_ARTIFACT_SPECS):
        monkeypatch.setattr(
            "cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None
        )
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HF_REPO_ID", raising=False)
        monkeypatch.setattr(
            "cardekho.model_artifact_bootstrap.hf_hub_download",
            lambda **_k: (_ for _ in ()).throw(AssertionError("Must not call HF for local dev")),
        )
        local_res = ensure_all_model_artifacts(REPO_ROOT, cache_dir=tmp_path / "unused_cache")
        assert local_res.source == "local"
        assert local_res.final_model_path == (REPO_ROOT / "models" / "final_model.joblib").resolve()
        assert local_res.verified_sha256["xgboost"] == EXPECTED_FINAL_MODEL_SHA256


def test_existing_final_metadata_selection_lock_and_external_cache_comparison_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests 14-16: Verify final metadata, selection lock, and cached comparison metadata."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)

    x_syn, y_syn = _synthetic_frame()

    # Build tiny valid pipelines and place ONLY .joblib files into external cache_dir (just like HF)
    xgb_spec = ModelExperimentSpec(
        experiment_id="P07-TUNED-XGB-T012",
        model_family="XGBRegressor",
        model_variant="XGB(n=5)",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        estimator_params=(("n_estimators", 5), ("max_depth", 3), ("random_state", RANDOM_STATE)),
        rationale="Cloud sim XGB",
    )
    svr_spec = ModelExperimentSpec(
        experiment_id="P06-14-SVR-ROBUST-LOG1P",
        model_family="SVR",
        model_variant="SVR(rbf,C=10)",
        preprocessing_mode="config_c_robust",
        target_transform="log1p",
        estimator_params=(("kernel", "rbf"), ("C", 10.0), ("gamma", "scale"), ("epsilon", 0.1)),
        rationale="Cloud sim SVR",
    )
    rf_spec = ModelExperimentSpec(
        experiment_id="P07-TUNED-RF-T023",
        model_family="RandomForestRegressor",
        model_variant="RF(n=5)",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        estimator_params=(("n_estimators", 5), ("max_depth", 6), ("random_state", RANDOM_STATE)),
        rationale="Cloud sim RF",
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
        rationale="Cloud sim CatBoost",
    )

    fitted_hashes: dict[str, str] = {}
    for fname, spec in (
        ("final_model.joblib", xgb_spec),
        ("svr_rbf.joblib", svr_spec),
        ("random_forest.joblib", rf_spec),
        ("catboost.joblib", cat_spec),
    ):
        pipe = build_model_pipeline(spec)
        pipe.fit(x_syn, y_syn)
        out_path = cache_dir / fname
        joblib.dump(pipe, out_path)
        sha = compute_file_sha256(out_path)
        fitted_hashes[fname] = sha
        if fname != "final_model.joblib":
            # Write companion metadata into cloud_root/models/comparison/ (NOT cache_dir)
            meta_name = f"{out_path.stem}_metadata.json"
            (cloud_root / "models" / "comparison" / meta_name).write_text(
                json.dumps(
                    {
                        "experiment_id": spec.experiment_id,
                        "preprocessing_mode": spec.preprocessing_mode,
                        "target_transform": spec.target_transform,
                        "training_scope": TRAINING_SCOPE_LABEL,
                        "artifact_origin": ARTIFACT_ORIGIN_LABEL,
                        "approved_predictor_names": list(APPROVED_PREDICTOR_COLUMNS),
                        "artifact_sha256": sha,
                        "test_set_accessed": False,
                        "test_data_usage_statement": TEST_DATA_INTEGRITY_STATEMENT,
                    }
                ),
                encoding="utf-8",
            )

    # Tests 14-15: Verify final_model_metadata.json (4d10be0) & model_selection_lock.json (7f7c580)
    _patch_final_model_sha(monkeypatch, fitted_hashes["final_model.joblib"])
    monkeypatch.setattr(
        "cardekho.app_data.EXPECTED_COMPARISON_MODEL_SHA256S",
        {
            "svr": fitted_hashes["svr_rbf.joblib"],
            "random_forest": fitted_hashes["random_forest.joblib"],
            "catboost": fitted_hashes["catboost.joblib"],
        },
    )

    report = verify_artifact_integrity(
        cloud_root,
        model_path_override=cache_dir / "final_model.joblib",
    )
    assert report.is_ready_for_inference is True
    assert report.metadata_sha256 == EXPECTED_FINAL_METADATA_SHA256
    assert report.lock_sha256 == EXPECTED_SELECTION_LOCK_SHA256

    loaded_xgb, xgb_meta, _ = load_final_model_verified(
        cloud_root,
        model_path_override=cache_dir / "final_model.joblib",
    )
    assert isinstance(loaded_xgb.regressor_[1], XGBRegressor) or hasattr(loaded_xgb, "predict")
    assert xgb_meta["experiment_id"] == "P07-TUNED-XGB-T012"

    # Test 16: Registry resolves repo comparison *_metadata.json for cached .joblib paths
    registry = load_comparison_model_registry(
        cloud_root,
        artifact_paths_override={
            "svr": cache_dir / "svr_rbf.joblib",
            "random_forest": cache_dir / "random_forest.joblib",
            "catboost": cache_dir / "catboost.joblib",
        },
        final_model_path_override=cache_dir / "final_model.joblib",
        enforce_approved_hashes=True,
        require_all_available=True,
    )
    assert len(registry) == 4
    assert all(item.is_available for item in registry)

    # Confirm enforce_approved_hashes rejects a cached file with unapproved hash
    monkeypatch.setattr(
        "cardekho.app_data.EXPECTED_COMPARISON_MODEL_SHA256S",
        {
            "svr": "0" * 64,
            "random_forest": fitted_hashes["random_forest.joblib"],
            "catboost": fitted_hashes["catboost.joblib"],
        },
    )
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 verification failed"):
        load_comparison_model_registry(
            cloud_root,
            artifact_paths_override={
                "svr": cache_dir / "svr_rbf.joblib",
                "random_forest": cache_dir / "random_forest.joblib",
                "catboost": cache_dir / "catboost.joblib",
            },
            final_model_path_override=cache_dir / "final_model.joblib",
            enforce_approved_hashes=True,
            require_all_available=True,
        )

    # Confirm tampered selection lock fails cleanly
    lock_path = cloud_root / "models" / "model_selection_lock.json"
    lock_path.write_text('{"tampered": true}', encoding="utf-8")
    tampered_lock_report = verify_artifact_integrity(
        cloud_root,
        model_path_override=cache_dir / "final_model.joblib",
    )
    assert not tampered_lock_report.is_ready_for_inference
    assert not tampered_lock_report.lock_verified


def test_cloud_simulation_without_data_dir_performs_all_four_eur_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 17: App/inference succeeds with zero data/ directory via mocked HF cache bootstrap."""
    cloud_root = _create_empty_cloud_repo(tmp_path)
    assert not (cloud_root / "data").exists()
    assert not (cloud_root / "logs").exists()
    cache_dir = tmp_path / "cloud_cache"

    x_syn, y_syn = _synthetic_frame()
    staging = tmp_path / "hf_remote_staging"
    staging.mkdir(parents=True)

    specs = (
        (
            "final_model.joblib",
            ModelExperimentSpec(
                experiment_id="P07-TUNED-XGB-T012",
                model_family="XGBRegressor",
                model_variant="XGB(n=5)",
                preprocessing_mode="config_a_baseline",
                target_transform="log1p",
                estimator_params=(
                    ("n_estimators", 5),
                    ("max_depth", 3),
                    ("random_state", RANDOM_STATE),
                ),
                rationale="Cloud XGB",
            ),
        ),
        (
            "svr_rbf.joblib",
            ModelExperimentSpec(
                experiment_id="P06-14-SVR-ROBUST-LOG1P",
                model_family="SVR",
                model_variant="SVR(rbf,C=10)",
                preprocessing_mode="config_c_robust",
                target_transform="log1p",
                estimator_params=(
                    ("kernel", "rbf"),
                    ("C", 10.0),
                    ("gamma", "scale"),
                    ("epsilon", 0.1),
                ),
                rationale="Cloud SVR",
            ),
        ),
        (
            "random_forest.joblib",
            ModelExperimentSpec(
                experiment_id="P07-TUNED-RF-T023",
                model_family="RandomForestRegressor",
                model_variant="RF(n=5)",
                preprocessing_mode="config_a_baseline",
                target_transform="log1p",
                estimator_params=(
                    ("n_estimators", 5),
                    ("max_depth", 6),
                    ("random_state", RANDOM_STATE),
                ),
                rationale="Cloud RF",
            ),
        ),
        (
            "catboost.joblib",
            ModelExperimentSpec(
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
                rationale="Cloud CatBoost",
            ),
        ),
    )

    remote_hashes: dict[str, str] = {}
    for fname, spec in specs:
        pipe = build_model_pipeline(spec)
        pipe.fit(x_syn, y_syn)
        p = staging / fname
        joblib.dump(pipe, p)
        sha = compute_file_sha256(p)
        remote_hashes[fname] = sha
        if fname != "final_model.joblib":
            meta_path = cloud_root / "models" / "comparison" / f"{p.stem}_metadata.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "experiment_id": spec.experiment_id,
                        "preprocessing_mode": spec.preprocessing_mode,
                        "target_transform": spec.target_transform,
                        "training_scope": TRAINING_SCOPE_LABEL,
                        "artifact_origin": ARTIFACT_ORIGIN_LABEL,
                        "approved_predictor_names": list(APPROVED_PREDICTOR_COLUMNS),
                        "artifact_sha256": sha,
                        "test_set_accessed": False,
                        "test_data_usage_statement": TEST_DATA_INTEGRITY_STATEMENT,
                    }
                ),
                encoding="utf-8",
            )

    patched_specs = tuple(
        RemoteArtifactSpec(
            model_key=spec.model_key,
            hf_filename=spec.hf_filename,
            local_rel_path=spec.local_rel_path,
            expected_sha256=remote_hashes[spec.hf_filename],
        )
        for spec in REMOTE_ARTIFACT_SPECS
    )
    monkeypatch.setattr("cardekho.model_artifact_bootstrap.REMOTE_ARTIFACT_SPECS", patched_specs)
    _patch_final_model_sha(monkeypatch, remote_hashes["final_model.joblib"])
    monkeypatch.setattr(
        "cardekho.app_data.EXPECTED_COMPARISON_MODEL_SHA256S",
        {
            "svr": remote_hashes["svr_rbf.joblib"],
            "random_forest": remote_hashes["random_forest.joblib"],
            "catboost": remote_hashes["catboost.joblib"],
        },
    )

    def _mock_hf_download(**kwargs: Any) -> str:
        fname = kwargs["filename"]
        dst = Path(kwargs["local_dir"]) / fname
        shutil.copy2(staging / fname, dst)
        return str(dst)

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _mock_hf_download)

    boot = ensure_all_model_artifacts(
        cloud_root,
        cache_dir=cache_dir,
        repo_id_override=APPROVED_HF_REPO_ID,
        token_override="hf_CloudSimReadToken123456",
    )
    assert boot.source == "huggingface_cache"

    xgb_model, _, report = load_final_model_verified(
        cloud_root,
        model_path_override=boot.final_model_path,
    )
    assert report.is_ready_for_inference
    registry = load_comparison_model_registry(
        cloud_root,
        artifact_paths_override=boot.comparison_artifact_paths,
        final_model_path_override=boot.final_model_path,
        enforce_approved_hashes=True,
        require_all_available=True,
    )

    schema = load_reference_schema(cloud_root)
    val_res = validate_vehicle_inputs(
        {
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
        },
        schema,
    )
    assert val_res.is_valid and val_res.cleaned_df is not None
    xgb_pred = predict_vehicle_price(xgb_model, val_res.cleaned_df)
    comp = compare_top4_models(
        xgb_pred,
        build_input_df_from_summary(xgb_pred.input_summary),
        registry,
    )
    assert comp.available_count == 4
    assert comp.unavailable_count == 0
    assert all(e.formatted_price_eur.startswith("€") for e in comp.entries)


def test_zero_token_leakage_in_logs_exceptions_and_streamlit_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test 18: Fake HF_TOKEN is never leaked to logs, exceptions, or Streamlit AppTest UI."""
    fake_secret = "hf_SecretTestSentinelDoNotLeak999"
    assert fake_secret not in sanitize_secret_text(
        f"Bearer {fake_secret} failed",
        secrets=(fake_secret,),
    )
    assert "[REDACTED_HF_TOKEN]" in sanitize_secret_text(
        f"Bearer {fake_secret} failed",
        secrets=(fake_secret,),
    )

    cloud_root = _create_empty_cloud_repo(tmp_path)
    cache_dir = tmp_path / "cache"

    def _leaky_network_error(**_kwargs: Any) -> str:
        raise ConnectionError(f"Failed request using header Authorization: Bearer {fake_secret}")

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _leaky_network_error)

    with caplog.at_level(logging.DEBUG, logger="cardekho"):
        with pytest.raises(ArtifactBootstrapError) as exc_info:
            ensure_all_model_artifacts(
                cloud_root,
                cache_dir=cache_dir,
                repo_id_override=APPROVED_HF_REPO_ID,
                token_override=fake_secret,
            )

    assert fake_secret not in str(exc_info.value)
    assert "[REDACTED_HF_TOKEN]" in str(exc_info.value)
    assert fake_secret not in caplog.text

    # Also verify Streamlit AppTest Chapter 10 never displays the fake token in UI errors
    def _failing_bootstrap() -> SimpleNamespace:
        raise ArtifactBootstrapError(
            sanitize_secret_text(
                f"Network error contacting HF with {fake_secret}",
                secrets=(fake_secret,),
            )
        )

    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        monkeypatch.setattr("app.components.charts.cached_bootstrap_artifacts", _failing_bootstrap)
        monkeypatch.setattr(
            "cardekho.model_artifact_bootstrap._read_streamlit_secret",
            lambda _k: None,
        )
        monkeypatch.setenv("HF_TOKEN", fake_secret)
        monkeypatch.setenv("HF_REPO_ID", APPROVED_HF_REPO_ID)

        at = AppTest.from_file(str(REPO_ROOT / "app" / "Home.py"), default_timeout=30)
        at.run()
        assert not at.exception
        at.button(key="_hero_open_pred").click().run()
        assert not at.exception
        assert len(at.error) >= 1

        all_ui = "\n".join(
            str(el.value) for el in [*at.error, *at.warning, *at.info, *at.markdown, *at.caption]
        )
        assert fake_secret not in all_ui
        assert "Model artifacts could not be bootstrapped" in all_ui
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()


def test_random_forest_placeholder_unused_import_guard() -> None:
    """Sanity check ensuring RandomForestRegressor remains importable for pipeline loading."""
    assert RandomForestRegressor is not None


def _clear_hf_and_test_env(monkeypatch: pytest.MonkeyPatch, *extra_keys: str) -> None:
    for key in ("HF_TOKEN", "HF_REPO_ID", "HF_REVISION", *extra_keys):
        monkeypatch.delenv(key, raising=False)


def test_dotenv_credential_loading_precedence_and_cwd_independence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify .env loading, env > .env, st.secrets > env, CWD independence, and unrelated vars."""
    proj_root = _create_empty_cloud_repo(tmp_path / "proj")
    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir(parents=True)
    # Distractor .env in CWD must NEVER be loaded when project_root points to proj_root
    (other_cwd / ".env").write_text(
        "HF_TOKEN=hf_WrongCwdToken000000\nHF_REPO_ID=wrong/cwd-repo\n",
        encoding="utf-8",
    )

    dotenv_file = proj_root / ".env"
    dotenv_initial = (
        "CARDEKHO_ENV=development\n"
        "UNRELATED_EXISTING_KEY=keep_env_value\n"
        "HF_TOKEN=hf_DotenvTestToken111111\n"
        f"HF_REPO_ID={APPROVED_HF_REPO_ID}\n"
    )
    dotenv_file.write_text(dotenv_initial, encoding="utf-8")

    monkeypatch.setattr("cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None)
    _clear_hf_and_test_env(monkeypatch, "CARDEKHO_ENV", "UNRELATED_EXISTING_KEY")

    # 1, 2, 8, 9: Read HF_TOKEN & HF_REPO_ID from project-root .env regardless of CWD;
    # existing unrelated env vars remain untouched via override=False, and .env on disk is untouched
    monkeypatch.setenv("UNRELATED_EXISTING_KEY", "preexisting_from_shell")
    monkeypatch.chdir(other_cwd)

    repo_id, token, revision = resolve_hf_credentials(project_root=proj_root)
    assert repo_id == APPROVED_HF_REPO_ID
    assert token == "hf_DotenvTestToken111111"
    assert revision == DEFAULT_HF_REVISION
    assert os.getenv("UNRELATED_EXISTING_KEY") == "preexisting_from_shell"
    assert os.getenv("CARDEKHO_ENV") == "development"
    assert dotenv_file.read_text(encoding="utf-8") == dotenv_initial

    # 3: Environment variables take precedence over .env (override=False)
    _clear_hf_and_test_env(monkeypatch, "CARDEKHO_ENV", "UNRELATED_EXISTING_KEY")
    monkeypatch.setenv("HF_TOKEN", "hf_EnvOverrideToken222222")
    monkeypatch.setenv("HF_REPO_ID", APPROVED_HF_REPO_ID)
    monkeypatch.setenv("HF_REVISION", "v1-env")
    repo_id, token, revision = resolve_hf_credentials(project_root=proj_root)
    assert repo_id == APPROVED_HF_REPO_ID
    assert token == "hf_EnvOverrideToken222222"
    assert revision == "v1-env"

    # 4: Streamlit Secrets take precedence over both environment variables and .env
    mock_secrets = {
        "HF_TOKEN": "hf_StreamlitSecretToken333333",
        "HF_REPO_ID": APPROVED_HF_REPO_ID,
        "HF_REVISION": "main",
    }
    monkeypatch.setattr(
        "cardekho.model_artifact_bootstrap._read_streamlit_secret",
        lambda k: mock_secrets.get(k),
    )
    repo_id, token, revision = resolve_hf_credentials(project_root=proj_root)
    assert repo_id == APPROVED_HF_REPO_ID
    assert token == "hf_StreamlitSecretToken333333"
    assert revision == "main"


def test_dotenv_missing_file_missing_keys_and_no_token_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify missing .env, missing HF_TOKEN/HF_REPO_ID, and zero token leaks from .env."""
    monkeypatch.setattr("cardekho.model_artifact_bootstrap._read_streamlit_secret", lambda _k: None)

    # 7: Missing .env file returns False and raises clear error if no env/secrets set
    empty_proj = _create_empty_cloud_repo(tmp_path / "no_env")
    _clear_hf_and_test_env(monkeypatch)
    assert load_project_dotenv(empty_proj) is False
    with pytest.raises(ArtifactBootstrapError, match="HF_REPO_ID"):
        resolve_hf_credentials(project_root=empty_proj)

    # 5: Missing HF_TOKEN when only HF_REPO_ID is in .env
    only_repo_proj = _create_empty_cloud_repo(tmp_path / "only_repo")
    (only_repo_proj / ".env").write_text(
        f"HF_REPO_ID={APPROVED_HF_REPO_ID}\n",
        encoding="utf-8",
    )
    _clear_hf_and_test_env(monkeypatch)
    with pytest.raises(ArtifactBootstrapError, match="HF_TOKEN"):
        resolve_hf_credentials(project_root=only_repo_proj)

    # 6: Missing HF_REPO_ID when only HF_TOKEN is in .env (and token must NEVER leak in error)
    only_token_proj = _create_empty_cloud_repo(tmp_path / "only_token")
    secret_sentinel = "hf_DotenvSecretSentinelNoLeak777"
    (only_token_proj / ".env").write_text(
        f"HF_TOKEN={secret_sentinel}\n",
        encoding="utf-8",
    )
    _clear_hf_and_test_env(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="cardekho"):
        with pytest.raises(ArtifactBootstrapError, match="HF_REPO_ID") as exc_missing_repo:
            resolve_hf_credentials(project_root=only_token_proj)
    assert secret_sentinel not in str(exc_missing_repo.value)
    assert secret_sentinel not in caplog.text

    # 10: Token from .env also never leaks in download exception or logs
    full_proj = _create_empty_cloud_repo(tmp_path / "leaky_download")
    (full_proj / ".env").write_text(
        f"HF_TOKEN={secret_sentinel}\nHF_REPO_ID={APPROVED_HF_REPO_ID}\n",
        encoding="utf-8",
    )
    _clear_hf_and_test_env(monkeypatch)
    monkeypatch.setattr(
        "cardekho.model_artifact_bootstrap.hf_hub_download",
        lambda **_k: (_ for _ in ()).throw(
            ConnectionError(f"GET https://{secret_sentinel}@huggingface.co failed")
        ),
    )
    with caplog.at_level(logging.DEBUG, logger="cardekho"):
        with pytest.raises(ArtifactBootstrapError) as exc_dl:
            ensure_all_model_artifacts(full_proj, cache_dir=tmp_path / "cache")
    assert secret_sentinel not in str(exc_dl.value)
    assert "[REDACTED_HF_TOKEN]" in str(exc_dl.value)
    assert secret_sentinel not in caplog.text


def test_dotenv_git_security_and_cloud_secrets_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify .env is ignored by Git and local dotenv logic never breaks Streamlit Cloud."""
    # 11: Verify .gitignore policy and Git ignore check for .env
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text.splitlines()
    assert ".env.*" in gitignore_text.splitlines()
    assert "!.env.example" in gitignore_text.splitlines()

    check_ignore = subprocess.run(
        ["git", "check-ignore", ".env"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_ignore.returncode == 0

    ls_env = subprocess.run(
        ["git", "ls-files", ".env"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ls_env.stdout.strip() == ""

    # 12: Streamlit Cloud simulation with st.secrets configured and ZERO .env file
    cloud_root = _create_empty_cloud_repo(tmp_path / "streamlit_cloud")
    assert not (cloud_root / ".env").exists()
    cache_dir = tmp_path / "cloud_cache"
    payloads = _synthetic_hf_payloads(monkeypatch)
    _clear_hf_and_test_env(monkeypatch)

    cloud_secrets = {
        "HF_TOKEN": "hf_CloudSecretOnly444444",
        "HF_REPO_ID": APPROVED_HF_REPO_ID,
    }
    monkeypatch.setattr(
        "cardekho.model_artifact_bootstrap._read_streamlit_secret",
        lambda k: cloud_secrets.get(k),
    )

    seen_tokens: list[str] = []

    def _cloud_download(**kwargs: Any) -> str:
        seen_tokens.append(kwargs["token"])
        fname = kwargs["filename"]
        out_path = Path(kwargs["local_dir"]) / fname
        out_path.write_bytes(payloads[fname])
        return str(out_path)

    monkeypatch.setattr("cardekho.model_artifact_bootstrap.hf_hub_download", _cloud_download)

    res = ensure_all_model_artifacts(cloud_root, cache_dir=cache_dir)
    assert res.source == "huggingface_cache"
    assert res.repo_id == APPROVED_HF_REPO_ID
    assert seen_tokens == ["hf_CloudSecretOnly444444"] * 4


def test_gitattributes_preserves_locked_json_crlf_sha256_bytes() -> None:
    """Verify .gitattributes marks SHA-256-locked JSON manifests as -text with CRLF index blobs."""
    gitattributes = REPO_ROOT / ".gitattributes"
    assert gitattributes.is_file()
    lines = {
        line.strip()
        for line in gitattributes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert "models/final_model_metadata.json -text" in lines
    assert "models/model_selection_lock.json -text" in lines

    eol_proc = subprocess.run(
        [
            "git",
            "ls-files",
            "--eol",
            "models/final_model_metadata.json",
            "models/model_selection_lock.json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "i/crlf" in eol_proc.stdout
    assert "attr/-text" in eol_proc.stdout

    meta_blob = subprocess.check_output(
        ["git", "cat-file", "blob", ":models/final_model_metadata.json"],
        cwd=str(REPO_ROOT),
    )
    lock_blob = subprocess.check_output(
        ["git", "cat-file", "blob", ":models/model_selection_lock.json"],
        cwd=str(REPO_ROOT),
    )
    assert _sha256_bytes(meta_blob) == EXPECTED_FINAL_METADATA_SHA256
    assert _sha256_bytes(lock_blob) == EXPECTED_SELECTION_LOCK_SHA256


def test_cached_integrity_status_manifest_first_and_no_misleading_local_model_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify manifest-first check fails fast and HF failure omits local-binary-missing noise."""
    import app.components.charts as charts_mod

    cloud_root = _create_empty_cloud_repo(tmp_path)
    static_ok = verify_artifact_integrity(cloud_root, check_model_binary=False)
    assert static_ok.metadata_verified is True
    assert static_ok.lock_verified is True
    assert static_ok.errors == ()

    # Corrupt metadata -> fails fast before calling cached_bootstrap_artifacts
    (cloud_root / "models" / "final_model_metadata.json").write_text(
        '{"bad": true}', encoding="utf-8"
    )
    monkeypatch.setattr(
        charts_mod,
        "verify_artifact_integrity",
        lambda **kwargs: verify_artifact_integrity(cloud_root, **kwargs),
    )
    monkeypatch.setattr(
        charts_mod,
        "cached_bootstrap_artifacts",
        lambda: (_ for _ in ()).throw(AssertionError("Bootstrap must not run on bad manifest")),
    )
    bad_manifest_report = charts_mod.cached_integrity_status()
    assert not bad_manifest_report.is_ready_for_inference
    assert not bad_manifest_report.metadata_verified
    assert not any("Final model binary not found" in err for err in bad_manifest_report.errors)

    # Restore manifest, fail HF bootstrap -> report sanitized HF error only (no local-model msg)
    shutil.copy2(
        REPO_ROOT / "models" / "final_model_metadata.json",
        cloud_root / "models" / "final_model_metadata.json",
    )
    monkeypatch.setattr(
        charts_mod,
        "cached_bootstrap_artifacts",
        lambda: (_ for _ in ()).throw(
            ArtifactBootstrapError("Missing Hugging Face read credential 'HF_TOKEN'.")
        ),
    )
    hf_fail_report = charts_mod.cached_integrity_status()
    assert not hf_fail_report.is_ready_for_inference
    assert hf_fail_report.metadata_verified is True
    assert hf_fail_report.lock_verified is True
    assert hf_fail_report.errors == ("Missing Hugging Face read credential 'HF_TOKEN'.",)


def test_streamlit_secrets_toml_absent_nested_and_cache_dir_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Secrets TOML handling (absent, top-level, [huggingface]) and cache dir fallback."""
    from streamlit.runtime.secrets import Secrets

    from cardekho.model_artifact_bootstrap import _read_streamlit_secret, resolve_model_cache_dir

    # 1. Absent secrets.toml must return None without emitting st.error
    missing_toml = tmp_path / "does_not_exist_secrets.toml"
    orig_secrets_files = st.config.get_option("secrets.files")
    orig_secrets_obj = st.secrets
    orig_env_token = os.environ.get("HF_TOKEN")
    orig_env_repo = os.environ.get("HF_REPO_ID")
    try:
        st.config.set_option("secrets.files", [str(missing_toml)])
        sec_empty = Secrets()
        sec_empty.set_suppress_print_error_on_exception(False)
        st.secrets = sec_empty
        st_errors: list[str] = []
        monkeypatch.setattr(st, "error", lambda msg, **_kw: st_errors.append(str(msg)))
        assert _read_streamlit_secret("HF_TOKEN") is None
        assert st_errors == []

        # 2. Top-level TOML keys
        top_toml = tmp_path / "top_secrets.toml"
        top_toml.write_text(
            f'HF_TOKEN = "hf_TopLevelTomlToken111"\nHF_REPO_ID = "{APPROVED_HF_REPO_ID}"\n',
            encoding="utf-8",
        )
        st.config.set_option("secrets.files", [str(top_toml)])
        st.secrets = Secrets()
        assert _read_streamlit_secret("HF_TOKEN") == "hf_TopLevelTomlToken111"
        assert _read_streamlit_secret("HF_REPO_ID") == APPROVED_HF_REPO_ID

        # 3. Nested [huggingface] TOML table fallback
        nested_toml = tmp_path / "nested_secrets.toml"
        nested_toml.write_text(
            "[huggingface]\n"
            'HF_TOKEN = "hf_NestedTomlToken222"\n'
            f'HF_REPO_ID = "{APPROVED_HF_REPO_ID}"\n',
            encoding="utf-8",
        )
        st.config.set_option("secrets.files", [str(nested_toml)])
        st.secrets = Secrets()
        assert _read_streamlit_secret("HF_TOKEN") == "hf_NestedTomlToken222"
        assert _read_streamlit_secret("HF_REPO_ID") == APPROVED_HF_REPO_ID
    finally:
        st.secrets = orig_secrets_obj
        st.config.set_option("secrets.files", orig_secrets_files)
        if orig_env_token is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = orig_env_token
        if orig_env_repo is None:
            os.environ.pop("HF_REPO_ID", None)
        else:
            os.environ["HF_REPO_ID"] = orig_env_repo

    # 4. Cache dir fallback when default Path.home() is unwritable, while explicit override raises
    monkeypatch.delenv("CARDEKHO_MODEL_CACHE_DIR", raising=False)
    blocked_home = tmp_path / "blocked_home"
    monkeypatch.setattr(Path, "home", lambda: blocked_home)
    orig_mkdir = Path.mkdir

    def _fail_home_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if blocked_home in self.parents or self == blocked_home:
            raise PermissionError("Home directory is read-only")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _fail_home_mkdir)
    fallback_cache = resolve_model_cache_dir()
    assert fallback_cache.is_dir()
    assert fallback_cache.name == "models"
    assert fallback_cache.parent.name == "cardekho"
    with pytest.raises(PermissionError):
        resolve_model_cache_dir(cache_dir_override=blocked_home / "explicit_cache")
