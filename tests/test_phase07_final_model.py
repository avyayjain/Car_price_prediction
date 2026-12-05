"""Unit and integration tests for Phase 07 locking, refit, artifacts, and test isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardekho.cleaning_rules import (
    DOMAIN_FEATURE_COLUMNS,
    DQ_FLAG_COLUMNS,
    RECORD_ID_COLUMN,
    TARGET_COLUMN,
    compute_file_sha256,
)
from cardekho.final_evaluation import (
    evaluate_locked_model_once_on_test,
    generate_phase07_test_figures,
    update_experiment_log_with_phase07,
    verify_test_set_boundary,
)
from cardekho.final_model import (
    PHASE06_CHAMPION_ID,
    combine_train_validation_strictly,
    compare_candidates_on_validation,
    lock_selected_candidate,
    refit_locked_model_on_train_val,
    select_final_candidate,
)
from cardekho.model_artifacts import (
    PROVISIONAL_CANDIDATE_FILENAME,
    PROVISIONAL_METADATA_FILENAME,
    load_final_model_bundle,
    load_selection_lock,
    save_final_model_bundle,
    save_selection_lock,
    verify_final_metadata,
)
from cardekho.model_registry import RANDOM_STATE, ModelExperimentSpec


def _synthetic_partition_df(
    n_rows: int = 40,
    *,
    seed: int = 55,
    id_prefix: str = "cdk_p7",
    id_offset: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = rng.choice(["Maruti", "Hyundai", "Honda", "Toyota"], size=n_rows)
    models = rng.choice(["Swift", "i20", "City", "Innova"], size=n_rows)
    age = rng.integers(1, 11, size=n_rows)
    km = rng.integers(10_000, 110_000, size=n_rows)
    power = np.round(rng.uniform(70.0, 160.0, size=n_rows), 1)
    engine = rng.choice([1197, 1498, 1995], size=n_rows)
    mileage = np.round(rng.uniform(13.0, 24.0, size=n_rows), 2)
    seats = rng.choice([5.0, 7.0], size=n_rows)
    price = 380_000 + power * 4_100 - age * 30_000 - km * 0.7 + rng.normal(0, 15_000, n_rows)
    selling_price = np.maximum(np.round(price), 120_000).astype("int64")

    df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: [f"{id_prefix}_{i + id_offset:05d}" for i in range(n_rows)],
            "brand": brands,
            "model": models,
            "vehicle_age": age,
            "km_driven": km,
            "seller_type": rng.choice(["Dealer", "Individual"], size=n_rows),
            "fuel_type": rng.choice(["Petrol", "Diesel"], size=n_rows),
            "transmission_type": rng.choice(["Manual", "Automatic"], size=n_rows),
            "mileage": mileage,
            "engine": engine,
            "max_power": power,
            "seats": seats,
            TARGET_COLUMN: selling_price,
        }
    )
    for flag in DQ_FLAG_COLUMNS:
        df[flag] = False
    return df


def _fast_xgb_spec(exp_id: str = "SYN-XGB-FAST") -> ModelExperimentSpec:
    return ModelExperimentSpec(
        experiment_id=exp_id,
        model_family="XGBRegressor",
        model_variant="XGB(n=25)",
        preprocessing_mode="config_a_baseline",
        target_transform="log1p",
        estimator_params=(
            ("n_estimators", 25),
            ("max_depth", 4),
            ("learning_rate", 0.08),
            ("tree_method", "hist"),
            ("random_state", RANDOM_STATE),
            ("n_jobs", 1),
            ("verbosity", 0),
        ),
        rationale="synthetic fast xgb",
    )


def test_selection_parsimony_guard_and_lock_immutability(tmp_path: Path) -> None:
    comp_df = pd.DataFrame(
        [
            {
                "experiment_id": PHASE06_CHAMPION_ID,
                "model_family": "XGBRegressor",
                "model_variant": "Phase06",
                "preprocessing_mode": "config_a_baseline",
                "target_transform": "log1p",
                "cv_mae_mean": 99_000.0,
                "cv_mae_std": 1_900.0,
                "cv_rmse_mean": 265_000.0,
                "cv_rmse_std": 85_000.0,
                "cv_r2_mean": 0.90,
                "cv_mdape_mean": 9.7,
                "val_mae": 100_071.25,
                "val_rmse": 600_000.0,
                "val_r2": 0.72,
                "val_mdape": 9.70,
                "mae_gap_val_minus_cv": 1_071.25,
                "mae_rel_gap_pct": 1.08,
                "val_negative_pred_count": 0,
                "val_min_pred_inr": 65_000.0,
                "train_fit_time_sec": 0.8,
                "val_predict_time_sec": 0.03,
            },
            {
                "experiment_id": "P07-TUNED-XGB-T001",
                "model_family": "XGBRegressor",
                "model_variant": "TunedXGB",
                "preprocessing_mode": "config_a_baseline",
                "target_transform": "log1p",
                "cv_mae_mean": 98_950.0,
                "cv_mae_std": 1_900.0,
                "cv_rmse_mean": 265_000.0,
                "cv_rmse_std": 85_000.0,
                "cv_r2_mean": 0.90,
                "cv_mdape_mean": 9.7,
                "val_mae": 100_020.00,  # Only 51 INR gain (< 250) and worse RMSE/R2/MdAPE
                "val_rmse": 630_000.0,
                "val_r2": 0.69,
                "val_mdape": 9.85,
                "mae_gap_val_minus_cv": 1_070.0,
                "mae_rel_gap_pct": 1.08,
                "val_negative_pred_count": 0,
                "val_min_pred_inr": 66_000.0,
                "train_fit_time_sec": 1.5,
                "val_predict_time_sec": 0.04,
            },
        ]
    )

    _, chosen_id, rationale = select_final_candidate(comp_df, min_meaningful_mae_gain_inr=250.0)
    assert chosen_id == PHASE06_CHAMPION_ID
    assert "Retained Phase 06 benchmark" in rationale

    specs_by_id = {
        PHASE06_CHAMPION_ID: _fast_xgb_spec(PHASE06_CHAMPION_ID),
        "P07-TUNED-XGB-T001": _fast_xgb_spec("P07-TUNED-XGB-T001"),
    }
    lock_out = lock_selected_candidate(
        comp_df,
        specs_by_id,
        train_sha256="tr_sha",
        validation_sha256="va_sha",
        models_dir=tmp_path,
        allow_overwrite=False,
    )
    loaded_lock = load_selection_lock(lock_out["lock_path"])
    assert loaded_lock["test_set_accessed"] is False
    assert loaded_lock["lock_immutable"] is True

    # Immutability check: second write without allow_overwrite raises FileExistsError
    with pytest.raises(FileExistsError, match="already exists"):
        save_selection_lock(loaded_lock, tmp_path, allow_overwrite=False)

    # Protected Phase 06 artifact check
    with pytest.raises(RuntimeError, match="protected Phase 06 artifact"):
        save_selection_lock(
            loaded_lock,
            tmp_path,
            filename=PROVISIONAL_METADATA_FILENAME,
            allow_overwrite=True,
        )


def test_combined_train_val_refit_and_strict_test_boundary(tmp_path: Path) -> None:
    train_df = _synthetic_partition_df(n_rows=40, seed=1, id_offset=0)
    val_df = _synthetic_partition_df(n_rows=15, seed=2, id_offset=100)
    test_df = _synthetic_partition_df(n_rows=15, seed=3, id_offset=200)

    # Create synthetic provisional Phase 06 artifacts to ensure never overwritten
    (tmp_path / PROVISIONAL_CANDIDATE_FILENAME).write_bytes(b"p06_model")
    (tmp_path / PROVISIONAL_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    p06_hash = compute_file_sha256(tmp_path / PROVISIONAL_CANDIDATE_FILENAME)

    # Row count enforcement fails when combined count != expected
    with pytest.raises(ValueError, match="row count mismatch"):
        combine_train_validation_strictly(train_df, val_df, expected_combined_rows=999)

    spec_tuned = _fast_xgb_spec("P07-SYN-TUNED")
    spec_bench = _fast_xgb_spec(PHASE06_CHAMPION_ID)
    cv_summaries = {
        spec_tuned.experiment_id: {
            "cv_mae_mean": 45_000.0,
            "cv_mae_std": 2_000.0,
            "cv_rmse_mean": 60_000.0,
            "cv_rmse_std": 3_000.0,
            "cv_r2_mean": 0.90,
            "cv_mdape_mean": 6.5,
        },
        spec_bench.experiment_id: {
            "cv_mae_mean": 48_000.0,
            "cv_mae_std": 2_200.0,
            "cv_rmse_mean": 64_000.0,
            "cv_rmse_std": 3_100.0,
            "cv_r2_mean": 0.88,
            "cv_mdape_mean": 7.0,
        },
    }

    val_comp = compare_candidates_on_validation(
        [spec_tuned],
        cv_summaries,
        train_df,
        val_df,
        benchmark_spec=spec_bench,
        benchmark_cv_summary=cv_summaries[PHASE06_CHAMPION_ID],
    )
    lock_out = lock_selected_candidate(
        val_comp["comparison_df"],
        val_comp["specs_by_id"],
        train_sha256="syn_tr",
        validation_sha256="syn_va",
        models_dir=tmp_path,
        min_meaningful_mae_gain_inr=0.0,
    )
    locked_spec = lock_out["selected_spec"]
    lock_payload = lock_out["lock_payload"]

    refit_out = refit_locked_model_on_train_val(
        locked_spec,
        lock_payload,
        train_df,
        val_df,
        expected_combined_rows=len(train_df) + len(val_df),
    )
    assert refit_out["combined_row_count"] == 55

    # Persist test_df + manifest cleanly to verify SHA-256 & manifest boundary
    test_csv = tmp_path / "test.csv"
    test_df.to_csv(test_csv, index=False)
    test_sha = compute_file_sha256(test_csv)
    manifest_df = pd.DataFrame(
        {
            RECORD_ID_COLUMN: list(train_df[RECORD_ID_COLUMN])
            + list(val_df[RECORD_ID_COLUMN])
            + list(test_df[RECORD_ID_COLUMN]),
            "partition": ["train"] * len(train_df)
            + ["validation"] * len(val_df)
            + ["test"] * len(test_df),
        }
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_test_set_boundary(
            test_csv,
            manifest_df,
            refit_out["combined_record_ids"],
            expected_test_sha256="wrong_hash",
            expected_test_rows=len(test_df),
        )

    # Overlap detection
    with pytest.raises(ValueError, match="Split leakage detected"):
        verify_test_set_boundary(
            test_csv,
            manifest_df,
            refit_out["combined_record_ids"] | {str(test_df.iloc[0][RECORD_ID_COLUMN])},
            expected_test_sha256=test_sha,
            expected_test_rows=len(test_df),
        )

    verified_test_df, verified_sha = verify_test_set_boundary(
        test_csv,
        manifest_df,
        refit_out["combined_record_ids"],
        expected_test_sha256=test_sha,
        expected_test_rows=len(test_df),
    )

    # Single evaluation without calling fit again
    model = refit_out["fitted_model"]
    fit_calls_after = {"count": 0}
    orig_fit = model.fit

    def _forbidden_fit(*args, **kwargs):  # type: ignore[no-untyped-def]
        fit_calls_after["count"] += 1
        return orig_fit(*args, **kwargs)

    model.fit = _forbidden_fit  # type: ignore[method-assign]
    test_eval = evaluate_locked_model_once_on_test(
        model,
        locked_spec,
        lock_payload,
        verified_test_df,
    )
    assert fit_calls_after["count"] == 0
    assert len(test_eval["test_predictions_df"]) == len(test_df)
    assert set(test_eval["test_predictions_df"][RECORD_ID_COLUMN]) == set(test_df[RECORD_ID_COLUMN])
    model.fit = orig_fit

    # Save bundle, verify metadata completeness, reload bit-exact predictions
    model_path, meta_path = save_final_model_bundle(
        locked_spec,
        model,
        lock_payload=lock_payload,
        train_validation_row_count=refit_out["combined_row_count"],
        test_sha256=verified_sha,
        final_test_metrics=test_eval["test_metrics"],
        models_dir=tmp_path,
    )
    assert model_path.exists() and meta_path.exists()
    assert compute_file_sha256(tmp_path / PROVISIONAL_CANDIDATE_FILENAME) == p06_hash

    reloaded_model, meta = load_final_model_bundle(tmp_path)
    verify_final_metadata(meta)
    assert meta["approved_predictor_names"] == list(DOMAIN_FEATURE_COLUMNS)
    assert meta["train_validation_row_count"] == 55
    assert "strictly once" in meta["test_evaluation_statement"]

    reloaded_preds = np.asarray(
        reloaded_model.predict(test_df.loc[:, list(DOMAIN_FEATURE_COLUMNS)]),
        dtype=np.float64,
    )
    np.testing.assert_allclose(test_eval["y_pred"], reloaded_preds, rtol=1e-12, atol=1e-9)

    with pytest.raises(ValueError, match="missing required fields"):
        verify_final_metadata({"phase": "Phase 07"})

    figs = generate_phase07_test_figures(
        test_eval["test_predictions_df"],
        test_eval["test_metrics"],
        experiment_id=locked_spec.experiment_id,
        figures_dir=tmp_path / "figs",
    )
    assert figs["test_actual_vs_predicted"].exists()
    assert figs["test_residual_analysis"].exists()

    # Experiment log preservation
    log_path = tmp_path / "experiment_log.csv"
    pd.DataFrame([{"experiment_id": "P06-01", "phase": "Phase 06"}]).to_csv(log_path, index=False)
    update_experiment_log_with_phase07(
        log_path,
        study_results={},
        config_comparison_df=pd.DataFrame(),
        ranked_val_df=lock_out["ranked_comparison_df"],
        locked_spec=locked_spec,
        test_metrics=test_eval["test_metrics"],
        refit_time_sec=refit_out["refit_time_sec"],
    )
    logged = pd.read_csv(log_path)
    assert (logged["phase"] == "Phase 06").sum() == 1
    assert (logged["phase"] == "Phase 07").sum() >= 2
    assert json.loads(meta_path.read_text(encoding="utf-8"))["test_sha256"] == test_sha
