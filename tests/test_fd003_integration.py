"""Temporary-output FD003 registry/model/explainer integration smoke tests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import joblib
import pytest

from aviation_mro.explainability import fd003_rul_explainer
from aviation_mro.persistence.database import MRODatabase
from aviation_mro.services import model_registry
from aviation_mro.services.model_registry import ModelRegistryEntry, ModelRegistryService
from tests.fd003_phase4_test_utils import create_fd003_explainer_fixture

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = PROJECT_ROOT / "models" / "fd003_rul_selected_v1.joblib"
REAL_TRAIN_PARQUET = PROJECT_ROOT / "data" / "processed" / "fd003"
REAL_RUL_CARD = PROJECT_ROOT / "reports" / "model_card_fd003_rul.json"
REAL_RUL_EVALUATION = PROJECT_ROOT / "reports" / "fd003_rul_official_test_evaluation.json"
REAL_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd003"
HAS_REAL_PHASE2 = (
    REAL_MODEL.is_file()
    and REAL_RUL_CARD.is_file()
    and REAL_RUL_EVALUATION.is_file()
    and (REAL_TRAIN_PARQUET / "CURRENT").is_file()
    and (REAL_RAW_DIR / "train_FD003.txt").is_file()
    and (REAL_RAW_DIR / "test_FD003.txt").is_file()
    and (REAL_RAW_DIR / "RUL_FD003.txt").is_file()
)


def _entry(model_id: str) -> ModelRegistryEntry:
    return ModelRegistryEntry(
        model_id=model_id,
        model_name=model_id,
        version="1",
        algorithm="test",
        dataset_fingerprint={},
        features=[],
        params={},
        metrics={},
        random_seed=42,
        artifact_path="",
        training_date=None,
    )


def test_registry_discovers_fd003_and_keeps_fd001_fd002_entries(tmp_path, monkeypatch) -> None:
    fixture = create_fd003_explainer_fixture(tmp_path)
    model_dir = fixture["models_dir"]
    reports_dir = fixture["reports_dir"]
    (model_dir / "fd003_anomaly_v1.joblib").write_bytes(b"")
    (reports_dir / "fd003_rul_official_test_evaluation.json").write_text(
        json.dumps(
            {
                "selected_model_metrics": {"mae": 13.8, "rmse": 18.7, "r2": 0.79},
                "dummy_mean_baseline_metrics": {"mae": 38.0, "rmse": 45.0, "r2": -0.18},
                "bias": 1.7,
                "median_absolute_error": 8.4,
                "max_absolute_error": 56.0,
                "n_test_engines": 100,
                "test_sha256": "test-hash",
                "rul_sha256": "rul-hash",
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "model_card_fd003_rul.json").write_text(
        json.dumps(
            {
                "artifact": "fd003_rul_selected_v1.joblib",
                "training_sha256": "train-hash",
                "selected_model": "RandomForest",
                "selected_scaling": "none",
                "sensor_10_included": False,
                "selected_features": ["engine_age", "sensor_02_rollmean5"],
                "rul_cap": 125,
                "seed": 42,
                "cv_folds": 5,
                "candidate_parameters": {"RandomForest": {"n_estimators": 20}},
                "cv_summary": [
                    {
                        "model": "RandomForest",
                        "scaling": "none",
                        "include_sensor_10": False,
                        "mean_cv_mae": 9.6,
                        "mean_cv_rmse": 15.3,
                        "mean_cv_r2": 0.85,
                        "std_cv_mae": 1.3,
                        "std_cv_rmse": 1.9,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "model_card_fd003_anomaly.json").write_text(
        json.dumps(
            {
                "algorithm": "IsolationForest",
                "training_sha256": "train-hash",
                "seed": 42,
                "contamination_assumption": 0.05,
                "threshold": 0.0,
                "feature_names": ["engine_age", "sensor_02_rollmean5"],
                "early_life_window": {"fraction": 0.2},
                "engine_disjoint": True,
                "training_early_candidate_rate": 0.05,
                "training_early_candidates": 20,
                "validation_candidate_rate": 0.24,
                "validation_candidates": 24,
                "validation_rows": 100,
                "candidate_sensor_context": {"top_sensors": [{"sensor": "sensor_02", "count": 20}]},
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "fd003_rul_selected_v1.joblib").touch()
    monkeypatch.setattr(model_registry, "MODELS_DIR", model_dir)
    monkeypatch.setattr(model_registry, "REPORTS_DIR", reports_dir)

    database = MRODatabase(tmp_path / "registry.db")
    database.create_schema()
    service = ModelRegistryService(database)
    service._build_rul_v1_entry = lambda: _entry("rul_v1")
    service._build_rul_v2_entry = lambda: _entry("rul_v2")
    service._build_anomaly_entry = lambda: _entry("anomaly_v1")
    registered = service.register_saved_artefacts()
    entries = {entry.model_id: entry for entry in registered}

    assert {"rul_v1", "rul_v2", "anomaly_v1", "fd003_rul_v1", "fd003_anomaly_v1"}.issubset(entries)
    rul = entries["fd003_rul_v1"]
    assert rul.dataset_fingerprint == {
        "train_FD003.txt": "train-hash",
        "test_FD003.txt": "test-hash",
        "RUL_FD003.txt": "rul-hash",
    }
    assert rul.metrics["cv_rmse"] == 15.3
    assert rul.metrics["test_rmse"] == 18.7
    assert "no nasa asymmetric score" in rul.notes.lower()
    anomaly = entries["fd003_anomaly_v1"]
    assert anomaly.metrics["validation_candidate_rate"] == 0.24
    assert "unsupervised" in anomaly.notes.lower()
    assert "not confirmed" in anomaly.notes.lower()
    assert Path(rul.artifact_path).parent == model_dir


def test_missing_fd003_ignored_artifacts_return_none(tmp_path, monkeypatch) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "model_card_fd003_rul.json").write_text("{}", encoding="utf-8")
    (reports / "model_card_fd003_anomaly.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(model_registry, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(model_registry, "REPORTS_DIR", reports)
    database = MRODatabase(tmp_path / "registry.db")
    database.create_schema()
    service = ModelRegistryService(database)
    assert service._build_fd003_rul_entry() is None
    assert service._build_fd003_anomaly_entry() is None


@pytest.mark.skipif(not HAS_REAL_PHASE2, reason="requires ignored local FD003 Phase 2 artifacts")
def test_real_frozen_model_load_and_explainer_output_stay_in_tmp_path(tmp_path) -> None:
    fixture = create_fd003_explainer_fixture(tmp_path / "fixture")
    copied_models = tmp_path / "frozen_models"
    copied_reports = tmp_path / "frozen_reports"
    copied_models.mkdir()
    copied_reports.mkdir()
    shutil.copy2(REAL_MODEL, copied_models / REAL_MODEL.name)
    shutil.copy2(REAL_RUL_CARD, copied_reports / REAL_RUL_CARD.name)
    actual_artifact = joblib.load(copied_models / REAL_MODEL.name)
    assert actual_artifact.selected_model_name == "RandomForest"
    card = json.loads((copied_reports / REAL_RUL_CARD.name).read_text(encoding="utf-8"))
    evaluation = json.loads(REAL_RUL_EVALUATION.read_text(encoding="utf-8"))

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert sha256(REAL_RAW_DIR / "train_FD003.txt") == card["training_sha256"]
    assert actual_artifact.training_sha256 == card["training_sha256"]
    assert sha256(REAL_RAW_DIR / "test_FD003.txt") == evaluation["test_sha256"]
    assert sha256(REAL_RAW_DIR / "RUL_FD003.txt") == evaluation["rul_sha256"]

    config = fd003_rul_explainer.FD003ExplainerConfig(
        models_dir=copied_models,
        reports_dir=copied_reports,
        processed_dir=REAL_TRAIN_PARQUET,
        sample_size=120,
        n_shap_rows=48,
        n_local_per_group=2,
    )
    result = fd003_rul_explainer.run(config)
    output = fd003_rul_explainer.save(result, tmp_path / "output" / "summary.json")
    assert output.is_relative_to(tmp_path)
    assert result.feature_names == actual_artifact.feature_names
    assert result.consistency["passed"] is True
    assert result.n_global_rows_explained == 48
    assert result.n_sampled_training_rows == 120
    assert result.random_seed == 42
    assert "matches the Phase 3 diagnostics sample procedure" in result.sampling_method
    assert not (fixture["reports_dir"] / "explainability").exists()
