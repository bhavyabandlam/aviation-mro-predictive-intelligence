"""Read-only consistency checks for published FD003 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from aviation_mro.persistence.fd003_parquet import current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd003"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "fd003"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
REQUIRED_PATHS = [
    RAW_DIR / "train_FD003.txt",
    RAW_DIR / "test_FD003.txt",
    RAW_DIR / "RUL_FD003.txt",
    PROCESSED_DIR / "CURRENT",
    MODELS_DIR / "fd003_rul_selected_v1.joblib",
    MODELS_DIR / "fd003_anomaly_v1.joblib",
    REPORTS_DIR / "model_card_fd003_rul.json",
    REPORTS_DIR / "model_card_fd003_anomaly.json",
    REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
    REPORTS_DIR / "fd003_diagnostics" / "fd003_diagnostics.json",
    REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json",
]
MISSING_PATHS = [path for path in REQUIRED_PATHS if not path.is_file()]

pytestmark = pytest.mark.skipif(
    bool(MISSING_PATHS),
    reason="requires raw and ignored published FD003 artifacts; missing: "
    + ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in MISSING_PATHS),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_finite(value: Any) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _assert_finite(child)
    elif isinstance(value, list):
        for child in value:
            _assert_finite(child)
    elif isinstance(value, (int, float, np.number)):
        assert np.isfinite(value)


def test_published_models_reports_and_processed_hashes_are_consistent() -> None:
    rul_card = json.loads((REPORTS_DIR / "model_card_fd003_rul.json").read_text(encoding="utf-8"))
    anomaly_card = json.loads(
        (REPORTS_DIR / "model_card_fd003_anomaly.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (REPORTS_DIR / "fd003_rul_official_test_evaluation.json").read_text(encoding="utf-8")
    )
    diagnostic = json.loads(
        (REPORTS_DIR / "fd003_diagnostics" / "fd003_diagnostics.json").read_text(encoding="utf-8")
    )
    explanation = json.loads(
        (REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json").read_text(encoding="utf-8")
    )

    assert _sha256(RAW_DIR / "train_FD003.txt") == rul_card["training_sha256"]
    assert anomaly_card["training_sha256"] == rul_card["training_sha256"]
    assert _sha256(RAW_DIR / "test_FD003.txt") == evaluation["test_sha256"]
    assert _sha256(RAW_DIR / "RUL_FD003.txt") == evaluation["rul_sha256"]
    assert (
        evaluation["selected_model_metrics"]
        == rul_card["official_test_evaluation"]["selected_model_metrics"]
    )
    assert rul_card["selected_features"]
    assert rul_card["sensor_10_included"] is False
    assert explanation["feature_names"] == rul_card["selected_features"]

    rul_model = joblib.load(MODELS_DIR / "fd003_rul_selected_v1.joblib")
    anomaly_model = joblib.load(MODELS_DIR / "fd003_anomaly_v1.joblib")
    assert rul_model.training_sha256 == rul_card["training_sha256"]
    assert rul_model.feature_names == rul_card["selected_features"]
    assert anomaly_model.training_sha256 == anomaly_card["training_sha256"]
    assert anomaly_model.feature_names == anomaly_card["feature_names"]

    version = current_version_dir(PROCESSED_DIR)
    metadata = json.loads((version / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["train_rows"] == 24720
    assert metadata["test_rows"] == 16596
    for file_metadata in metadata["files"].values():
        published = version / file_metadata["path"]
        assert published.is_file()
        assert _sha256(published) == file_metadata["sha256"]
    train = pd.read_parquet(version / "train_processed.parquet")
    assert train["unit_id"].nunique() == 100
    assert np.isfinite(train.select_dtypes(include="number").to_numpy(dtype=float)).all()

    _assert_finite(evaluation)
    _assert_finite(diagnostic)
    _assert_finite(explanation)
    assert "official_test_file_loaded" in diagnostic
    assert "not confirmed" in anomaly_card["limitations"][0].lower()
    shap_reference = pd.read_csv(
        REPORTS_DIR / "fd003_diagnostics" / "fd003_rul_shap_importance.csv"
    )
    shap_output = pd.DataFrame(explanation["global_importance"])
    assert shap_reference["feature"].tolist() == shap_output["feature"].tolist()
    np.testing.assert_allclose(
        shap_reference["mean_abs_shap"].to_numpy(dtype=float),
        shap_output["mean_abs_shap"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )
