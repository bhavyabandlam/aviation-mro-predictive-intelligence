"""Grouped-CV, leakage and official FD003 RUL evaluation tests."""

from __future__ import annotations

import json

import pytest
from sklearn.dummy import DummyRegressor

from aviation_mro.models import fd003_rul
from aviation_mro.models.fd003_rul import (
    ARTIFACT_NAME,
    OFFICIAL_EVAL_NAME,
    run_fd003_rul,
)
from tests.fd003_test_utils import write_fd003_dataset


def test_grouped_cv_freeze_and_one_shot_official_evaluation(tmp_path, monkeypatch) -> None:
    raw = tmp_path / "raw"
    models = tmp_path / "models"
    reports = tmp_path / "reports"
    write_fd003_dataset(raw, n_train=20, train_cycles=6, n_test=4, test_cycles=3)
    model_names = list(fd003_rul.get_fd003_candidates())
    monkeypatch.setattr(
        fd003_rul,
        "get_fd003_candidates",
        lambda seed: {name: DummyRegressor(strategy="mean") for name in model_names},
    )

    artifact, official = run_fd003_rul(
        raw_dir=raw,
        models_dir=models,
        reports_dir=reports,
        evaluate_official=True,
    )
    assert official is not None
    assert artifact.cv_folds == 5
    assert artifact.seed == 42
    assert (models / ARTIFACT_NAME).is_file()
    assert official["n_test_engines"] == 4
    card = json.loads((reports / "model_card_fd003_rul.json").read_text(encoding="utf-8"))
    assert card["sensor_10_included"] == artifact.include_sensor_10
    assert card["leakage_controls"]["sensor_filter_imputer_scaler_fit_per_training_fold"]
    assert card["official_test_evaluation"]["methodology"].startswith("Official RUL labels")
    assert (reports / "fd003_rul_cv_comparison.csv").is_file()
    assert (reports / "fd003_rul_cv_per_engine_errors.csv").is_file()
    assert (reports / OFFICIAL_EVAL_NAME).is_file()

    with pytest.raises(RuntimeError, match="refusing a second run"):
        run_fd003_rul(raw_dir=raw, models_dir=models, reports_dir=reports)
