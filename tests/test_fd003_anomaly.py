"""Train-only early-life FD003 IsolationForest tests."""

from __future__ import annotations

import json

from aviation_mro.models.fd003_anomaly import (
    ARTIFACT_NAME,
    run_fd003_anomaly,
)
from tests.fd003_test_utils import write_fd003_dataset


def test_anomaly_uses_early_train_cycles_and_never_needs_test_or_rul(tmp_path) -> None:
    raw = tmp_path / "raw"
    write_fd003_dataset(raw, n_train=15, train_cycles=10, include_test=False)
    artifact = run_fd003_anomaly(
        raw_dir=raw,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    assert artifact.n_early_training_rows == 12 * 2
    assert set(artifact.train_engine_ids).isdisjoint(artifact.validation_engine_ids)
    assert artifact.n_validation_rows > artifact.n_early_training_rows // 10
    assert (tmp_path / "models" / ARTIFACT_NAME).is_file()

    card = json.loads(
        (tmp_path / "reports" / "model_card_fd003_anomaly.json").read_text(encoding="utf-8")
    )
    assert card["official_test_or_rul_loaded"] is False
    assert card["early_life_window"]["fraction"] == 0.2
    assert "sensor_16" in card["dropped_constant_sensors"]
    assert "precision, recall, or F1 is claimed" in " ".join(card["limitations"])
