"""Train-only sensor filtering and safe FD003 scaling tests."""

from __future__ import annotations

import numpy as np

from aviation_mro.ingestion.fd003 import load_fd003_table
from aviation_mro.preprocessing.fd003_preprocessing import fit_fd003_preprocessor
from tests.fd003_test_utils import write_fd003_dataset


def test_constant_sensor_filter_and_zero_iqr_scaling_are_train_fitted(tmp_path) -> None:
    raw = tmp_path / "raw"
    write_fd003_dataset(raw, n_train=10, train_cycles=5, include_test=False)
    train = load_fd003_table(raw, "train_FD003.txt")
    preprocessor = fit_fd003_preprocessor(
        train,
        include_sensor_10=True,
        scaling="robust",
    )
    assert preprocessor.dropped_constant_sensors == [
        "sensor_01",
        "sensor_05",
        "sensor_16",
        "sensor_18",
        "sensor_19",
    ]
    assert "sensor_10" in preprocessor.selected_sensors
    sensor_10_rollmean = preprocessor.feature_names.index("sensor_10_rollmean5")
    assert preprocessor.scaler is not None
    assert preprocessor.scaler.scale_[sensor_10_rollmean] == 1.0

    validation = train.copy()
    validation["sensor_01"] = np.arange(len(validation), dtype=float)
    transformed = preprocessor.transform(validation)
    assert transformed.shape == (len(validation), len(preprocessor.feature_names))
    assert np.isfinite(transformed).all()
    assert "sensor_01" not in preprocessor.selected_sensors


def test_scaling_modes_and_sensor_ten_ablation(tmp_path) -> None:
    raw = tmp_path / "raw"
    write_fd003_dataset(raw, n_train=8, train_cycles=5, include_test=False)
    train = load_fd003_table(raw, "train_FD003.txt")
    robust_without_sensor_10 = fit_fd003_preprocessor(
        train,
        include_sensor_10=False,
        scaling="robust",
    )
    unscaled_with_sensor_10 = fit_fd003_preprocessor(
        train,
        include_sensor_10=True,
        scaling="none",
    )
    assert "sensor_10" not in robust_without_sensor_10.selected_sensors
    assert "sensor_10" in unscaled_with_sensor_10.selected_sensors
    assert robust_without_sensor_10.scaling == "robust"
    assert unscaled_with_sensor_10.scaler is None
