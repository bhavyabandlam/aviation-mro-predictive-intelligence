"""Isolated versioned FD003 Parquet export tests."""

from __future__ import annotations

import json

import pandas as pd

from aviation_mro.persistence.fd003_parquet import build_and_save, current_version_dir
from tests.fd003_test_utils import fixture_checksums, write_fd003_dataset


def test_export_is_versioned_fingerprinted_and_test_labels_are_final_only(tmp_path) -> None:
    raw = tmp_path / "raw"
    output = tmp_path / "processed" / "fd003"
    write_fd003_dataset(raw, n_train=8, train_cycles=6, n_test=3, test_cycles=4)
    metadata = build_and_save(raw, output, expected_checksums=fixture_checksums(raw))
    version = current_version_dir(output)

    train = pd.read_parquet(version / "train_processed.parquet")
    test = pd.read_parquet(version / "test_processed.parquet")
    targets = pd.read_parquet(version / "test_rul_targets.parquet")
    manifest = json.loads((version / "feature_manifest.json").read_text(encoding="utf-8"))
    assert metadata["train_engines"] == 8
    assert metadata["test_engines"] == 3
    assert len(targets) == 3
    assert "rul" in train.columns and "rul" not in test.columns
    assert "sensor_16" not in manifest["selected_sensors"]
    assert targets["unit_id"].is_unique
    assert (targets["cycle"].to_numpy() == test.groupby("unit_id")["cycle"].max().to_numpy()).all()
    assert (version / "preprocessor.joblib").is_file()
