"""Temporary frozen FD003 artifacts for isolated Phase 4 tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from aviation_mro.features.fd003_features import add_fd003_features
from aviation_mro.ingestion.fd003 import load_fd003_table
from aviation_mro.models.fd003_rul import FD003RULArtifacts
from aviation_mro.persistence.fd003_parquet import current_version_dir
from aviation_mro.preprocessing.fd003_preprocessing import fit_fd003_preprocessor
from aviation_mro.targets.fd003_rul import add_fd003_train_rul
from tests.fd003_test_utils import write_fd003_dataset


def create_fd003_explainer_fixture(root: Path) -> dict[str, Any]:
    raw_dir = root / "raw"
    models_dir = root / "models"
    reports_dir = root / "reports"
    processed_dir = root / "processed" / "fd003"
    for directory in (models_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_fd003_dataset(raw_dir, n_train=12, train_cycles=6, include_test=False)
    raw_train = load_fd003_table(raw_dir, "train_FD003.txt")
    train = add_fd003_features(add_fd003_train_rul(raw_train))
    preprocessor = fit_fd003_preprocessor(
        train,
        include_sensor_10=False,
        scaling="none",
    )
    x_train = preprocessor.transform(train)
    y_train = train["rul_capped"].to_numpy(dtype=float)
    model = RandomForestRegressor(
        n_estimators=5,
        max_depth=4,
        random_state=42,
        n_jobs=1,
    )
    model.fit(x_train, y_train)
    digest = hashlib.sha256((raw_dir / "train_FD003.txt").read_bytes()).hexdigest()
    artifact = FD003RULArtifacts(
        selected_model_name="RandomForest",
        selected_scaling="none",
        include_sensor_10=False,
        feature_names=list(preprocessor.feature_names),
        selected_sensors=list(preprocessor.selected_sensors),
        dropped_constant_sensors=list(preprocessor.dropped_constant_sensors),
        preprocessor=preprocessor,
        model=model,
        rul_cap=125,
        seed=42,
        cv_folds=5,
        train_engine_ids=sorted(int(value) for value in train["unit_id"].unique()),
        training_sha256=digest,
    )
    model_path = models_dir / "fd003_rul_selected_v1.joblib"
    joblib.dump(artifact, model_path)
    card = {
        "artifact": model_path.name,
        "selected_model": "RandomForest",
        "selected_scaling": "none",
        "sensor_10_included": False,
        "selected_features": artifact.feature_names,
        "training_sha256": digest,
    }
    (reports_dir / "model_card_fd003_rul.json").write_text(json.dumps(card), encoding="utf-8")

    version = processed_dir / "versions" / "fixture"
    version.mkdir(parents=True, exist_ok=True)
    exported = train.copy()
    for index, name in enumerate(preprocessor.feature_names):
        exported[name] = x_train[:, index]
    exported.to_parquet(version / "train_processed.parquet", index=False)
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "CURRENT").write_text("fixture", encoding="utf-8")
    assert current_version_dir(processed_dir) == version
    assert not (raw_dir / "test_FD003.txt").exists()
    assert not (raw_dir / "RUL_FD003.txt").exists()
    assert np.isfinite(x_train).all()
    return {
        "artifact": artifact,
        "models_dir": models_dir,
        "model_path": model_path,
        "reports_dir": reports_dir,
        "processed_dir": processed_dir,
        "raw_dir": raw_dir,
        "train": train,
    }
