"""Versioned Parquet export for FD003 causal features and RUL targets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aviation_mro.features.fd003_features import add_fd003_features
from aviation_mro.ingestion.fd003 import load_fd003
from aviation_mro.preprocessing.fd003_preprocessing import fit_fd003_preprocessor
from aviation_mro.targets.fd003_rul import add_fd003_train_rul, build_fd003_test_targets
from aviation_mro.validation.fd003 import validate_fd003_dataset


def current_version_dir(base: Path) -> Path:
    base = Path(base)
    current = base / "CURRENT"
    if current.is_file():
        version = base / "versions" / current.read_text(encoding="utf-8").strip()
        if version.is_dir():
            return version
    raise FileNotFoundError(f"No published FD003 version found under {base}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(suffix=".parquet", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _feature_table(
    frame: pd.DataFrame,
    preprocessor: Any,
    *,
    targets: pd.DataFrame | None = None,
) -> pd.DataFrame:
    featured = add_fd003_features(frame, preprocessor.selected_sensors)
    values = preprocessor.transform(featured)
    result = pd.DataFrame(values, columns=preprocessor.feature_names, index=featured.index)
    result.insert(0, "cycle", featured["cycle"].astype(int))
    result.insert(0, "unit_id", featured["unit_id"].astype(int))
    if targets is not None:
        keyed_targets = targets.set_index(["unit_id", "cycle"])
        keys = pd.MultiIndex.from_frame(featured[["unit_id", "cycle"]])
        aligned = keyed_targets.reindex(keys)
        result["rul"] = aligned["rul"].to_numpy(dtype=int)
        result["rul_capped"] = aligned["rul_capped"].to_numpy(dtype=int)
    return result.reset_index(drop=True)


def build_and_save(
    source_dir: Path,
    base_dir: Path,
    *,
    expected_checksums: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a training-fitted, robustly unscaled feature export atomically."""
    tables = load_fd003(source_dir)
    validation = validate_fd003_dataset(
        tables,
        input_dir=source_dir,
        expected_checksums=expected_checksums,
    )
    if not validation["valid"]:
        raise ValueError(f"FD003 source validation failed: {validation['issues']}")

    train_targets = add_fd003_train_rul(tables["train"])
    test_targets = build_fd003_test_targets(tables["test"], tables["rul"])
    preprocessor = fit_fd003_preprocessor(
        train_targets,
        include_sensor_10=True,
        scaling="none",
    )
    train_export = _feature_table(train_targets, preprocessor, targets=train_targets)
    test_export = _feature_table(tables["test"], preprocessor)

    base = Path(base_dir)
    versions = base / "versions"
    staging = base / ".staging"
    versions.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    stage = staging / run_id
    stage.mkdir()
    try:
        train_path = stage / "train_processed.parquet"
        test_path = stage / "test_processed.parquet"
        targets_path = stage / "test_rul_targets.parquet"
        preprocessor_path = stage / "preprocessor.joblib"
        _atomic_write_parquet(train_export, train_path)
        _atomic_write_parquet(test_export, test_path)
        _atomic_write_parquet(test_targets, targets_path)
        joblib.dump(preprocessor, preprocessor_path)

        metadata: dict[str, Any] = {
            "version": "fd003-processed-v1",
            "run_id": run_id,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "source_validation": validation,
            "rul_cap": 125,
            "normalization": "none; sensor filter and imputer fitted on all training engines",
            "selected_sensors": preprocessor.selected_sensors,
            "dropped_constant_sensors": preprocessor.dropped_constant_sensors,
            "train_rows": int(len(train_export)),
            "train_engines": int(train_export["unit_id"].nunique()),
            "test_rows": int(len(test_export)),
            "test_engines": int(test_export["unit_id"].nunique()),
            "test_targets": int(len(test_targets)),
            "train_columns": int(len(train_export.columns)),
            "test_columns": int(len(test_export.columns)),
            "feature_names": preprocessor.feature_names,
            "files": {
                "train": {
                    "path": train_path.name,
                    "sha256": _sha256(train_path),
                },
                "test": {
                    "path": test_path.name,
                    "sha256": _sha256(test_path),
                },
                "targets": {
                    "path": targets_path.name,
                    "sha256": _sha256(targets_path),
                },
                "preprocessor": {
                    "path": preprocessor_path.name,
                    "sha256": _sha256(preprocessor_path),
                },
            },
        }
        (stage / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        feature_manifest = {
            "feature_names": preprocessor.feature_names,
            "selected_sensors": preprocessor.selected_sensors,
            "dropped_constant_sensors": preprocessor.dropped_constant_sensors,
            "fitting_scope": "all FD003 training engines only; not used for CV selection",
            "temporal_features": "lag1, diff1, rolling mean/std and slope over trailing 5 cycles",
        }
        (stage / "feature_manifest.json").write_text(
            json.dumps(feature_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        for entry in metadata["files"].values():
            path = stage / entry["path"]
            if _sha256(path) != entry["sha256"]:
                raise RuntimeError(f"FD003 staged checksum mismatch: {path.name}")

        published = versions / run_id
        os.replace(stage, published)
        pointer = base / "CURRENT"
        descriptor, name = tempfile.mkstemp(dir=base)
        os.close(descriptor)
        temporary_pointer = Path(name)
        try:
            temporary_pointer.write_text(run_id, encoding="utf-8")
            os.replace(temporary_pointer, pointer)
        finally:
            if temporary_pointer.exists():
                temporary_pointer.unlink()
        return metadata
    finally:
        if stage.exists():
            shutil.rmtree(stage)
