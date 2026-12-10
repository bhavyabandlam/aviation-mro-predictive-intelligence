"""FD002 processed Parquet persistence (versioned, atomic publication)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aviation_mro.features.fd002_features import add_sensor_features
from aviation_mro.ingestion.fd002 import load_fd002
from aviation_mro.preprocessing.fd002_normalization import (
    apply_condition_normalization,
    fit_condition_normalizer,
    save_bundle,
)
from aviation_mro.targets.fd002_rul import add_train_rul, build_test_rul_targets


def current_version_dir(base: Path) -> Path:
    base = Path(base)
    current_file = base / "CURRENT"
    if current_file.exists():
        run_id = current_file.read_text(encoding="utf-8").strip()
        vdir = base / "versions" / run_id
        if vdir.exists():
            return vdir
    # legacy fallback: flat files in base
    if (base / "train_processed.parquet").exists():
        return base
    raise FileNotFoundError("No published FD002 version found")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _validate_stage(stage: Path) -> None:
    required = [
        "train_processed.parquet",
        "test_processed.parquet",
        "test_rul_targets.parquet",
        "metadata.json",
        "normalization.pkl",
    ]
    for name in required:
        if not (stage / name).exists():
            raise RuntimeError(f"missing staged file: {name}")
    tr = pd.read_parquet(stage / "train_processed.parquet")
    te = pd.read_parquet(stage / "test_processed.parquet")
    tg = pd.read_parquet(stage / "test_rul_targets.parquet")
    if tr.shape != (53759, 133):
        raise RuntimeError(f"bad train shape {tr.shape}")
    if te.shape != (33991, 132):
        raise RuntimeError(f"bad test shape {te.shape}")
    if tg.shape != (259, 3):
        raise RuntimeError(f"bad targets shape {tg.shape}")
    meta = json.loads((stage / "metadata.json").read_text())
    # checksum check
    for _key, info in meta["files"].items():
        p = stage / Path(info["path"]).name
        if not p.exists():
            raise RuntimeError(f"missing {p}")
        if _sha256(p) != info["sha256"]:
            raise RuntimeError(f"checksum mismatch {p}")


def build_and_save(source_dir: Path, base_dir: Path) -> dict:
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = base_dir / "versions"
    staging_root = base_dir / ".staging"
    versions_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    stage = staging_root / run_id
    stage.mkdir(parents=True, exist_ok=True)

    try:
        tables = load_fd002(source_dir)
        train_raw, test_raw, rul_raw = tables["train"], tables["test"], tables["rul"]

        bundle = fit_condition_normalizer(train_raw)
        artifact_path = stage / "normalization.pkl"
        save_bundle(bundle, artifact_path)

        train_norm = apply_condition_normalization(train_raw, bundle)
        test_norm = apply_condition_normalization(test_raw, bundle)

        train_rul = add_train_rul(train_norm)
        test_targets = build_test_rul_targets(test_raw, rul_raw)

        train_feat = add_sensor_features(train_rul)
        test_feat = add_sensor_features(test_norm)

        train_path = stage / "train_processed.parquet"
        test_path = stage / "test_processed.parquet"
        targets_path = stage / "test_rul_targets.parquet"

        _atomic_write_parquet(train_feat, train_path)
        _atomic_write_parquet(test_feat, test_path)
        _atomic_write_parquet(test_targets, targets_path)

        metadata = {
            "version": "fd002-processed-v1",
            "run_id": run_id,
            "normalization_artifact": "normalization.pkl",
            "normalization_artifact_sha256": _sha256(artifact_path),
            "random_state": 42,
            "n_clusters": 6,
            "train_rows": len(train_feat),
            "train_engines": int(train_feat["unit_id"].nunique()),
            "test_rows": len(test_feat),
            "test_engines": int(test_feat["unit_id"].nunique()),
            "test_targets": len(test_targets),
            "train_columns": len(train_feat.columns),
            "test_columns": len(test_feat.columns),
            "engineered_features": 105,
            "files": {
                "train": {"path": "train_processed.parquet", "sha256": _sha256(train_path)},
                "test": {"path": "test_processed.parquet", "sha256": _sha256(test_path)},
                "targets": {"path": "test_rul_targets.parquet", "sha256": _sha256(targets_path)},
            },
        }
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        _validate_stage(stage)

        # publish: move stage to versions/<run_id>
        version_dir = versions_dir / run_id
        if version_dir.exists():
            raise RuntimeError("version dir already exists")
        os.replace(stage, version_dir)

        # atomic pointer update LAST
        _atomic_write_text(base_dir / "CURRENT", run_id)

        return metadata
    except Exception:
        # cleanup staging on failure
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
