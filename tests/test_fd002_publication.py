"""FD002 publication safety tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow
import pytest

from aviation_mro.persistence.fd002_parquet import build_and_save, current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SRC_DIR = PROJECT_ROOT / "data" / "raw" / "fd002"


def test_interrupted_publication(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    # initial version
    build_and_save(SRC_DIR, base)
    current_before = (base / "CURRENT").read_text().strip()

    import aviation_mro.persistence.fd002_parquet as pub

    orig = pub._atomic_write_text

    def boom(path, text):
        raise RuntimeError("interrupted")

    pub._atomic_write_text = boom
    try:
        with pytest.raises(RuntimeError):
            build_and_save(SRC_DIR, base)
    finally:
        pub._atomic_write_text = orig

    assert (base / "CURRENT").read_text().strip() == current_before


def test_corrupted_staging_rejected(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    current_before = (base / "CURRENT").read_text().strip()

    import aviation_mro.persistence.fd002_parquet as pub

    orig = pub._atomic_write_parquet

    def corrupt(df, path):
        # write invalid bytes for train file only
        if path.name == "train_processed.parquet":
            path.write_bytes(b"not a parquet")
        else:
            orig(df, path)

    pub._atomic_write_parquet = corrupt
    try:
        with pytest.raises(pyarrow.lib.ArrowInvalid):
            build_and_save(SRC_DIR, base)
    finally:
        pub._atomic_write_parquet = orig

    assert (base / "CURRENT").read_text().strip() == current_before


def test_recovery_after_failure(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    # simulate failure
    import aviation_mro.persistence.fd002_parquet as pub

    orig = pub._atomic_write_text

    def boom(path, text):
        raise RuntimeError("fail")

    pub._atomic_write_text = boom
    try:
        with pytest.raises(RuntimeError):
            build_and_save(SRC_DIR, base)
    finally:
        pub._atomic_write_text = orig
    # recovery
    build_and_save(SRC_DIR, base)
    assert (base / "CURRENT").exists()


def test_successful_rerun_creates_new_version(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    v1 = (base / "CURRENT").read_text().strip()
    build_and_save(SRC_DIR, base)
    v2 = (base / "CURRENT").read_text().strip()
    assert v1 != v2
    assert (base / "versions" / v1).exists()
    assert (base / "versions" / v2).exists()


def test_checksum_consistency(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    vdir = current_version_dir(base)

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = json.loads((vdir / "metadata.json").read_text())
    for _key, info in meta["files"].items():
        p = vdir / info["path"]
        assert p.exists()
        assert sha(p) == info["sha256"]
    art = vdir / meta["normalization_artifact"]
    assert sha(art) == meta["normalization_artifact_sha256"]


def test_reader_consistency(tmp_path):
    base = tmp_path / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    vdir = current_version_dir(base)
    tr = pd.read_parquet(vdir / "train_processed.parquet")
    te = pd.read_parquet(vdir / "test_processed.parquet")
    tg = pd.read_parquet(vdir / "test_rul_targets.parquet")
    assert tr.shape == (53759, 133)
    assert te.shape == (33991, 132)
    assert tg.shape == (259, 3)
