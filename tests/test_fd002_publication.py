"""FD002 publication safety tests."""

from __future__ import annotations

import hashlib
import json
import shutil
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


@pytest.fixture(scope="module")
def published_base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One real published build shared by the publication tests.

    Each test copies this tree (cheap file copy) instead of rebuilding the
    full FD002 pipeline for its initial version. The behaviour under test
    (interrupted/corrupted/severe-rerun builds) still calls
    ``build_and_save`` for real in every test that needs a second build.
    """
    base = tmp_path_factory.mktemp("published") / "proc"
    base.mkdir()
    build_and_save(SRC_DIR, base)
    return base


def _copy_published(published_base: Path, tmp_path: Path) -> Path:
    base = tmp_path / "proc"
    shutil.copytree(published_base, base)
    return base


def test_interrupted_publication(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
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


def test_corrupted_staging_rejected(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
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


def test_recovery_after_failure(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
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


def test_successful_rerun_creates_new_version(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
    v1 = (base / "CURRENT").read_text().strip()
    build_and_save(SRC_DIR, base)
    v2 = (base / "CURRENT").read_text().strip()
    assert v1 != v2
    assert (base / "versions" / v1).exists()
    assert (base / "versions" / v2).exists()


def test_checksum_consistency(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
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


def test_reader_consistency(published_base, tmp_path):
    base = _copy_published(published_base, tmp_path)
    vdir = current_version_dir(base)
    tr = pd.read_parquet(vdir / "train_processed.parquet")
    te = pd.read_parquet(vdir / "test_processed.parquet")
    tg = pd.read_parquet(vdir / "test_rul_targets.parquet")
    assert tr.shape == (53759, 133)
    assert te.shape == (33991, 132)
    assert tg.shape == (259, 3)
