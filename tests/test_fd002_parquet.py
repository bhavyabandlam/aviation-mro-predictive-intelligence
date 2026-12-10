"""Tests for FD002 processed Parquet persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from aviation_mro.persistence.fd002_parquet import current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    OUT = current_version_dir(PROJECT_ROOT / "data" / "processed" / "fd002")
except FileNotFoundError:
    OUT = None

pytestmark = pytest.mark.skipif(
    OUT is None,
    reason="requires published FD002 processed data (gitignored); build locally",
)


def test_train_shape():
    df = pd.read_parquet(OUT / "train_processed.parquet")
    assert df.shape == (53759, 133)


def test_test_shape():
    df = pd.read_parquet(OUT / "test_processed.parquet")
    assert df.shape == (33991, 132)


def test_targets_shape():
    df = pd.read_parquet(OUT / "test_rul_targets.parquet")
    assert df.shape == (259, 3)


def test_engine_counts():
    tr = pd.read_parquet(OUT / "train_processed.parquet")
    te = pd.read_parquet(OUT / "test_processed.parquet")
    assert tr["unit_id"].nunique() == 260
    assert te["unit_id"].nunique() == 259


def test_early_nan():
    tr = pd.read_parquet(OUT / "train_processed.parquet")
    assert tr["sensor_01_lag1"].isna().sum() > 0


def test_roundtrip():
    tr = pd.read_parquet(OUT / "train_processed.parquet")
    assert len(tr) == 53759


def test_targets_align():
    tg = pd.read_parquet(OUT / "test_rul_targets.parquet")
    assert (tg["rul"] >= 0).all()
    assert tg["unit_id"].nunique() == 259


def test_metadata_exists():
    import json

    meta = json.loads((OUT / "metadata.json").read_text())
    assert meta["train_columns"] == 133
    assert meta["test_columns"] == 132
