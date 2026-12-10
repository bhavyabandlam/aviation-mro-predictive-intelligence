"""Focused ingestion tests for FD002 (read-only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd002 import (  # noqa: E402
    FD002_COLUMNS,
    load_fd002,
)

ZIP = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "extracted"
    / "6. Turbofan Engine Degradation Simulation Data Set"
    / "CMAPSSData.zip"
)


@pytest.fixture(scope="module")
def tables():
    return load_fd002(ZIP)


def test_files_present():
    assert ZIP.exists()


def test_columns(tables):
    assert list(tables["train"].columns) == FD002_COLUMNS
    assert list(tables["test"].columns) == FD002_COLUMNS
    assert tables["train"].shape[1] == 26
    assert tables["test"].shape[1] == 26


def test_row_counts(tables):
    assert len(tables["train"]) == 53759
    assert len(tables["test"]) == 33991


def test_engines(tables):
    assert tables["train"]["unit_id"].nunique() == 260
    assert tables["test"]["unit_id"].nunique() == 259


def test_rul_match(tables):
    assert len(tables["rul"]) == 259
    assert len(tables["rul"]) == tables["test"]["unit_id"].nunique()


def test_no_missing(tables):
    assert int(tables["train"].isna().sum().sum()) == 0
    assert int(tables["test"].isna().sum().sum()) == 0


def test_no_dup_engine_cycle(tables):
    assert int(tables["train"].duplicated(subset=["unit_id", "cycle"]).sum()) == 0
    assert int(tables["test"].duplicated(subset=["unit_id", "cycle"]).sum()) == 0
