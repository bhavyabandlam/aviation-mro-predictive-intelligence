"""Tests for FD002 Pandera validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd002 import FD002_COLUMNS  # noqa: E402
from aviation_mro.validation.fd002 import (  # noqa: E402
    check_continuous_cycles,
    validate_fd002,
    validate_rul,
)


def _valid_row():
    row = dict.fromkeys(FD002_COLUMNS, 1.0)
    row["unit_id"] = 1
    row["cycle"] = 1
    return row


def test_valid_sample_passes():
    df = pd.DataFrame([_valid_row()])
    validate_fd002(df)


def test_missing_value_fails():
    row = _valid_row()
    row["sensor_01"] = None
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_negative_engine_fails():
    row = _valid_row()
    row["unit_id"] = -1
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_zero_cycle_fails():
    row = _valid_row()
    row["cycle"] = 0
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_duplicate_engine_cycle_fails():
    row = _valid_row()
    df = pd.DataFrame([row, row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_nan_fails():
    row = _valid_row()
    row["sensor_01"] = float("nan")
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_posinf_fails():
    row = _valid_row()
    row["sensor_02"] = float("inf")
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_neginf_fails():
    row = _valid_row()
    row["sensor_03"] = float("-inf")
    df = pd.DataFrame([row])
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd002(df)


def test_continuous_cycles_ok():
    df = pd.DataFrame({"unit_id": [1, 1, 1], "cycle": [1, 2, 3]})
    assert check_continuous_cycles(df) == []


def test_continuous_cycles_gap():
    df = pd.DataFrame({"unit_id": [1, 1, 1], "cycle": [1, 3, 4]})
    issues = check_continuous_cycles(df)
    assert len(issues) == 1


def test_rul_match():
    rul = pd.DataFrame({"rul": [10, 20]})
    assert validate_rul(rul, 2) == []


def test_rul_mismatch():
    rul = pd.DataFrame({"rul": [10]})
    assert validate_rul(rul, 2)
