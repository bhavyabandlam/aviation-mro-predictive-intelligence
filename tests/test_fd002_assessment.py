"""Tests for FD002 assessment helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.preprocessing.fd002_assessment import (  # noqa: E402
    constant_columns,
    duplicate_records,
    invalid_numeric,
    missing_values,
    near_constant_columns,
)


def test_missing_values_none():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert missing_values(df) == {}


def test_missing_values_detected():
    df = pd.DataFrame({"a": [1, None], "b": [3, 4]})
    assert missing_values(df) == {"a": 1}


def test_duplicate_records():
    df = pd.DataFrame({"a": [1, 1], "b": [2, 2]})
    assert duplicate_records(df) == 1


def test_invalid_numeric():
    df = pd.DataFrame({"a": [1.0, np.inf]})
    assert invalid_numeric(df) == {"a": 1}


def test_constant_columns():
    df = pd.DataFrame({"a": [5, 5], "b": [1, 2]})
    assert constant_columns(df) == ["a"]


def test_near_constant():
    df = pd.DataFrame({"a": [100.0, 100.0001], "b": [1.0, 100.0]})
    assert "a" in near_constant_columns(df, threshold=0.01)
