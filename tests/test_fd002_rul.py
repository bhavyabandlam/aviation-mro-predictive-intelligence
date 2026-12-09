"""Tests for FD002 RUL target generation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.targets.fd002_rul import (  # noqa: E402
    add_train_rul,
    build_test_rul_targets,
    verify_train_rul,
)


def test_train_rul_simple():
    df = pd.DataFrame({"unit_id": [1, 1, 1], "cycle": [1, 2, 3]})
    out = add_train_rul(df)
    assert out["rul"].tolist() == [2, 1, 0]


def test_train_rul_zero_at_final():
    df = pd.DataFrame({"unit_id": [1, 1], "cycle": [1, 2]})
    out = add_train_rul(df)
    assert out.loc[out["cycle"] == 2, "rul"].iloc[0] == 0


def test_final_cycle_targets_count():
    test = pd.DataFrame({"unit_id": [1, 1, 2], "cycle": [1, 2, 1]})
    rul = pd.DataFrame({"rul": [5, 7]})
    out = build_test_rul_targets(test, rul)
    assert len(out) == 2


def test_final_cycle_targets_match_labels():
    test = pd.DataFrame({"unit_id": [1, 1, 2], "cycle": [1, 2, 1]})
    rul = pd.DataFrame({"rul": [5, 7]})
    out = build_test_rul_targets(test, rul)
    assert out["rul"].tolist() == [5, 7]


def test_final_cycle_is_last_observed():
    test = pd.DataFrame({"unit_id": [1, 1], "cycle": [1, 5]})
    rul = pd.DataFrame({"rul": [3]})
    out = build_test_rul_targets(test, rul)
    assert out["cycle"].iloc[0] == 5


def test_verify_train_rul():
    df = pd.DataFrame({"unit_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 2]})
    out = add_train_rul(df)
    v = verify_train_rul(out)
    assert v["final_rul_zero"] and v["non_negative"] and v["monotonic_decrease"]
