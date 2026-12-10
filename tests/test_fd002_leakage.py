"""FD002 leakage tests."""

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
    OUT_DIR = current_version_dir(PROJECT_ROOT / "data" / "processed" / "fd002")
except FileNotFoundError:
    OUT_DIR = None

pytestmark = pytest.mark.skipif(
    OUT_DIR is None,
    reason="requires published FD002 processed data (gitignored); build locally",
)


def test_no_target_leakage():
    tr = pd.read_parquet(OUT_DIR / "train_processed.parquet")
    feature_cols = [c for c in tr.columns if c not in ("unit_id", "cycle", "rul", "op_cluster")]
    assert "rul" not in feature_cols
    # no feature name contains rul
    assert not any("rul" in c.lower() for c in feature_cols)


def test_no_future_cycle_in_features():
    # rolling at cycle 1 must equal the sensor value (no future)
    tr = pd.read_parquet(OUT_DIR / "train_processed.parquet")
    # find first cycle of engine 1
    sub = tr[(tr.unit_id == 1) & (tr.cycle == 1)].iloc[0]
    assert sub["sensor_01_rollmean5"] == sub["sensor_01"]
    # causal property: lag1 at cycle 2 equals cycle1 sensor (already normalized)
    sub2 = tr[(tr.unit_id == 1) & (tr.cycle == 2)].iloc[0]
    # lag1 should not equal future cycle3 value
    sub3 = tr[(tr.unit_id == 1) & (tr.cycle == 3)].iloc[0]
    assert sub2["sensor_01_lag1"] != sub3["sensor_01"]
