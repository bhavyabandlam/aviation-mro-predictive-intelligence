"""Tests for FD002 feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.features.fd002_features import add_sensor_features  # noqa: E402


def _df():
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
            "sensor_01": [10.0, 12.0, 15.0, 100.0, 102.0],
        }
    )


def test_lag_values():
    out = add_sensor_features(_df())
    # engine1 cycle2 lag = 10
    assert out.loc[(out.unit_id == 1) & (out.cycle == 2), "sensor_01_lag1"].iloc[0] == 10.0
    # engine2 cycle1 lag NaN
    assert pd.isna(out.loc[(out.unit_id == 2) & (out.cycle == 1), "sensor_01_lag1"].iloc[0])


def test_diff_values():
    out = add_sensor_features(_df())
    assert out.loc[(out.unit_id == 1) & (out.cycle == 2), "sensor_01_diff1"].iloc[0] == 2.0


def test_no_mixing_between_engines():
    out = add_sensor_features(_df())
    # engine2 cycle2 lag should be 100, not 15 from engine1
    assert out.loc[(out.unit_id == 2) & (out.cycle == 2), "sensor_01_lag1"].iloc[0] == 100.0


def test_original_columns_preserved():
    df = _df()
    out = add_sensor_features(df)
    for c in df.columns:
        assert c in out.columns


def test_no_future_leakage():
    # rolling mean at cycle1 should only use cycle1
    out = add_sensor_features(_df())
    v = out.loc[(out.unit_id == 1) & (out.cycle == 1), "sensor_01_rollmean5"].iloc[0]
    assert v == 10.0


def test_slope_values():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 1, 1],
            "cycle": [1, 2, 3, 4, 5],
            "sensor_01": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    out = add_sensor_features(df)
    # perfect linear slope 1
    assert abs(out.loc[out.cycle == 5, "sensor_01_slope5"].iloc[0] - 1.0) < 1e-9


def test_slope_short_history_nan():
    df = pd.DataFrame(
        {
            "unit_id": [1],
            "cycle": [1],
            "sensor_01": [5.0],
        }
    )
    out = add_sensor_features(df)
    assert pd.isna(out["sensor_01_slope5"].iloc[0])


def test_slope_no_mixing():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 2],
            "cycle": [1, 2, 1, 2],
            "sensor_01": [1.0, 2.0, 100.0, 101.0],
        }
    )
    out = add_sensor_features(df)
    # engine2 slope should be ~1, not influenced by engine1
    val = out.loc[(out.unit_id == 2) & (out.cycle == 2), "sensor_01_slope5"].iloc[0]
    assert abs(val - 1.0) < 1e-9
