"""FD002 sensor feature engineering (leakage-free)."""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSORS = [f"sensor_{i:02d}" for i in range(1, 22)]


def _slope(y: list[float] | np.ndarray) -> float:
    if len(y) < 2:
        return float("nan")
    x = np.arange(len(y), dtype=float)
    coef = np.polyfit(x, y, 1)
    return float(coef[0])


def add_sensor_features(df: pd.DataFrame, sensors: list[str] | None = None) -> pd.DataFrame:
    sensors = (
        sensors
        or [c for c in SENSORS if c in df.columns]
        or [c for c in df.columns if c.startswith("sensor_") and "_" in c[7:]]
    )
    out = df.sort_values(["unit_id", "cycle"]).copy()

    for s in sensors:
        g = out.groupby("unit_id")[s]
        out[f"{s}_lag1"] = g.shift(1)
        out[f"{s}_diff1"] = out[s] - out[f"{s}_lag1"]
        out[f"{s}_rollmean5"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
        out[f"{s}_rollstd5"] = g.transform(lambda x: x.rolling(5, min_periods=1).std())
        out[f"{s}_slope5"] = g.transform(
            lambda x: x.rolling(5, min_periods=2).apply(_slope, raw=True)
        )
    return out
