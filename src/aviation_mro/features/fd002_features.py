"""FD002 sensor feature engineering (leakage-free)."""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSORS = [f"sensor_{i:02d}" for i in range(1, 22)]


def _rolling_slope(x: pd.Series) -> pd.Series:
    """Least-squares slope over trailing 5 values per engine (closed form).

    Mathematically identical to applying ``np.polyfit`` to every rolling
    window (x = 0..w-1 within the window) but computed from rolling sums,
    avoiding ~1.8M per-window SVD fits per FD002 build. Windows containing
    NaN yield NaN and windows shorter than 2 yield NaN, matching the
    previous per-window polyfit behaviour.
    """
    t = pd.Series(np.arange(len(x), dtype=float), index=x.index)
    w = x.rolling(5, min_periods=1).count()
    sy = x.rolling(5, min_periods=1).sum()
    sty = (t * x).rolling(5, min_periods=1).sum()
    st = t.rolling(5, min_periods=1).sum()
    stt = (t * t).rolling(5, min_periods=1).sum()
    nan_count = x.isna().rolling(5, min_periods=1).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (w * sty - st * sy) / (w * stt - st * st)
    return slope.where((w >= 2) & (nan_count == 0))


def add_sensor_features(df: pd.DataFrame, sensors: list[str] | None = None) -> pd.DataFrame:
    sensors = (
        sensors
        or [c for c in SENSORS if c in df.columns]
        or [c for c in df.columns if c.startswith("sensor_") and "_" in c[7:]]
    )
    out = df.sort_values(["unit_id", "cycle"]).copy()

    new_columns: dict[str, pd.Series] = {}
    for s in sensors:
        g = out.groupby("unit_id")[s]
        lag = g.shift(1)
        new_columns[f"{s}_lag1"] = lag
        new_columns[f"{s}_diff1"] = out[s] - lag
        new_columns[f"{s}_rollmean5"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
        new_columns[f"{s}_rollstd5"] = g.transform(lambda x: x.rolling(5, min_periods=1).std())
        new_columns[f"{s}_slope5"] = g.transform(_rolling_slope)
    if not new_columns:
        return out
    return pd.concat([out, pd.DataFrame(new_columns, index=out.index)], axis=1)
