"""Causal FD003 engine-age and sensor-history features."""

from __future__ import annotations

import numpy as np
import pandas as pd

FD003_SENSORS = [f"sensor_{index:02d}" for index in range(1, 22)]
WINDOW_SIZE = 5
FEATURE_SUFFIXES = ("_lag1", "_diff1", "_rollmean5", "_rollstd5", "_slope5")


def _rolling_slope(values: pd.Series) -> pd.Series:
    positions = pd.Series(np.arange(len(values), dtype=float), index=values.index)
    count = values.rolling(WINDOW_SIZE, min_periods=1).count()
    sum_y = values.rolling(WINDOW_SIZE, min_periods=1).sum()
    sum_xy = (positions * values).rolling(WINDOW_SIZE, min_periods=1).sum()
    sum_x = positions.rolling(WINDOW_SIZE, min_periods=1).sum()
    sum_x2 = (positions * positions).rolling(WINDOW_SIZE, min_periods=1).sum()
    missing = values.isna().rolling(WINDOW_SIZE, min_periods=1).sum()
    denominator = count * sum_x2 - sum_x**2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (count * sum_xy - sum_x * sum_y) / denominator
    return slope.where((count >= 2) & (missing == 0))


def fd003_feature_columns(sensors: list[str]) -> list[str]:
    """Return feature names in stable input order."""
    return ["engine_age"] + [
        f"{sensor}{suffix}" for sensor in sensors for suffix in FEATURE_SUFFIXES
    ]


def add_fd003_features(
    frame: pd.DataFrame,
    sensors: list[str] | None = None,
) -> pd.DataFrame:
    """Add engine-age plus lag, delta, trailing-window and slope features."""
    selected = sensors or [sensor for sensor in FD003_SENSORS if sensor in frame.columns]
    missing = [sensor for sensor in selected if sensor not in frame.columns]
    if missing:
        raise ValueError(f"FD003 feature sensors are missing: {missing}")
    if not {"unit_id", "cycle"}.issubset(frame.columns):
        raise ValueError("FD003 features require unit_id and cycle columns")

    output = frame.sort_values(["unit_id", "cycle"]).copy()
    output["engine_age"] = output["cycle"].astype(float)
    additions: dict[str, pd.Series] = {}
    for sensor in selected:
        grouped = output.groupby("unit_id", sort=False)[sensor]
        previous = grouped.shift(1)
        additions[f"{sensor}_lag1"] = previous
        additions[f"{sensor}_diff1"] = output[sensor] - previous
        additions[f"{sensor}_rollmean5"] = grouped.transform(
            lambda values: values.rolling(WINDOW_SIZE, min_periods=1).mean()
        )
        additions[f"{sensor}_rollstd5"] = grouped.transform(
            lambda values: values.rolling(WINDOW_SIZE, min_periods=1).std()
        )
        additions[f"{sensor}_slope5"] = grouped.transform(_rolling_slope)
    return pd.concat([output, pd.DataFrame(additions, index=output.index)], axis=1)
