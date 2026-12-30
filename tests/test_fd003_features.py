"""Causality and engine isolation tests for FD003 features."""

from __future__ import annotations

import pandas as pd

from aviation_mro.features.fd003_features import add_fd003_features


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
            "sensor_02": [10.0, 12.0, 15.0, 100.0, 103.0],
        }
    )


def test_features_are_engine_scoped_and_past_only() -> None:
    source = _frame()
    baseline = add_fd003_features(source, ["sensor_02"])
    changed = source.copy()
    changed.loc[(changed["unit_id"] == 1) & (changed["cycle"] == 3), "sensor_02"] = 999.0
    after_future_change = add_fd003_features(changed, ["sensor_02"])

    prior_columns = [
        "sensor_02_lag1",
        "sensor_02_diff1",
        "sensor_02_rollmean5",
        "sensor_02_rollstd5",
        "sensor_02_slope5",
    ]
    first_engine_prior = baseline.loc[(baseline["unit_id"] == 1) & (baseline["cycle"] <= 2)]
    changed_prior = after_future_change.loc[
        (after_future_change["unit_id"] == 1) & (after_future_change["cycle"] <= 2)
    ]
    pd.testing.assert_frame_equal(
        first_engine_prior[prior_columns].reset_index(drop=True),
        changed_prior[prior_columns].reset_index(drop=True),
    )
    engine_two_cycle_two = baseline.loc[
        (baseline["unit_id"] == 2) & (baseline["cycle"] == 2), "sensor_02_lag1"
    ].iloc[0]
    assert engine_two_cycle_two == 100.0


def test_initial_history_is_missing_not_looked_ahead() -> None:
    output = add_fd003_features(_frame(), ["sensor_02"])
    first = output.loc[(output["unit_id"] == 1) & (output["cycle"] == 1)].iloc[0]
    assert pd.isna(first["sensor_02_lag1"])
    assert first["sensor_02_rollmean5"] == 10.0
    assert first["engine_age"] == 1.0
