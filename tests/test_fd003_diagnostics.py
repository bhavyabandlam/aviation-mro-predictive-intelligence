"""Focused tests for FD003 post-hoc diagnostic slicing utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from aviation_mro.analytics.fd003_diagnostics import (
    cv_error_slices,
    lifecycle_flag_rates,
)


def test_lifecycle_rates_include_unflagged_rows_and_cycle_slices() -> None:
    rows = pd.DataFrame(
        {
            "unit_id": [1] * 10 + [2] * 5,
            "cycle": list(range(1, 11)) + list(range(1, 6)),
            "candidate": [False] * 4 + [True] * 6 + [False] * 4 + [True],
        }
    )

    result = lifecycle_flag_rates(rows, "candidate")
    lifecycle = result.loc[result["slice_type"] == "lifecycle"].set_index("slice")

    assert lifecycle.loc["early 0-20%", "cycles"] == 3
    assert lifecycle.loc["early 0-20%", "candidates"] == 0
    assert lifecycle.loc["late >60-100%", "cycles"] == 6
    assert lifecycle.loc["late >60-100%", "rate"] == pytest.approx(5 / 6)
    assert (result["cycles"] > 0).all()


def test_cv_error_slices_align_exploratory_group_and_lifetime_quartile() -> None:
    errors = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "rmse": [1.0, 2.0, 3.0, 4.0],
            "mae": [0.5, 1.0, 1.5, 2.0],
            "bias": [-1.0, 1.0, -2.0, 2.0],
            "n_cycles": [10, 20, 30, 40],
        }
    )
    lifetimes = pd.Series({1: 10, 2: 20, 3: 30, 4: 40})
    groups = pd.Series({1: 0, 2: 0, 3: 1, 4: 1})

    rows, summary = cv_error_slices(errors, lifetimes, groups)

    assert rows["lifetime_quartile"].astype(str).tolist() == [
        "Q1 shortest",
        "Q2",
        "Q3",
        "Q4 longest",
    ]
    grouped = summary.loc[summary["slice_type"] == "exploratory_group"].set_index("slice")
    assert grouped.loc[0, "engines"] == 2
    assert grouped.loc[0, "underpredicted"] == 1
    assert grouped.loc[1, "overpredicted"] == 1
