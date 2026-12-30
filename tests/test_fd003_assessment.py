"""Synthetic assessment tests and optional local FD003 evidence checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd003 import FD003_COLUMNS, load_fd003  # noqa: E402
from aviation_mro.preprocessing.fd003_assessment import (  # noqa: E402
    assess_fd003,
    sensor_characteristics,
    setting_summary,
)

RAW_FD003 = PROJECT_ROOT / "data" / "raw" / "fd003"
FD003_AVAILABLE = all(
    (RAW_FD003 / name).is_file() for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")
)


def _synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_rows = []
    for unit_id in range(1, 9):
        slope = 0.15 if unit_id <= 4 else -0.12
        for cycle in range(1, 13):
            row = dict.fromkeys(FD003_COLUMNS, 10.0)
            row.update(
                {
                    "unit_id": unit_id,
                    "cycle": cycle,
                    "setting_1": (unit_id % 2) * 0.0001,
                    "setting_2": 0.0002,
                    "setting_3": 100.0,
                    "sensor_01": 5.0,
                    "sensor_02": 20.0 + slope * cycle,
                    "sensor_03": 30.0 + (unit_id / 10.0) * cycle,
                }
            )
            train_rows.append(row)
    test_rows = []
    for unit_id in range(101, 105):
        for cycle in range(1, 9):
            row = dict.fromkeys(FD003_COLUMNS, 10.0)
            row.update(
                {
                    "unit_id": unit_id,
                    "cycle": cycle,
                    "setting_1": 0.0001,
                    "setting_2": 0.0002,
                    "setting_3": 100.0,
                    "sensor_01": 5.0,
                    "sensor_02": 80.0 + cycle,
                    "sensor_03": 30.0 + cycle,
                }
            )
            test_rows.append(row)
    return (
        pd.DataFrame(train_rows, columns=FD003_COLUMNS),
        pd.DataFrame(test_rows, columns=FD003_COLUMNS),
    )


def test_setting_and_sensor_assessments_report_observed_jitter_and_constants() -> None:
    train, test = _synthetic_frames()

    settings = setting_summary(train, test)
    sensors = sensor_characteristics(train, test)

    assert settings.loc[settings["setting"] == "setting_3", "variation"].eq("constant").all()
    assert settings.loc[settings["setting"] == "setting_1", "n_unique"].max() > 1
    constant = sensors.loc[(sensors["split"] == "train") & (sensors["sensor"] == "sensor_01")]
    assert constant.iloc[0]["classification"] == "constant"


def test_train_only_trends_and_exploratory_grouping() -> None:
    train, test = _synthetic_frames()

    result = assess_fd003(train, test, seed=7)

    assert result.summary["train_only_for_degradation_and_grouping"] is True
    assert result.summary["test_rul_used"] is False
    assert set(result.engine_slopes["unit_id"]) == set(train["unit_id"])
    assert set(result.engine_groups["unit_id"]).issubset(set(train["unit_id"]))
    slope = result.degradation_trends.set_index("sensor").loc["sensor_02"]
    assert slope["median_slope_per_cycle"] != 0
    assert not result.distribution_shift.empty


@pytest.mark.skipif(not FD003_AVAILABLE, reason="requires local gitignored data/raw/fd003 inputs")
def test_local_settings_and_sensor_assessment_is_data_derived() -> None:
    tables = load_fd003(RAW_FD003)

    settings = setting_summary(tables["train"], tables["test"])
    sensors = sensor_characteristics(tables["train"], tables["test"])

    assert (
        settings.loc[
            (settings["split"] == "train") & (settings["setting"] == "setting_3"),
            "variation",
        ].item()
        == "constant"
    )
    assert sensors.loc[
        (sensors["split"] == "train") & (sensors["classification"] == "constant"), "sensor"
    ].tolist()
