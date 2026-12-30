"""FD003 EDA output tests with synthetic fixtures and optional raw-data run."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.analytics.fd003_eda import run_fd003_eda  # noqa: E402
from aviation_mro.ingestion.fd003 import FD003_COLUMNS  # noqa: E402

RAW_FD003 = PROJECT_ROOT / "data" / "raw" / "fd003"
FD003_AVAILABLE = all(
    (RAW_FD003 / name).is_file() for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")
)


def _write_synthetic_inputs(directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for split, units, cycles in (("train", range(1, 7), 12), ("test", range(11, 15), 8)):
        rows = []
        for unit_id in units:
            slope = 0.2 if unit_id % 2 else -0.1
            for cycle in range(1, cycles + 1):
                row = {column: float(10 + int(column[-2:])) for column in FD003_COLUMNS[5:]}
                row.update(
                    {
                        "unit_id": unit_id,
                        "cycle": cycle,
                        "setting_1": 0.0001 * (unit_id % 2),
                        "setting_2": 0.0002,
                        "setting_3": 100.0,
                        "sensor_01": 5.0,
                        "sensor_02": 20.0 + slope * cycle,
                        "sensor_03": 30.0 + unit_id * cycle / 20,
                    }
                )
                rows.append(row)
        frames[split] = pd.DataFrame(rows, columns=FD003_COLUMNS)
    contents = {
        "train_FD003.txt": frames["train"].to_csv(sep=" ", header=False, index=False),
        "test_FD003.txt": frames["test"].to_csv(sep=" ", header=False, index=False),
        "RUL_FD003.txt": "".join(f"{10 + index}\n" for index in range(4)),
    }
    expected = {}
    for filename, text in contents.items():
        payload = text.encode()
        (directory / filename).write_bytes(payload)
        expected[filename] = hashlib.sha256(payload).hexdigest()
    return expected


def test_synthetic_eda_writes_csv_json_and_plots(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    expected = _write_synthetic_inputs(input_dir)
    output_dir = tmp_path / "eda"

    report = run_fd003_eda(input_dir, output_dir, seed=31, expected_checksums=expected)

    assert report["schema_version"] == "fd003-eda-v1"
    assert report["validation"]["valid"] is True
    assert report["source"]["archive_sha256"] is None
    for filename in (
        "dataset_summary.csv",
        "operating_settings.csv",
        "sensor_characteristics.csv",
        "train_test_distribution_shift.csv",
        "degradation_trends.csv",
        "per_engine_sensor_slopes.csv",
        "exploratory_engine_groups.csv",
        "exploratory_group_sensor_slopes.csv",
        "eda_fd003_report.json",
    ):
        assert (output_dir / filename).is_file()
        assert (output_dir / filename).stat().st_size > 0
    assert len(list((output_dir / "plots").glob("*.png"))) >= 3
    saved_report = json.loads((output_dir / "eda_fd003_report.json").read_text(encoding="utf-8"))
    assert saved_report["source"]["extraction_note"].startswith("Synthetic")


@pytest.mark.skipif(not FD003_AVAILABLE, reason="requires local gitignored data/raw/fd003 inputs")
def test_local_eda_outputs_are_written_only_under_tmp_path(tmp_path: Path) -> None:
    output_dir = tmp_path / "local-eda"

    report = run_fd003_eda(RAW_FD003, output_dir)

    assert report["validation"]["valid"] is True
    assert report["datasets"][0]["rows"] == 24720
    assert (output_dir / "eda_fd003_report.json").is_file()
