"""Schema, sequence, label alignment, and checksum tests for FD003."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd003 import FD003_COLUMNS, load_fd003  # noqa: E402
from aviation_mro.validation.fd003 import (  # noqa: E402
    check_monotonic_cycles,
    validate_fd003_dataset,
    validate_fd003_table,
    validate_rul,
    verify_file_checksums,
)

RAW_FD003 = PROJECT_ROOT / "data" / "raw" / "fd003"
FD003_AVAILABLE = all(
    (RAW_FD003 / name).is_file() for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")
)


def _frame(unit_ids: list[int] | None = None, cycles: list[int] | None = None) -> pd.DataFrame:
    ids = unit_ids if unit_ids is not None else [1, 1]
    cycle_values = cycles if cycles is not None else [1, 2]
    rows = []
    for unit_id, cycle in zip(ids, cycle_values, strict=True):
        rows.append(
            {
                column: (unit_id if column == "unit_id" else cycle if column == "cycle" else 100.0)
                for column in FD003_COLUMNS
            }
        )
    return pd.DataFrame(rows, columns=FD003_COLUMNS)


def test_valid_canonical_table_passes() -> None:
    frame = _frame()
    result = validate_fd003_table(frame)

    assert list(result.columns) == FD003_COLUMNS


@pytest.mark.parametrize(
    ("column", "value", "error_type"),
    [
        ("unit_id", 0, pandera.errors.SchemaErrors),
        ("cycle", 0, pandera.errors.SchemaErrors),
        ("unit_id", 1.5, ValueError),
        ("sensor_01", np.inf, pandera.errors.SchemaErrors),
    ],
)
def test_invalid_numeric_values_are_rejected(
    column: str, value: float, error_type: type[Exception]
) -> None:
    frame = _frame()
    if column == "unit_id" and isinstance(value, float):
        frame["unit_id"] = frame["unit_id"].astype(float)
    frame.loc[0, column] = value

    with pytest.raises(error_type):
        validate_fd003_table(frame)


def test_schema_rejects_missing_column_and_duplicate_keys() -> None:
    missing = _frame().drop(columns=["sensor_21"])
    duplicate = pd.concat([_frame().iloc[[0]], _frame().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="canonical FD003 schema"):
        validate_fd003_table(missing)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_fd003_table(duplicate)


def test_cycle_check_detects_ordering_and_gaps() -> None:
    out_of_order = _frame(cycles=[2, 1])
    gap = _frame(cycles=[1, 3])

    assert any("not strictly increasing" in issue for issue in check_monotonic_cycles(out_of_order))
    assert any("not continuous" in issue for issue in check_monotonic_cycles(gap))


def test_rul_alignment_and_values_are_checked() -> None:
    assert validate_rul(pd.DataFrame({"rul": [1.0, 2.0]}), 2) == []
    assert validate_rul(pd.DataFrame({"rul": [1.0]}), 2)
    assert validate_rul(pd.DataFrame({"rul": [-1.0, 2.0]}), 2)


def test_checksum_verification_uses_explicit_expected_hashes(tmp_path: Path) -> None:
    contents = {
        "train_FD003.txt": b"train",
        "test_FD003.txt": b"test",
        "RUL_FD003.txt": b"rul",
    }
    expected = {}
    for filename, payload in contents.items():
        (tmp_path / filename).write_bytes(payload)
        expected[filename] = hashlib.sha256(payload).hexdigest()

    result = verify_file_checksums(tmp_path, expected)

    assert all(entry["matches"] for entry in result.values())
    expected["test_FD003.txt"] = "0" * 64
    assert not verify_file_checksums(tmp_path, expected)["test_FD003.txt"]["matches"]


@pytest.mark.skipif(not FD003_AVAILABLE, reason="requires local gitignored data/raw/fd003 inputs")
def test_local_fd003_inputs_pass_schema_sequence_and_checksum_checks() -> None:
    tables = load_fd003(RAW_FD003)

    report = validate_fd003_dataset(tables, input_dir=RAW_FD003)

    assert report["valid"] is True, report["issues"]
    assert report["ingestion"]["rul_matches_test_engines"] is True
    assert all(entry["matches"] for entry in report["checksums"].values())
