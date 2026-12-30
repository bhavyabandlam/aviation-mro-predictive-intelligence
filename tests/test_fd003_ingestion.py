"""Unit and local-data tests for FD003 text ingestion."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd003 import (  # noqa: E402
    FD003_COLUMNS,
    load_fd003,
    load_fd003_table,
)

RAW_FD003 = PROJECT_ROOT / "data" / "raw" / "fd003"
FD003_AVAILABLE = all(
    (RAW_FD003 / name).is_file() for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")
)


def _text_row(unit_id: int = 1, cycle: int = 1) -> str:
    values = [unit_id, cycle, 0.0, 0.0, 100.0, *[float(i) for i in range(21)]]
    return " ".join(str(value) for value in values)


def test_load_tables_from_directory_and_handle_trailing_whitespace(tmp_path: Path) -> None:
    (tmp_path / "train_FD003.txt").write_text(
        f"{_text_row()}   \n{_text_row(cycle=2)} \t\n", encoding="utf-8"
    )
    (tmp_path / "test_FD003.txt").write_text(f"{_text_row()}\n", encoding="utf-8")
    (tmp_path / "RUL_FD003.txt").write_text("10  \n", encoding="utf-8")

    tables = load_fd003(tmp_path)

    assert list(tables["train"].columns) == FD003_COLUMNS
    assert tables["train"].shape == (2, 26)
    assert list(tables["test"].columns) == FD003_COLUMNS
    assert tables["rul"].to_dict(orient="list") == {"rul": [10]}


def test_loader_rejects_incorrect_column_count(tmp_path: Path) -> None:
    (tmp_path / "train_FD003.txt").write_text("1 1 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected 26 columns, got 3"):
        load_fd003_table(tmp_path, "train_FD003.txt")


def test_loader_reads_named_members_from_zip(tmp_path: Path) -> None:
    archive_path = tmp_path / "fd003.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train_FD003.txt", _text_row() + "\n")

    frame = load_fd003_table(archive_path, "train_FD003.txt")

    assert frame.shape == (1, 26)
    assert frame.iloc[0]["unit_id"] == 1


@pytest.mark.skipif(not FD003_AVAILABLE, reason="requires local gitignored data/raw/fd003 inputs")
def test_local_inputs_load_with_canonical_schema() -> None:
    tables = load_fd003(RAW_FD003)

    assert tables["train"].shape == (24720, 26)
    assert tables["test"].shape == (16596, 26)
    assert list(tables["train"].columns) == FD003_COLUMNS
    assert tables["rul"].shape == (100, 1)
