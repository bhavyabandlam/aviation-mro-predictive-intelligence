"""Read-only ingestion for NASA C-MAPSS FD003 source files."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

FD003_COLUMNS = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{index:02d}" for index in range(1, 22)
]
FD003_FILES = ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")


def _read_table(source: str | Path, filename: str, expected_columns: int) -> pd.DataFrame:
    path = Path(source)
    if path.is_dir():
        frame = pd.read_csv(
            path / filename,
            sep=r"\s+",
            header=None,
            engine="python",
            on_bad_lines="error",
        )
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if Path(name).name == filename]
            if len(members) != 1:
                raise FileNotFoundError(
                    f"{filename}: expected one archive member, found {len(members)}"
                )
            with archive.open(members[0]) as stream:
                frame = pd.read_csv(
                    stream,
                    sep=r"\s+",
                    header=None,
                    engine="python",
                    on_bad_lines="error",
                )
    else:
        raise ValueError(f"source must be a directory or ZIP archive: {path}")

    if frame.shape[1] != expected_columns:
        raise ValueError(f"{filename}: expected {expected_columns} columns, got {frame.shape[1]}")
    return frame


def load_fd003_table(source: str | Path, filename: str) -> pd.DataFrame:
    """Load a headerless 26-column FD003 train or test table."""
    if filename not in FD003_FILES[:2]:
        raise ValueError(f"unsupported FD003 table filename: {filename}")
    frame = _read_table(source, filename, len(FD003_COLUMNS))
    frame.columns = FD003_COLUMNS
    return frame


def load_fd003_rul(source: str | Path) -> pd.DataFrame:
    """Load the one-column official FD003 test RUL vector."""
    frame = _read_table(source, "RUL_FD003.txt", 1)
    frame.columns = ["rul"]
    return frame


def load_fd003(source: str | Path) -> dict[str, pd.DataFrame]:
    """Return raw ``train``, ``test`` and ``rul`` FD003 tables."""
    return {
        "train": load_fd003_table(source, "train_FD003.txt"),
        "test": load_fd003_table(source, "test_FD003.txt"),
        "rul": load_fd003_rul(source),
    }


def ingestion_report(tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Summarize ingested dimensions and basic key/label alignment."""
    train, test, rul = tables["train"], tables["test"], tables["rul"]
    return {
        "train_rows": int(len(train)),
        "train_columns": int(train.shape[1]),
        "train_engines": int(train["unit_id"].nunique()),
        "test_rows": int(len(test)),
        "test_columns": int(test.shape[1]),
        "test_engines": int(test["unit_id"].nunique()),
        "rul_labels": int(len(rul)),
        "rul_matches_test_engines": bool(len(rul) == test["unit_id"].nunique()),
        "train_duplicate_unit_cycle": int(train.duplicated(subset=["unit_id", "cycle"]).sum()),
        "test_duplicate_unit_cycle": int(test.duplicated(subset=["unit_id", "cycle"]).sum()),
        "train_missing_cells": int(train.isna().sum().sum()),
        "test_missing_cells": int(test.isna().sum().sum()),
    }
