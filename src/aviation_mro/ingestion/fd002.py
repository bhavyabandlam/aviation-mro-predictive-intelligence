"""Pandas ingestion for the NASA C-MAPSS FD002 dataset.

Reads the three official whitespace-delimited files (train/test/RUL) and
returns typed pandas DataFrames. Does not clean data or compute RUL.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

FD002_COLUMNS = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i:02d}" for i in range(1, 22)
]
assert len(FD002_COLUMNS) == 26

FD002_FILES = ("train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt")


def _open_text(source: str | Path, filename: str) -> Any:
    p = Path(source)
    if p.is_dir():
        return open(p / filename, encoding="utf-8")
    if p.suffix.lower() == ".zip":
        z = zipfile.ZipFile(p)
        return z.open(filename)
    return open(p, encoding="utf-8")


def load_fd002_table(source: str | Path, filename: str) -> pd.DataFrame:
    """Load one FD002 whitespace-delimited table into a DataFrame."""
    with _open_text(source, filename) as fh:
        df = pd.read_csv(
            fh,
            sep=r"\s+",
            header=None,
            engine="python",
        )
    if df.shape[1] != len(FD002_COLUMNS):
        raise ValueError(f"{filename}: expected {len(FD002_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = FD002_COLUMNS
    # verify no malformed/short rows were silently dropped
    return df


def load_fd002_rul(source: str | Path) -> pd.DataFrame:
    with _open_text(source, "RUL_FD002.txt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != 1:
        raise ValueError(f"RUL_FD002.txt: expected 1 column, got {df.shape[1]}")
    df.columns = ["rul"]
    return df


def load_fd002(source: str | Path) -> dict[str, pd.DataFrame]:
    """Return {'train','test','rul'} DataFrames for FD002 (read-only ingestion)."""
    train = load_fd002_table(source, "train_FD002.txt")
    test = load_fd002_table(source, "test_FD002.txt")
    rul = load_fd002_rul(source)
    return {"train": train, "test": test, "rul": rul}


def ingestion_report(tables: dict[str, pd.DataFrame]) -> dict:
    train, test, rul = tables["train"], tables["test"], tables["rul"]
    train_dup = int(train.duplicated(subset=["unit_id", "cycle"]).sum())
    test_dup = int(test.duplicated(subset=["unit_id", "cycle"]).sum())
    return {
        "train_rows": len(train),
        "train_cols": train.shape[1],
        "train_engines": int(train["unit_id"].nunique()),
        "test_rows": len(test),
        "test_cols": test.shape[1],
        "test_engines": int(test["unit_id"].nunique()),
        "rul_labels": len(rul),
        "rul_matches_test_engines": len(rul) == test["unit_id"].nunique(),
        "train_missing": int(train.isna().sum().sum()),
        "test_missing": int(test.isna().sum().sum()),
        "train_dup_engine_cycle": train_dup,
        "test_dup_engine_cycle": test_dup,
        "train_dtypes": {c: str(t) for c, t in train.dtypes.items()},
    }
