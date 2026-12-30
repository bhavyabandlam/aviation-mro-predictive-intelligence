"""Schema, sequence, alignment, and provenance checks for NASA FD003."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column
from pandera.errors import SchemaError, SchemaErrors

from aviation_mro.ingestion.fd003 import FD003_COLUMNS, FD003_FILES, ingestion_report

FD003_SHA256 = {
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
}
FD003_ARCHIVE_SHA256 = "c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2"

FD003_SCHEMA = pa.DataFrameSchema(
    columns={
        "unit_id": Column(int, Check.gt(0), nullable=False),
        "cycle": Column(int, Check.gt(0), nullable=False),
        "setting_1": Column(float, nullable=False),
        "setting_2": Column(float, nullable=False),
        "setting_3": Column(float, nullable=False),
        **{f"sensor_{index:02d}": Column(float, nullable=False) for index in range(1, 22)},
    },
    checks=[
        Check(
            lambda frame: np.isfinite(frame.select_dtypes(include=[np.number])).all().all(),
            error="non-finite values are not allowed",
        ),
        Check(
            lambda frame: not frame.duplicated(subset=["unit_id", "cycle"]).any(),
            error="duplicate (unit_id, cycle) keys",
        ),
    ],
    coerce=True,
    strict=True,
    ordered=True,
)


def sha256_file(path: str | Path) -> str:
    """Compute a file's SHA-256 without changing it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_fd003_table(df: pd.DataFrame, name: str = "dataset") -> pd.DataFrame:
    """Validate a parsed train/test table against the canonical 26-column schema."""
    if list(df.columns) != FD003_COLUMNS:
        raise ValueError(f"{name}: columns must exactly match the canonical FD003 schema")
    for column in ("unit_id", "cycle"):
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{name}: {column} must contain integer-valued engine IDs/cycles")
    return FD003_SCHEMA.validate(df, lazy=True)


def check_monotonic_cycles(df: pd.DataFrame) -> list[str]:
    """Check in-file cycle order and continuous 1..N cycles for each engine."""
    issues: list[str] = []
    for unit_id, group in df.groupby("unit_id", sort=False):
        cycles = group["cycle"].to_numpy()
        if len(cycles) > 1 and not np.all(np.diff(cycles) > 0):
            issues.append(f"unit {unit_id}: cycle values are not strictly increasing in file order")
        expected = np.arange(1, len(cycles) + 1)
        if not np.array_equal(np.sort(cycles), expected):
            issues.append(f"unit {unit_id}: cycles are not continuous from 1 through {len(cycles)}")
    return issues


def validate_rul(rul: pd.DataFrame, n_test_engines: int) -> list[str]:
    """Check the official one-column RUL vector and its test-engine alignment."""
    issues: list[str] = []
    if list(rul.columns) != ["rul"]:
        return ["RUL must contain exactly one column named 'rul'"]
    values = pd.to_numeric(rul["rul"], errors="coerce")
    if len(values) != n_test_engines:
        issues.append(f"RUL rows {len(values)} do not match test engines {n_test_engines}")
    if values.isna().any():
        issues.append("RUL contains missing or non-numeric values")
    elif not np.isfinite(values.to_numpy(dtype=float)).all():
        issues.append("RUL contains non-finite values")
    elif (values < 0).any():
        issues.append("RUL contains negative values")
    return issues


def verify_file_checksums(
    input_dir: str | Path,
    expected: dict[str, str] | None = None,
) -> dict[str, dict[str, str | bool | None]]:
    """Compare raw input fingerprints to the verified NASA FD003 file hashes."""
    root = Path(input_dir)
    expected_hashes = expected if expected is not None else FD003_SHA256
    results: dict[str, dict[str, str | bool | None]] = {}
    for filename in FD003_FILES:
        expected_hash = expected_hashes.get(filename)
        path = root / filename
        if not path.is_file():
            results[filename] = {
                "path": str(path),
                "expected_sha256": expected_hash,
                "actual_sha256": None,
                "matches": False,
            }
            continue
        actual_hash = sha256_file(path)
        results[filename] = {
            "path": str(path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": expected_hash is not None and actual_hash == expected_hash,
        }
    return results


def validate_fd003_dataset(
    tables: dict[str, pd.DataFrame],
    input_dir: str | Path | None = None,
    expected_checksums: dict[str, str] | None = None,
) -> dict[str, object]:
    """Return a machine-readable validation report; no source data are altered."""
    issues: list[str] = []
    for split in ("train", "test"):
        frame = tables[split]
        try:
            validate_fd003_table(frame, split)
        except (SchemaError, SchemaErrors, ValueError) as exc:
            issues.append(f"{split} schema: {exc}")
        if {"unit_id", "cycle"} <= set(frame.columns):
            issues.extend(f"{split}: {issue}" for issue in check_monotonic_cycles(frame))
    rul_issues = validate_rul(tables["rul"], int(tables["test"]["unit_id"].nunique()))
    issues.extend(f"RUL: {issue}" for issue in rul_issues)

    checksums = (
        verify_file_checksums(input_dir, expected_checksums) if input_dir is not None else {}
    )
    for filename, result in checksums.items():
        if not result["matches"]:
            issues.append(f"{filename}: SHA-256 does not match the verified FD003 fingerprint")
    return {
        "valid": not issues,
        "issues": issues,
        "ingestion": ingestion_report(tables),
        "checksums": checksums,
    }
