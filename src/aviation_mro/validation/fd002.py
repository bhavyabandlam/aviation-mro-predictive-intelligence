"""Pandera validation for NASA C-MAPSS FD002 data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column

FD002_SCHEMA = pa.DataFrameSchema(
    columns={
        "unit_id": Column(int, Check.gt(0), nullable=False),
        "cycle": Column(int, Check.gt(0), nullable=False),
        "setting_1": Column(float, Check(lambda s: s.notna().all()), nullable=False),
        "setting_2": Column(float, nullable=False),
        "setting_3": Column(float, nullable=False),
    }
    | {f"sensor_{i:02d}": Column(float, nullable=False) for i in range(1, 22)},
    checks=[
        Check(lambda df: df["unit_id"].gt(0).all(), error="unit_id must be positive"),
        Check(lambda df: df["cycle"].gt(0).all(), error="cycle must be positive"),
        Check(
            lambda df: np.isfinite(df.select_dtypes(include=[np.number])).all().all(),
            error="non-finite values not allowed",
        ),
        Check(
            lambda df: not df.duplicated(subset=["unit_id", "cycle"]).any(),
            error="duplicate (unit_id, cycle)",
        ),
    ],
    coerce=True,
    strict=True,
)


def validate_fd002(df: pd.DataFrame, name: str = "dataset") -> pd.DataFrame:
    """Validate a FD002 table; raises SchemaError on failure."""
    return FD002_SCHEMA.validate(df, lazy=True)


def check_continuous_cycles(df: pd.DataFrame) -> list[str]:
    issues = []
    for uid, g in df.groupby("unit_id"):
        cycles = sorted(g["cycle"].tolist())
        expected = list(range(1, len(cycles) + 1))
        if cycles != expected:
            issues.append(f"unit {uid}: cycles not continuous (got {cycles[:5]}...)")
    return issues


def validate_rul(rul: pd.DataFrame, n_test_engines: int) -> list[str]:
    issues = []
    if len(rul) != n_test_engines:
        issues.append(f"RUL rows {len(rul)} != test engines {n_test_engines}")
    if rul.isna().any().any():
        issues.append("RUL contains missing values")
    if (rul["rul"] < 0).any():
        issues.append("RUL contains negative values")
    return issues


def data_quality_report(tables: dict) -> str:
    train, test, rul = tables["train"], tables["test"], tables["rul"]
    lines = []
    for name, df in [("train", train), ("test", test)]:
        try:
            validate_fd002(df, name)
            lines.append(f"{name}: Pandera schema PASSED")
        except Exception as e:
            lines.append(f"{name}: FAILED -> {e}")
        issues = check_continuous_cycles(df)
        lines.append(f"{name}: continuous-cycle issues = {len(issues)}")
        if issues:
            lines.append("  " + "; ".join(issues[:5]))
    rul_issues = validate_rul(rul, test["unit_id"].nunique())
    lines.append(f"RUL: issues = {rul_issues if rul_issues else 'none'}")
    return "\n".join(lines)
