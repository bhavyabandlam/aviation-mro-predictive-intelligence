"""FD002 data cleaning/preprocessing assessment (read-only analysis)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def missing_values(df: pd.DataFrame) -> dict:
    return {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}


def duplicate_records(df: pd.DataFrame) -> int:
    return int(df.duplicated().sum())


def invalid_numeric(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            nonfinite = int((~np.isfinite(df[c])).sum())
            if nonfinite:
                out[c] = nonfinite
    return out


def constant_columns(df: pd.DataFrame, tol: float = 1e-12) -> list[str]:
    return [c for c in df.columns if df[c].nunique() <= 1 or df[c].std() <= tol]


def near_constant_columns(df: pd.DataFrame, threshold: float = 0.01) -> list[str]:
    # coefficient of variation below threshold
    res = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            m = df[c].mean()
            if m != 0 and (df[c].std() / abs(m)) < threshold:
                res.append(c)
    return res


def operating_setting_distribution(df: pd.DataFrame) -> dict:
    return {c: df[c].value_counts().to_dict() for c in ["setting_1", "setting_2", "setting_3"]}


def sensor_summary(df: pd.DataFrame) -> pd.DataFrame:
    sensors = [c for c in df.columns if c.startswith("sensor_")]
    return df[sensors].describe().T


def assessment_report(train: pd.DataFrame, test: pd.DataFrame) -> str:
    lines = []
    for name, df in [("train", train), ("test", test)]:
        lines.append(f"=== {name} ===")
        lines.append(f"rows={len(df)} cols={df.shape[1]}")
        mv = missing_values(df)
        lines.append(f"missing values: {mv if mv else 'none'}")
        lines.append(f"duplicate full rows: {duplicate_records(df)}")
        inv = invalid_numeric(df)
        lines.append(f"non-finite numeric: {inv if inv else 'none'}")
        cc = constant_columns(df)
        lines.append(f"constant columns: {cc if cc else 'none'}")
        nc = near_constant_columns(df)
        lines.append(f"near-constant (cv<0.01): {nc if nc else 'none'}")
    lines.append("")
    lines.append("Operating settings (train) unique values:")
    for k, v in operating_setting_distribution(train).items():
        lines.append(f"  {k}: {len(v)} distinct -> {sorted(v.keys())[:8]}")
    lines.append("")
    lines.append("Recommendation: No row deletion needed. Preserve all columns.")
    lines.append("Future preprocessing: normalize per operating condition before modeling.")
    return "\n".join(lines)
