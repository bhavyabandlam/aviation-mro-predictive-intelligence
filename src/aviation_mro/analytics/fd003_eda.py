"""Raw-data EDA exports for NASA C-MAPSS FD003."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aviation_mro.ingestion.fd003 import load_fd003
from aviation_mro.preprocessing.fd003_assessment import FD003Assessment, assess_fd003
from aviation_mro.validation.fd003 import (
    FD003_ARCHIVE_SHA256,
    validate_fd003_dataset,
)

SCHEMA_VERSION = "fd003-eda-v1"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return _json_safe(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _json_safe(value.to_dict())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _dataset_summary(frame: pd.DataFrame, name: str) -> dict[str, object]:
    engine_cycles = frame.groupby("unit_id")["cycle"].agg(["min", "max"])
    lifetimes = engine_cycles["max"] - engine_cycles["min"] + 1
    return {
        "split": name,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "engines": int(frame["unit_id"].nunique()),
        "cycle_min": int(frame["cycle"].min()),
        "cycle_max": int(frame["cycle"].max()),
        "engine_lifetime_min": int(lifetimes.min()),
        "engine_lifetime_median": float(lifetimes.median()),
        "engine_lifetime_max": int(lifetimes.max()),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_unit_cycle": int(frame.duplicated(["unit_id", "cycle"]).sum()),
    }


def _save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_setting_distributions(train: pd.DataFrame, test: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, setting in zip(axes, ("setting_1", "setting_2", "setting_3"), strict=True):
        axis.hist(train[setting], bins=40, alpha=0.55, density=True, label="Train")
        axis.hist(test[setting], bins=40, alpha=0.45, density=True, label="Test")
        axis.set_title(setting)
        axis.set_ylabel("Density")
        axis.legend()
    _save_plot(fig, path)


def _plot_distribution_shift(shift: pd.DataFrame, path: Path) -> None:
    ordered = shift.sort_values("ks_d", ascending=True)
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.barh(ordered["sensor"], ordered["ks_d"], color="#2b8cbe")
    axis.set_xlabel("Kolmogorov-Smirnov D (descriptive effect size)")
    axis.set_title("Raw train/test sensor distribution differences")
    _save_plot(fig, path)


def _plot_degradation(trends: pd.DataFrame, path: Path) -> None:
    ordered = trends.dropna(subset=["median_slope_per_cycle"]).copy()
    ordered["absolute_median_slope"] = ordered["median_slope_per_cycle"].abs()
    ordered = ordered.nlargest(12, "absolute_median_slope").sort_values("median_slope_per_cycle")
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(ordered["sensor"], ordered["median_slope_per_cycle"], color="#f0a35e")
    axis.axvline(0, color="#444444", linewidth=0.8)
    axis.set_xlabel("Median per-engine linear slope (recorded units / cycle)")
    axis.set_title("Train-only sensor degradation trends")
    _save_plot(fig, path)


def _plot_group_trajectories(
    train: pd.DataFrame,
    assessment: FD003Assessment,
    path: Path,
) -> None:
    if assessment.engine_groups.empty:
        return
    group_summary = assessment.group_sensor_summary
    ranges = group_summary.pivot(
        index="sensor", columns="exploratory_group", values="median_slope_per_cycle"
    )
    if ranges.shape[1] < 2:
        return
    ranges["group_slope_range"] = ranges.max(axis=1) - ranges.min(axis=1)
    selected = ranges["group_slope_range"].abs().nlargest(3).index.tolist()
    grouped = train.merge(
        assessment.engine_groups, on="unit_id", how="inner", validate="many_to_one"
    )
    fig, axes = plt.subplots(
        len(selected), 1, figsize=(9, max(3, 2.6 * len(selected))), squeeze=False
    )
    for axis, sensor in zip(axes[:, 0], selected, strict=True):
        normalized_rows = []
        for _unit_id, engine in grouped.groupby("unit_id", sort=True):
            first_cycle = float(engine["cycle"].min())
            end_cycle = float(engine["cycle"].max())
            span = end_cycle - first_cycle
            if span <= 0:
                continue
            start = end_cycle - 0.2 * span
            engine = engine[engine["cycle"] >= start]
            group_id = int(engine["exploratory_group"].iloc[0])
            part = engine[["cycle", sensor]].copy()
            part["life_fraction"] = (part["cycle"] - start) / (end_cycle - start)
            part["life_bin"] = np.minimum((part["life_fraction"] * 20).astype(int), 19)
            part["exploratory_group"] = group_id
            normalized_rows.append(part)
        if not normalized_rows:
            continue
        normalized = pd.concat(normalized_rows, ignore_index=True)
        means = normalized.groupby(["exploratory_group", "life_bin"])[sensor].mean().reset_index()
        for group_id, points in means.groupby("exploratory_group"):
            axis.plot(
                points["life_bin"] / 19,
                points[sensor],
                label=f"Exploratory group {group_id}",
            )
        axis.set_title(sensor)
        axis.set_xlabel("Normalized final 20% of training-engine life")
        axis.set_ylabel("Raw recorded value")
        axis.legend()
    fig.suptitle("Train-only exploratory slope groups; not validated fault-mode labels")
    _save_plot(fig, path)


def run_fd003_eda(
    input_dir: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    expected_checksums: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate inputs, compute raw-data EDA, and write CSV/JSON/PNG outputs."""
    inputs = Path(input_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plots_dir = destination / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    tables = load_fd003(inputs)
    validation = validate_fd003_dataset(
        tables, input_dir=inputs, expected_checksums=expected_checksums
    )
    if not validation["valid"]:
        raise ValueError(f"FD003 validation failed: {validation['issues']}")
    train, test = tables["train"], tables["test"]
    assessment = assess_fd003(train, test, seed=seed)

    dataset_summary = pd.DataFrame(
        [_dataset_summary(train, "train"), _dataset_summary(test, "test")]
    )
    exports = {
        "dataset_summary.csv": dataset_summary,
        "operating_settings.csv": assessment.settings,
        "sensor_characteristics.csv": assessment.sensors,
        "train_test_distribution_shift.csv": assessment.distribution_shift,
        "degradation_trends.csv": assessment.degradation_trends,
        "per_engine_sensor_slopes.csv": assessment.engine_slopes,
        "exploratory_engine_groups.csv": assessment.engine_groups,
        "exploratory_group_sensor_slopes.csv": assessment.group_sensor_summary,
    }
    for filename, frame in exports.items():
        frame.to_csv(destination / filename, index=False)

    _plot_setting_distributions(train, test, plots_dir / "operating_settings.png")
    _plot_distribution_shift(
        assessment.distribution_shift, plots_dir / "train_test_sensor_shift.png"
    )
    _plot_degradation(assessment.degradation_trends, plots_dir / "train_degradation_trends.png")
    _plot_group_trajectories(train, assessment, plots_dir / "train_exploratory_groups.png")

    checksum_report = cast(dict[str, dict[str, str | bool | None]], validation["checksums"])
    input_hashes = {
        name: value["actual_sha256"] if isinstance(value["actual_sha256"], str) else None
        for name, value in checksum_report.items()
    }
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "source": {
            "dataset": "NASA C-MAPSS FD003 simulated engine data",
            "official_url": (
                "https://phm-datasets.s3.amazonaws.com/NASA/"
                "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
            ),
            "archive_sha256": FD003_ARCHIVE_SHA256 if expected_checksums is None else None,
            "extraction_date": "2026-12-29" if expected_checksums is None else None,
            "extraction_note": (
                "Extracted locally from the existing official archive; no fresh download."
                if expected_checksums is None
                else "Synthetic test input; not the official NASA source."
            ),
            "input_sha256": input_hashes,
        },
        "validation": validation,
        "datasets": dataset_summary.to_dict(orient="records"),
        "assessment": assessment.summary,
        "settings": assessment.settings.to_dict(orient="records"),
        "sensor_characteristics": assessment.sensors.to_dict(orient="records"),
        "train_test_distribution_shift": assessment.distribution_shift.to_dict(orient="records"),
        "degradation_trends": assessment.degradation_trends.to_dict(orient="records"),
        "limitations": [
            "FD003 is NASA C-MAPSS simulated data, not physical engine telemetry.",
            "Settings and sensor values are in recorded units; "
            "physical units are not specified in the included documentation.",
            "Train/test comparisons are descriptive; test RUL is not used in assessment or EDA.",
            "Degradation slopes, early/late changes, and groups use training engines only.",
            "Exploratory KMeans groups are not validated fault-mode labels "
            "or confirmatory findings.",
            "No test RUL labels are expanded to cycle-level targets.",
        ],
    }
    safe_report = cast(dict[str, object], _json_safe(report))
    (destination / "eda_fd003_report.json").write_text(
        json.dumps(safe_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return safe_report
