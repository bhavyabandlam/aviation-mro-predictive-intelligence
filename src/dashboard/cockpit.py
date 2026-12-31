"""Saved-data preparation and rendering for the engine maintenance cockpit."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from textwrap import dedent
from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl

LOGGER = logging.getLogger(__name__)
_SENSOR_FEATURE = re.compile(r"sensor_0*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SensorDriver:
    """One saved SHAP driver paired with observed sensor averages."""

    channel: str
    column: str
    feature: str
    importance: float
    selected_average: float | None
    baseline_average: float | None
    share_percent: float | None
    training_low: float | None
    training_high: float | None
    range_label: str


@dataclass
class EngineEvidence:
    """Real saved observations and model outputs for one selected engine."""

    dataset: str
    engine_id: str | None
    split_label: str
    frame: pd.DataFrame
    baseline: pd.DataFrame
    drivers: list[SensorDriver]
    rul_cycles: list[int]
    rul_values: list[float]
    prediction: float | None
    observed_rul: float | None
    current_cycle: int | None
    max_observed_cycle: int | None
    anomaly_cycles: list[int]
    anomaly_rate: float | None
    anomaly_count: int | None
    anomaly_total: int | None
    threshold: float | None
    hero_label: str
    hero_value: str
    hero_status: str
    hero_detail: str
    progress: float | None
    progress_label: str | None = None


@st.cache_data(ttl=300, show_spinner=False)
def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    except (OSError, ValueError) as exc:
        LOGGER.warning("Could not read cockpit data %s: %s", path, exc)
        return pd.DataFrame()


def _frame(dataset: str, split: str) -> pd.DataFrame:
    try:
        loaded: pd.DataFrame | None
        if dataset == "FD001":
            loaded = dl.load_fd001_split(split)
        elif dataset == "FD002":
            loaded = dl.load_fd002_split(split)
        elif dataset == "FD003":
            loaded = dl.load_fd003_split(split)
        else:
            raise ValueError(f"Unsupported C-MAPSS dataset: {dataset}")
    except (OSError, ValueError) as exc:
        LOGGER.warning("Could not load %s %s engine observations: %s", dataset, split, exc)
        return pd.DataFrame()
    return loaded if isinstance(loaded, pd.DataFrame) else pd.DataFrame()


def _explanation(dataset: str) -> dict[str, Any]:
    if dataset == "FD001":
        loaded = dl.load_rul_explanation()
    elif dataset == "FD002":
        loaded = dl.load_fd002_rul_explanation()
    elif dataset == "FD003":
        loaded = dl.load_fd003_rul_explanation()
    else:
        raise ValueError(f"Unsupported C-MAPSS dataset: {dataset}")
    return loaded or {}


def _local_explanations(dataset: str) -> list[dict[str, Any]]:
    return _explanation(dataset).get("local_explanations", []) or []


def _unit_keys(mapping: Any) -> list[str]:
    if not isinstance(mapping, dict):
        return []
    return sorted((str(key) for key in mapping), key=lambda value: int(value))


def _unique_units(values: list[Any]) -> list[str]:
    cleaned = {str(value) for value in values if value is not None}
    return sorted(cleaned, key=lambda value: int(value))


def engine_options(dataset: str, view: str) -> list[str]:
    """Return engine IDs with matching saved evidence for the selected view."""
    if dataset == "FD001":
        if view == "anomaly":
            card = dl.load_anomaly_model_card() or {}
            attribution_key = (
                "sensor_attributions_val"
                if card.get("sensor_attributions_val")
                else "sensor_attributions_test"
            )
            attributions = card.get(attribution_key, []) or []
            options = _unique_units([item.get("unit_id") for item in attributions])
            if options:
                return options
            summary = card.get("val_flagged_summary", {}) or {}
            options = _unit_keys(summary.get("per_engine"))
        else:
            options = _unique_units([item.get("unit_id") for item in _local_explanations(dataset)])
            if not options:
                card = dl.load_rul_model_card() or {}
                options = _unit_keys(card.get("test_per_engine_errors"))
        return options

    if dataset == "FD002" and view == "anomaly":
        per_engine = _read_csv(dl.REPORTS_DIR / "fd002_anomaly_per_engine.csv")
        if "unit_id" in per_engine:
            return _unique_units(per_engine["unit_id"].tolist())
        card = dl.load_fd002_anomaly_model_card() or {}
        return _unit_keys(card.get("per_engine_validation_anomaly_rate"))

    if dataset == "FD002":
        per_engine = _read_csv(dl.REPORTS_DIR / "fd002_official_test_per_engine.csv")
    elif dataset == "FD003" and view == "anomaly":
        loaded = dl.load_fd003_anomaly_per_engine()
        per_engine = loaded if isinstance(loaded, pd.DataFrame) else pd.DataFrame()
    elif dataset == "FD003":
        per_engine = _read_csv(dl.REPORTS_DIR / "fd003_rul_official_test_per_engine.csv")
    else:
        raise ValueError(f"Unsupported C-MAPSS dataset: {dataset}")
    if view == "anomaly" and dataset == "FD003":
        if "unit_id" in per_engine:
            return _unique_units(per_engine["unit_id"].tolist())
        return []
    if "unit_id" in per_engine:
        return _unique_units(per_engine["unit_id"].tolist())
    frame = _frame(dataset, "test")
    if "unit_id" in frame:
        return _unique_units(frame["unit_id"].tolist())
    return []


def _numeric(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


@st.cache_data(ttl=300, show_spinner=False)
def _column_statistics(
    frame: pd.DataFrame, columns: tuple[str, ...]
) -> dict[str, dict[str, float | None]]:
    """Cache averages and training ranges derived from saved sensor rows."""
    statistics: dict[str, dict[str, float | None]] = {}
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            statistics[column] = {
                "average": None,
                "p5": None,
                "p95": None,
                "min": None,
                "max": None,
            }
            continue
        statistics[column] = {
            "average": _numeric(values.mean()),
            "p5": _numeric(values.quantile(0.05)),
            "p95": _numeric(values.quantile(0.95)),
            "min": _numeric(values.min()),
            "max": _numeric(values.max()),
        }
    return statistics


def _engine_frame(frame: pd.DataFrame, engine_id: str) -> pd.DataFrame:
    if "unit_id" not in frame or "cycle" not in frame:
        return pd.DataFrame()
    units = frame["unit_id"].astype(str)
    selected = frame.loc[units == engine_id].copy()
    if selected.empty:
        return selected
    return selected.sort_values("cycle").reset_index(drop=True)


def _sensor_column(frame: pd.DataFrame, feature: str) -> str | None:
    match = _SENSOR_FEATURE.search(feature)
    if match is None:
        return None
    number = int(match.group(1))
    for column in frame.columns:
        column_match = _SENSOR_FEATURE.fullmatch(str(column))
        if column_match and int(column_match.group(1)) == number:
            return str(column)
    return None


def _drivers(
    dataset: str,
    selected: pd.DataFrame,
    baseline: pd.DataFrame,
    training: pd.DataFrame | None = None,
) -> list[SensorDriver]:
    explanation = _explanation(dataset)
    importance = explanation.get("global_importance", []) or []
    results: list[SensorDriver] = []
    used_columns: set[str] = set()
    ranked_importance = sorted(
        importance,
        key=lambda item: _numeric(item.get("mean_abs_shap")) or 0.0,
        reverse=True,
    )
    sensor_columns = tuple(
        dict.fromkeys(
            column
            for item in ranked_importance
            if (column := _sensor_column(selected, str(item.get("feature", "")))) is not None
        )
    )
    selected_statistics = _column_statistics(selected, sensor_columns)
    training_statistics = _column_statistics(
        training if training is not None else baseline, sensor_columns
    )
    baseline_statistics = _column_statistics(baseline, sensor_columns)
    importance_total = sum(
        max(0.0, value)
        for item in importance
        if (value := _numeric(item.get("mean_abs_shap"))) is not None
    )
    for item in ranked_importance:
        feature = str(item.get("feature", ""))
        column = _sensor_column(selected, feature)
        if column is None or column in used_columns:
            continue
        used_columns.add(column)
        selected_avg = selected_statistics.get(column, {}).get("average")
        baseline_stats = baseline_statistics.get(column, {})
        training_stats = training_statistics.get(column, {})
        baseline_avg = baseline_stats.get("average")
        training_low = training_stats.get("p5")
        training_high = training_stats.get("p95")
        range_label = "Training p5–p95"
        if training_low is None or training_high is None or training_high <= training_low:
            training_low = training_stats.get("min")
            training_high = training_stats.get("max")
            range_label = "Training min–max"
        item_importance = _numeric(item.get("mean_abs_shap")) or 0.0
        share_percent = (
            max(0.0, item_importance) / importance_total * 100.0 if importance_total > 0 else None
        )
        number = int(_SENSOR_FEATURE.fullmatch(column).group(1))  # type: ignore[union-attr]
        results.append(
            SensorDriver(
                channel=f"Sensor {number:02d}",
                column=column,
                feature=feature,
                importance=item_importance,
                selected_average=selected_avg,
                baseline_average=baseline_avg,
                share_percent=share_percent,
                training_low=training_low,
                training_high=training_high,
                range_label=range_label,
            )
        )
        if len(results) == 5:
            break
    return results


def _matching_record(records: list[dict[str, Any]], engine_id: str) -> dict[str, Any] | None:
    return next(
        (record for record in records if str(record.get("unit_id")) == engine_id),
        None,
    )


def _anomaly_records(
    dataset: str,
    view: str,
    engine_id: str,
    split_label: str,
) -> tuple[list[int], float | None, int | None, int | None, float | None]:
    if dataset == "FD001":
        card = dl.load_anomaly_model_card() or {}
        use_validation = split_label == "train"
        summary_key = "val_flagged_summary" if use_validation else "test_flagged_summary"
        summary = card.get(summary_key, {}) or {}
        per_engine = summary.get("per_engine", {}) or {}
        rate = _numeric(per_engine.get(engine_id))
        attribution_key = (
            "sensor_attributions_val" if use_validation else "sensor_attributions_test"
        )
        records = card.get(attribution_key, []) or []
        matching = [item for item in records if str(item.get("unit_id")) == engine_id]
        cycles = sorted({int(item["cycle"]) for item in matching if item.get("cycle") is not None})
        threshold = _numeric(card.get("default_threshold"))
        return cycles, rate, None, None, threshold

    if dataset == "FD002":
        card = dl.load_fd002_anomaly_model_card() or {}
        per_engine = _read_csv(dl.REPORTS_DIR / "fd002_anomaly_per_engine.csv")
    elif dataset == "FD003":
        card = dl.load_fd003_anomaly_model_card() or {}
        loaded = dl.load_fd003_anomaly_per_engine()
        per_engine = loaded if isinstance(loaded, pd.DataFrame) else pd.DataFrame()
    else:
        raise ValueError(f"Unsupported C-MAPSS dataset: {dataset}")
    if per_engine.empty or "unit_id" not in per_engine:
        threshold = card.get("threshold", card.get("default_threshold"))
        return [], None, None, None, _numeric(threshold)
    rows = per_engine.loc[per_engine["unit_id"].astype(str) == engine_id]
    if rows.empty:
        return [], None, None, None, _numeric(card.get("threshold", card.get("default_threshold")))
    row = rows.iloc[0]
    return (
        [],
        _numeric(row.get("anomaly_rate", row.get("candidate_rate"))),
        int(row["n_flagged"])
        if pd.notna(row.get("n_flagged"))
        else int(row["n_candidates"])
        if pd.notna(row.get("n_candidates"))
        else None,
        int(row["n_cycles"]) if pd.notna(row.get("n_cycles")) else None,
        _numeric(card.get("threshold", card.get("default_threshold"))),
    )


def _rul_series(
    dataset: str,
    split: str,
    frame: pd.DataFrame,
    official: pd.Series | None,
    local: dict[str, Any] | None,
) -> tuple[list[int], list[float]]:
    if frame.empty or "cycle" not in frame:
        return [], []
    cycles = pd.to_numeric(frame["cycle"], errors="coerce")
    if "rul" in frame:
        remaining = pd.to_numeric(frame["rul"], errors="coerce")
    elif dataset == "FD001" and split == "train":
        max_cycle = cycles.max()
        remaining = max_cycle - cycles
    elif dataset in {"FD002", "FD003"} and split == "test" and official is not None:
        remaining = float(official["true_rul"]) + float(official["final_cycle"]) - cycles
    elif local is not None and _numeric(local.get("prediction")) is not None:
        return [int(local["cycle"])], [float(local["prediction"])]
    else:
        return [], []
    valid = cycles.notna() & remaining.notna()
    return (
        cycles.loc[valid].astype(int).tolist(),
        remaining.loc[valid].astype(float).tolist(),
    )


def build_engine_evidence(dataset: str, engine_id: str | None, view: str) -> EngineEvidence:
    """Load saved observations and report-backed model evidence for an engine."""
    normalized_dataset = dataset.upper()
    if normalized_dataset not in {"FD001", "FD002", "FD003"}:
        raise ValueError(f"Unsupported C-MAPSS dataset: {dataset}")
    empty = pd.DataFrame()
    if not engine_id:
        return EngineEvidence(
            normalized_dataset,
            None,
            "unavailable",
            empty,
            empty,
            [],
            [],
            [],
            None,
            None,
            None,
            None,
            [],
            None,
            None,
            None,
            None,
            "Engine data unavailable",
            "—",
            "No engine selected",
            "Select an engine with saved observations to view its evidence.",
            None,
        )

    train = _frame(normalized_dataset, "train")
    test = _frame(normalized_dataset, "test")
    local_record = _matching_record(_local_explanations(normalized_dataset), engine_id)

    if normalized_dataset == "FD001":
        if view == "anomaly" or local_record is not None:
            split_label, source = "train", train
        else:
            split_label, source = "test", test
    elif normalized_dataset == "FD002" and view == "anomaly":
        split_label, source = "train", train
    elif normalized_dataset == "FD002":
        split_label, source = "test", test
    elif normalized_dataset == "FD003" and view == "anomaly":
        split_label, source = "train", train
    elif normalized_dataset == "FD003":
        split_label, source = "test", test

    selected = _engine_frame(source, engine_id)
    if selected.empty:
        alternative_label, alternative = (
            ("test", test) if split_label == "train" else ("train", train)
        )
        selected = _engine_frame(alternative, engine_id)
        if not selected.empty:
            split_label, source = alternative_label, alternative
    if selected.empty:
        return EngineEvidence(
            normalized_dataset,
            engine_id,
            split_label,
            empty,
            empty,
            [],
            [],
            [],
            None,
            None,
            None,
            None,
            [],
            None,
            None,
            None,
            None,
            "Engine observations unavailable",
            "—",
            "No saved trajectory",
            "The selected unit has no matching cycle-level rows in saved data.",
            None,
        )

    baseline = train
    if split_label == "train" and "unit_id" in baseline:
        baseline = baseline.loc[baseline["unit_id"].astype(str) != engine_id]
    if baseline.empty:
        baseline = train

    if normalized_dataset in {"FD002", "FD003"} and view != "anomaly":
        path = (
            dl.REPORTS_DIR / "fd002_official_test_per_engine.csv"
            if normalized_dataset == "FD002"
            else dl.REPORTS_DIR / "fd003_rul_official_test_per_engine.csv"
        )
        official_data = _read_csv(path)
        official_rows = (
            official_data.loc[official_data["unit_id"].astype(str) == engine_id]
            if "unit_id" in official_data
            else pd.DataFrame()
        )
        official = official_rows.iloc[0] if not official_rows.empty else None
    else:
        official = None

    prediction = _numeric(official.get("predicted_rul")) if official is not None else None
    observed_rul = _numeric(official.get("true_rul")) if official is not None else None
    if local_record is not None and normalized_dataset != "FD003":
        local_prediction = _numeric(local_record.get("prediction"))
        if local_prediction is not None:
            prediction = local_prediction
    current_cycle = (
        int(official["final_cycle"])
        if official is not None and pd.notna(official.get("final_cycle"))
        else None
    )
    if current_cycle is None and local_record is not None and normalized_dataset != "FD003":
        raw_cycle = _numeric(local_record.get("cycle"))
        current_cycle = int(raw_cycle) if raw_cycle is not None else None
    if current_cycle is None:
        current_cycle = int(pd.to_numeric(selected["cycle"], errors="coerce").max())

    if observed_rul is None:
        row = selected.loc[pd.to_numeric(selected["cycle"], errors="coerce") == current_cycle]
        if not row.empty and "rul" in row:
            observed_rul = _numeric(row.iloc[-1]["rul"])
        elif normalized_dataset == "FD001" and split_label == "train":
            observed_rul = float(selected["cycle"].max() - current_cycle)
    if observed_rul is None and normalized_dataset == "FD001" and split_label == "train":
        observed_rul = float(selected["cycle"].max() - current_cycle)

    rul_cycles, rul_values = _rul_series(
        normalized_dataset, split_label, selected, official, local_record
    )
    max_cycle_value = _numeric(pd.to_numeric(selected["cycle"], errors="coerce").max())
    max_cycle = int(max_cycle_value) if max_cycle_value is not None else None
    drivers = _drivers(normalized_dataset, selected, baseline, train)
    cycles, anomaly_rate, anomaly_count, anomaly_total, threshold = _anomaly_records(
        normalized_dataset, view, engine_id, split_label
    )

    if view == "anomaly":
        hero_label = "Validation candidate rate"
        hero_value = (
            ui.fmt_pct(anomaly_rate * 100, 2) if anomaly_rate is not None else "Unavailable"
        )
        hero_status = (
            "Saved candidates present"
            if anomaly_rate is not None and anomaly_rate > 0
            else "No saved candidate rate"
            if anomaly_rate is None
            else "No candidates recorded"
        )
        if anomaly_count is not None and anomaly_total is not None:
            hero_value = f"{anomaly_count:,} / {anomaly_total:,}"
        hero_detail = "Saved anomaly candidates are review signals, not confirmed faults."
        progress = anomaly_rate
        progress_label = "Saved anomaly candidate rate"
    elif prediction is not None:
        hero_label = "Saved RUL estimate"
        hero_value = f"{ui.fmt_num(prediction, 1)} cycles"
        hero_status = (
            "Official test prediction" if official is not None else "Saved validation sample"
        )
        hero_detail = f"{normalized_dataset} · Engine {engine_id} · Cycle {current_cycle:,}"
        total_horizon = current_cycle + prediction if current_cycle is not None else None
        progress = (
            current_cycle / total_horizon
            if current_cycle is not None and total_horizon is not None and total_horizon > 0
            else None
        )
        progress_label = "Elapsed progress"
    else:
        if normalized_dataset == "FD001":
            rul_card = dl.load_rul_model_card() or {}
            metric_value = (rul_card.get("test_metrics", {}) or {}).get("mae")
        elif normalized_dataset == "FD002":
            rul_card = dl.load_fd002_official_test_eval() or {}
            metric_value = rul_card.get("mae")
        else:
            rul_card = dl.load_fd003_official_test_eval() or {}
            metric_value = (rul_card.get("selected_model_metrics", {}) or {}).get("mae")
        hero_label = "Fleet test MAE"
        hero_value = (
            f"{ui.fmt_num(metric_value, 2)} cycles" if metric_value is not None else "Unavailable"
        )
        hero_status = "Fleet-level metric · not an engine prediction"
        hero_detail = f"{normalized_dataset} · saved held-out test summary"
        progress = None
        progress_label = None

    return EngineEvidence(
        normalized_dataset,
        engine_id,
        split_label,
        selected,
        baseline,
        drivers,
        rul_cycles,
        rul_values,
        prediction,
        observed_rul,
        current_cycle,
        max_cycle,
        cycles,
        anomaly_rate,
        anomaly_count,
        anomaly_total,
        threshold,
        hero_label,
        hero_value,
        hero_status,
        hero_detail,
        progress,
        progress_label,
    )


def _number_text(value: float | None, digits: int = 3) -> str:
    if value is None or not pd.notna(value):
        return "—"
    if abs(value) < 0.0005:
        value = 0.0
    return f"{value:,.{digits}f}"


def _driver_card_markup(driver: SensorDriver, rank: int) -> str:
    accent = "#F26D5B" if rank == 1 else "#F5B041" if rank == 2 else "#4D9BFF"
    baseline_text = _number_text(driver.baseline_average)
    selected_text = _number_text(driver.selected_average)
    low_text = _number_text(driver.training_low)
    high_text = _number_text(driver.training_high)
    share = driver.share_percent
    share_text = f"{share:.1f}%" if share is not None and pd.notna(share) else "—"
    baseline_position = selected_position = 0.0
    if (
        driver.training_low is not None
        and driver.training_high is not None
        and driver.training_high > driver.training_low
    ):
        width = driver.training_high - driver.training_low
        if driver.baseline_average is not None:
            baseline_position = min(
                100.0,
                max(0.0, (driver.baseline_average - driver.training_low) / width * 100),
            )
        if driver.selected_average is not None:
            selected_position = min(
                100.0,
                max(0.0, (driver.selected_average - driver.training_low) / width * 100),
            )
    delta = (
        driver.selected_average - driver.baseline_average
        if driver.selected_average is not None and driver.baseline_average is not None
        else None
    )
    delta_text = "—" if delta is None else f"{(0.0 if abs(delta) < 0.0005 else delta):+,.3f}"
    eyebrow = f"DRIVER #{rank} · {driver.channel.upper()}"
    selected_width = (
        f"{selected_position:.2f}%"
        if driver.selected_average is not None and driver.training_low is not None
        else "0%"
    )
    baseline_width = (
        f"{baseline_position:.2f}%"
        if driver.baseline_average is not None and driver.training_low is not None
        else "0%"
    )
    return dedent(
        f"""
        <article class="ac-row2-card ac-driver-card" style="--driver-accent:{accent}">
          <div class="ac-row2-eyebrow">
            <div class="ac-driver-title">
              <strong>{escape(eyebrow)}</strong>
              <span title="{escape(driver.feature)}">{escape(driver.feature)}</span>
            </div>
            <span class="ac-shap-pill">SHAP {escape(share_text)}</span>
          </div>
          <div class="ac-bullet-row">
            <div class="ac-bullet-label"><span>Baseline</span><b>{escape(baseline_text)}</b></div>
            <div class="ac-bullet-track" role="img"
              aria-label="Baseline average {escape(baseline_text)} in training range">
              <i class="ac-bullet-fill baseline" style="width:{baseline_width}"></i>
            </div>
          </div>
          <div class="ac-bullet-row">
            <div class="ac-bullet-label"><span>Selected</span><b>{escape(selected_text)}</b></div>
            <div class="ac-bullet-track" role="img"
              aria-label="Selected average {escape(selected_text)} in training range">
              <i class="ac-bullet-fill selected" style="width:{selected_width}"></i>
              <i class="ac-bullet-marker" style="left:{baseline_position:.2f}%"></i>
            </div>
          </div>
          <div class="ac-driver-footer">
            <span>{escape(driver.range_label)}: {escape(low_text)}–{escape(high_text)}</span>
            <b>{escape(delta_text)}</b>
          </div>
        </article>
        """
    ).strip()


def _row2_markup(evidence: EngineEvidence) -> str:
    elapsed = evidence.current_cycle
    predicted = evidence.prediction
    observed = evidence.observed_rul
    elapsed_text = "—" if elapsed is None else f"{elapsed:,} cycles"
    predicted_text = "—" if predicted is None else f"{predicted:,.1f} cycles"
    observed_text = "—" if observed is None else f"{observed:,.1f} cycles"
    progress = (
        min(1.0, max(0.0, evidence.progress))
        if evidence.progress is not None
        and evidence.progress_label == "Elapsed progress"
        and pd.notna(evidence.progress)
        else 0.0
    )
    arc_length = 50 * 3.141592653589793
    arc_progress = arc_length * progress
    share_text = f"{progress * 100:.1f}%" if evidence.progress_label == "Elapsed progress" else "—"
    delta = predicted - observed if predicted is not None and observed is not None else None
    delta_text = "—" if delta is None else f"Δ observed {delta:+.1f} cycles"
    status = evidence.hero_status if predicted is not None else "Saved RUL unavailable"
    heading = "SAVED RUL ESTIMATE" if predicted is not None else escape(evidence.hero_label.upper())
    hero = dedent(
        f"""
        <article class="ac-row2-card ac-rul-card">
          <div class="ac-row2-eyebrow"><strong>{heading}</strong></div>
          <div class="ac-rul-content">
            <svg class="ac-rul-gauge" viewBox="0 0 120 70" role="img"
              aria-label="Elapsed life {escape(share_text)}">
              <path class="ac-rul-track" d="M 10 62 A 50 50 0 0 1 110 62"></path>
              <path class="ac-rul-arc" d="M 10 62 A 50 50 0 0 1 110 62"
                stroke-dasharray="{arc_progress:.2f} {arc_length:.2f}"></path>
              <text x="60" y="58" text-anchor="middle">{escape(share_text)}</text>
            </svg>
            <div class="ac-rul-primary">
              <b>{escape(predicted_text)}</b>
              <span class="ac-status-pill">{escape(status)}</span>
              <small>{escape(delta_text)}</small>
            </div>
          </div>
          <div class="ac-rul-footer">
            <div><span>Elapsed</span><b>{escape(elapsed_text)}</b></div>
            <div><span>Predicted</span><b>{escape(predicted_text)}</b></div>
            <div><span>Observed</span><b>{escape(observed_text)}</b></div>
          </div>
        </article>
        """
    ).strip()
    drivers = [
        _driver_card_markup(driver, rank) for rank, driver in enumerate(evidence.drivers[:3], 1)
    ]
    while len(drivers) < 3:
        drivers.append(
            '<article class="ac-row2-card ac-driver-card ac-driver-empty">'
            '<div class="ac-row2-eyebrow"><strong>SAVED DRIVER UNAVAILABLE</strong></div>'
            "<span>No saved SHAP driver</span></article>"
        )
    return (
        '<div class="ac-row2-grid" aria-label="Saved RUL and top saved model drivers">'
        + hero
        + "".join(drivers)
        + "</div>"
    )


def _render_driver_card(driver: SensorDriver, rank: int, evidence: EngineEvidence) -> None:
    ui.AeroSensorDriverCard(
        channel=driver.channel,
        feature=driver.feature,
        importance=driver.importance,
        baseline_average=driver.baseline_average,
        selected_average=driver.selected_average,
        normalized=evidence.dataset == "FD002",
        rank=rank,
        share_percent=driver.share_percent,
        training_low=driver.training_low,
        training_high=driver.training_high,
        range_label=driver.range_label,
    )


def _render_remaining_drivers(evidence: EngineEvidence) -> None:
    if len(evidence.drivers) <= 3:
        return
    with st.expander("Show more saved drivers", expanded=False):
        columns = st.columns(3)
        for rank, (column, driver) in enumerate(
            zip(columns, evidence.drivers[3:], strict=False), start=4
        ):
            with column:
                _render_driver_card(driver, rank, evidence)


def _row3_summary_markup(evidence: EngineEvidence) -> str:
    elapsed = evidence.current_cycle
    observed = evidence.observed_rul
    predicted = evidence.prediction
    observed_end = elapsed + observed if elapsed is not None and observed is not None else None
    model_delta = predicted - observed if predicted is not None and observed is not None else None
    values = (
        ("Elapsed", "—" if elapsed is None else f"{elapsed:,} cycles"),
        ("Predicted RUL", "—" if predicted is None else f"{predicted:,.1f} cycles"),
        ("Observed EoL", "—" if observed_end is None else f"{observed_end:,.0f} cycles"),
        ("Model Δ", "—" if model_delta is None else f"{model_delta:+,.1f} cycles"),
    )
    cells = "".join(
        f"<div><span>{escape(label)}</span><b>{escape(value)}</b></div>" for label, value in values
    )
    return f'<div class="ac-horizon-summary">{cells}</div>'


def _render_cockpit_grid(evidence: EngineEvidence) -> None:
    with st.container(key="ac-row3-grid"):
        left, center, right = st.columns(3, gap="small")
        with left, st.container(key="ac-row3-left", border=True):
            st.markdown(
                '<div class="ac-row3-title ac-horizon-title">PREDICTED RUL HORIZON</div>'
                '<div class="ac-inline-legend ac-horizon-legend">'
                '<span><i class="elapsed"></i>Elapsed</span>'
                '<span><i class="predicted"></i>Predicted RUL</span>'
                + (
                    '<span class="ac-legend-separator">│</span>'
                    '<span><i class="observed"></i>Observed EoL</span>'
                    if evidence.observed_rul is not None
                    else ""
                )
                + "</div>",
                unsafe_allow_html=True,
            )
            if evidence.prediction is not None and evidence.current_cycle is not None:
                charts.render(
                    charts.rul_horizon_chart(
                        evidence.current_cycle,
                        evidence.prediction,
                        evidence.observed_rul,
                        max_cycle=evidence.max_observed_cycle,
                        height=112,
                    ),
                    display_modebar=False,
                )
            else:
                ui.AeroEmptyState("No saved per-engine RUL estimate.")
            st.markdown(_row3_summary_markup(evidence), unsafe_allow_html=True)
            st.markdown(
                '<div class="ac-row3-footer">Saved engine-level horizon and model evidence.</div>',
                unsafe_allow_html=True,
            )
        with center, st.container(key="ac-row3-center", border=True):
            st.markdown(
                '<div class="ac-row3-title">TURBOFAN CUTAWAY</div>',
                unsafe_allow_html=True,
            )
            channels = [driver.channel for driver in evidence.drivers[:3]]
            driver_accents = ("#F26D5B", "#F5B041", "#4D9BFF")
            channel_pills = "".join(
                f'<span style="--driver-accent:{driver_accents[index]}">'
                f"<i></i>{escape(channel)}</span>"
                for index, channel in enumerate(channels)
            )
            st.markdown(
                f'<div class="ac-channel-legend">{channel_pills}</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="ac-row3-cutaway"):
                ui.AeroTurbofanCutaway(channels)
            st.markdown(
                '<div class="ac-row3-footer">C-MAPSS reference cutaway · not live CAD.</div>',
                unsafe_allow_html=True,
            )
        with right, st.container(key="ac-row3-right", border=True):
            flagged_legend = (
                '<span><i class="flagged"></i>Flagged</span>' if evidence.anomaly_cycles else ""
            )
            st.markdown(
                '<div class="ac-row3-heading"><div class="ac-row3-title ac-sensor-title">'
                "SENSOR TRAJECTORIES</div>"
                '<div class="ac-inline-legend"><span><i class="selected"></i>Selected</span>'
                '<span class="ac-legend-separator">—</span>'
                '<span><i class="baseline"></i>Baseline avg</span>'
                f"{flagged_legend}</div></div>",
                unsafe_allow_html=True,
            )
            if evidence.frame.empty or not evidence.drivers:
                ui.AeroEmptyState("Saved sensor trajectories are unavailable.")
            else:
                with st.container(key="ac-row3-sensor-chart"):
                    charts.render(
                        charts.sensor_trajectory_stack(
                            evidence.frame,
                            evidence.baseline,
                            [driver.column for driver in evidence.drivers[:3]],
                            evidence.anomaly_cycles,
                            height=300,
                        ),
                        display_modebar=False,
                    )
            if evidence.anomaly_cycles:
                footer = "Saved anomaly-attribution cycles are marked."
            elif evidence.dataset == "FD002":
                footer = "No saved FD002 cycle-level anomaly scores."
            elif evidence.dataset == "FD003":
                footer = "No saved FD003 cycle-level anomaly scores."
            else:
                footer = "No saved cycle-level anomaly attribution."
            st.markdown(
                f'<div class="ac-row3-footer">{escape(footer)}</div>',
                unsafe_allow_html=True,
            )


def _render_rul_history(evidence: EngineEvidence) -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="aero-panel-title">SAVED RUL HISTORY BY CYCLE</div>',
            unsafe_allow_html=True,
        )
        if not evidence.rul_cycles:
            ui.AeroEmptyState("No saved per-cycle RUL labels for this engine and split.")
            return
        charts.render(
            charts.degradation_state_chart(
                evidence.rul_cycles,
                evidence.rul_values,
                height=220,
            )
        )
        st.caption("Saved/derived RUL; no configured state thresholds.")


def render_engine_cockpit(evidence: EngineEvidence) -> None:
    """Render the triage strip and three-column digital-twin cockpit."""
    if evidence.engine_id is None:
        ui.AeroEmptyState("No saved engine evidence is available for this dataset.")
        return

    st.markdown(_row2_markup(evidence), unsafe_allow_html=True)
    _render_cockpit_grid(evidence)
    _render_rul_history(evidence)
    _render_remaining_drivers(evidence)
