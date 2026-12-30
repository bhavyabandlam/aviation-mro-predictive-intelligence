"""FD003 train-only IsolationForest baseline using a declared early-life window."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit

from aviation_mro.features.fd003_features import add_fd003_features
from aviation_mro.ingestion.fd003 import load_fd003_table
from aviation_mro.preprocessing.fd003_preprocessing import (
    FD003Preprocessor,
    fit_fd003_preprocessor,
)
from aviation_mro.validation.fd003 import sha256_file, validate_fd003_table

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd003"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
SEED = 42
CONTAMINATION = 0.05
EARLY_LIFE_FRACTION = 0.20
ARTIFACT_NAME = "fd003_anomaly_v1.joblib"
MODEL_CARD_NAME = "model_card_fd003_anomaly.json"
PER_ENGINE_NAME = "fd003_anomaly_per_engine.csv"
VALIDATION_CANDIDATES_NAME = "fd003_anomaly_validation_candidates.csv"


@dataclass
class FD003AnomalyArtifacts:
    training_sha256: str
    seed: int
    contamination: float
    early_life_fraction: float
    train_engine_ids: list[int]
    validation_engine_ids: list[int]
    preprocessor: FD003Preprocessor
    model: IsolationForest
    threshold: float
    feature_names: list[str]
    n_early_training_rows: int
    n_validation_rows: int


def _early_life_rows(train: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("early-life fraction must be in (0, 1]")
    ordered = train.sort_values(["unit_id", "cycle"]).copy()
    counts = ordered.groupby("unit_id")["cycle"].transform("size")
    positions = ordered.groupby("unit_id", sort=False).cumcount()
    limits = np.maximum(1, np.ceil(counts.to_numpy(dtype=float) * fraction).astype(int))
    return pd.DataFrame(ordered.loc[positions.to_numpy() < limits].copy())


def _candidate_sensor_context(
    training_early: pd.DataFrame,
    validation: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    preprocessor: FD003Preprocessor,
) -> dict[str, Any]:
    flagged = np.asarray(scores <= threshold)
    if not flagged.any():
        return {
            "n_validation_candidates": 0,
            "top_features": [],
            "top_sensors": [],
            "interpretation": "No validation candidates; feature context is unavailable.",
        }
    train_scaled = preprocessor.transform(training_early)
    val_scaled = preprocessor.transform(validation)
    selected_rows = val_scaled[flagged]
    standardized = np.abs(selected_rows - np.mean(train_scaled, axis=0))
    top_features: dict[str, int] = {}
    top_sensors: dict[str, int] = {}
    feature_names = preprocessor.feature_names
    for row in standardized:
        top_indices = np.argsort(row)[-3:]
        for index in top_indices:
            feature = feature_names[int(index)]
            top_features[feature] = top_features.get(feature, 0) + 1
            if feature == "engine_age":
                continue
            sensor = feature.split("_", maxsplit=2)
            sensor_name = "_".join(sensor[:2])
            top_sensors[sensor_name] = top_sensors.get(sensor_name, 0) + 1
    return {
        "n_validation_candidates": int(flagged.sum()),
        "top_features": [
            {"feature": name, "count": count}
            for name, count in sorted(top_features.items(), key=lambda item: item[1], reverse=True)[
                :10
            ]
        ],
        "top_sensors": [
            {"sensor": name, "count": count}
            for name, count in sorted(top_sensors.items(), key=lambda item: item[1], reverse=True)[
                :10
            ]
        ],
        "interpretation": (
            "Descriptive robust-scaled feature deviations among flagged validation observations; "
            "not feature importance, causal attribution, or a confirmed failure label."
        ),
    }


def run_fd003_anomaly(
    raw_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    *,
    seed: int = SEED,
    contamination: float = CONTAMINATION,
    early_life_fraction: float = EARLY_LIFE_FRACTION,
) -> FD003AnomalyArtifacts:
    """Fit on the first 20% of train-engine cycles; score engine-disjoint train validation."""
    if not 0.0 < contamination < 0.5:
        raise ValueError("contamination must be in (0, 0.5)")
    raw_root = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    model_root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    report_root = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    model_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)

    train = load_fd003_table(raw_root, "train_FD003.txt")
    validate_fd003_table(train, "FD003 anomaly training")
    train = add_fd003_features(train)
    groups = train["unit_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_indices, validation_indices = next(splitter.split(train, groups=groups))
    fit_engines = train.iloc[train_indices].sort_values(["unit_id", "cycle"])
    validation = train.iloc[validation_indices].sort_values(["unit_id", "cycle"])
    fit_ids = sorted(int(value) for value in fit_engines["unit_id"].unique())
    validation_ids = sorted(int(value) for value in validation["unit_id"].unique())
    if not set(fit_ids).isdisjoint(validation_ids):
        raise RuntimeError("FD003 anomaly train/validation engines overlap")

    training_early = _early_life_rows(fit_engines, early_life_fraction)
    preprocessor = fit_fd003_preprocessor(
        training_early,
        include_sensor_10=True,
        scaling="robust",
    )
    x_train = preprocessor.transform(training_early)
    x_validation = preprocessor.transform(validation)
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x_train)
    train_scores = np.asarray(model.decision_function(x_train), dtype=float)
    validation_scores = np.asarray(model.decision_function(x_validation), dtype=float)
    threshold = float(np.quantile(train_scores, contamination))
    train_candidates = train_scores <= threshold
    validation_candidates = validation_scores <= threshold

    validation_output = validation[["unit_id", "cycle"]].copy()
    validation_output["decision_score"] = validation_scores
    validation_output["threshold"] = threshold
    validation_output["anomaly_candidate"] = validation_candidates
    validation_output = validation_output.loc[validation_candidates]
    validation_output.to_csv(report_root / VALIDATION_CANDIDATES_NAME, index=False)

    per_engine = validation_output.groupby("unit_id").size().rename("n_candidates")
    total_cycles = validation.groupby("unit_id").size().rename("n_cycles")
    per_engine_report = pd.concat([total_cycles, per_engine], axis=1).fillna(0)
    per_engine_report["n_candidates"] = per_engine_report["n_candidates"].astype(int)
    per_engine_report["candidate_rate"] = (
        per_engine_report["n_candidates"] / per_engine_report["n_cycles"]
    )
    per_engine_report.reset_index().to_csv(report_root / PER_ENGINE_NAME, index=False)

    context = _candidate_sensor_context(
        training_early,
        validation,
        validation_scores,
        threshold,
        preprocessor,
    )
    artifact = FD003AnomalyArtifacts(
        training_sha256=sha256_file(raw_root / "train_FD003.txt"),
        seed=seed,
        contamination=contamination,
        early_life_fraction=early_life_fraction,
        train_engine_ids=fit_ids,
        validation_engine_ids=validation_ids,
        preprocessor=preprocessor,
        model=model,
        threshold=threshold,
        feature_names=preprocessor.feature_names,
        n_early_training_rows=int(len(training_early)),
        n_validation_rows=int(len(validation)),
    )
    joblib.dump(artifact, model_root / ARTIFACT_NAME)

    model_card = {
        "dataset": "NASA C-MAPSS FD003 training split only",
        "algorithm": "IsolationForest",
        "seed": seed,
        "contamination_assumption": contamination,
        "threshold": threshold,
        "threshold_method": "training early-life decision-score lower quantile",
        "early_life_window": {
            "fraction": early_life_fraction,
            "definition": (
                f"First ceil({early_life_fraction:.0%} of each training engine's observed cycles), "
                "at least one row; treated as an explicit healthy early-life assumption, "
                "not ground truth."
            ),
            "n_rows": artifact.n_early_training_rows,
        },
        "training_sha256": artifact.training_sha256,
        "train_engine_ids": fit_ids,
        "validation_engine_ids": validation_ids,
        "engine_disjoint": True,
        "official_test_or_rul_loaded": False,
        "selected_sensors": preprocessor.selected_sensors,
        "dropped_constant_sensors": preprocessor.dropped_constant_sensors,
        "feature_names": artifact.feature_names,
        "validation_rows": int(len(validation)),
        "training_early_candidates": int(train_candidates.sum()),
        "training_early_candidate_rate": float(train_candidates.mean()),
        "validation_candidates": int(validation_candidates.sum()),
        "validation_candidate_rate": float(validation_candidates.mean()),
        "candidate_sensor_context": context,
        "limitations": [
            "FD003 has no official anomaly labels; outputs are candidates, not confirmed faults.",
            "No precision, recall, or F1 is claimed.",
            "The first-20%-of-life healthy assumption and contamination are baseline choices.",
            "Sensor context is descriptive and not causal attribution.",
            "The FD003 sensor_16 channel is constant in the source and is dropped by training fit.",
            "NASA C-MAPSS is simulated data and outputs are not airworthiness decisions.",
        ],
        "artifact": ARTIFACT_NAME,
    }
    (report_root / MODEL_CARD_NAME).write_text(
        json.dumps(model_card, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return artifact


def main() -> None:
    run_fd003_anomaly()


if __name__ == "__main__":
    main()
