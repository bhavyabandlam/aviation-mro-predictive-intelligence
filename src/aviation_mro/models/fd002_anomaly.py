"""FD002 Phase 3 CP3: unsupervised anomaly detection (IsolationForest).

Per SRS FR-07 and DEVELOPER_HANDOFF 9.3: IsolationForest baseline with
random_state=42 and contamination=0.05 as the documented baseline
assumption. Preprocessing and the detector are fitted on training-split
engines only (seed 42, 20% validation engines, engine-disjoint split),
causal past-only features are reused from add_sensor_features, and the
official FD002 test set is never loaded or used for threshold/tuning.

Outputs are anomaly CANDIDATES only: FD002 has no official anomaly/fault
labels, so results are never described as confirmed faults and no
precision/recall is claimed.

Artifact dataclass lives in this importable module so saved joblib
artifacts reload cleanly in a fresh process.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from aviation_mro.features.fd002_features import add_sensor_features
from aviation_mro.ingestion.fd002 import load_fd002_table
from aviation_mro.models.fd002_baseline import (
    dataset_fingerprint,
    split_engines,
)
from aviation_mro.preprocessing.fd002_normalization import (
    apply_condition_normalization,
    fit_condition_normalizer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd002"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

SELECTED_ARTIFACT_NAME = "fd002_anomaly_v1.pkl"
CARD_NAME = "model_card_fd002_anomaly.json"
PER_ENGINE_CSV_NAME = "fd002_anomaly_per_engine.csv"
SENSOR_CONTEXT_CSV_NAME = "fd002_anomaly_sensor_context.csv"
REPORT_MD_NAME = "FD002_CP3_REPORT.md"
PLOTS_DIR_NAME = "fd002_cp3_plots"

# Documented CP3 baseline contamination assumption (not tuned).
DEFAULT_CONTAMINATION = 0.05


@dataclass
class FD002AnomalyConfig:
    """CP3 anomaly-detection configuration (approved baseline decisions)."""

    contamination: float = DEFAULT_CONTAMINATION
    seed: int = 42
    val_fraction: float = 0.2


@dataclass
class FD002AnomalyStats:
    """Descriptive anomaly statistics for a split (not performance claims)."""

    n_rows: int
    n_engines: int
    n_anomaly_candidates: int
    anomaly_rate: float  # fraction of rows flagged
    decision_score_min: float
    decision_score_max: float
    decision_score_mean: float
    threshold: float  # scores <= threshold are flagged


@dataclass
class FD002AnomalyArtifacts:
    """Complete CP3 anomaly artifacts (importable-module dataclass)."""

    dataset_fingerprint: dict[str, str]
    config: dict[str, Any]
    feature_names: list[str]
    train_engine_ids: list[int]
    val_engine_ids: list[int]
    imputer: Any
    scaler: Any
    normalizer_bundle: dict[str, Any]
    model: Any  # fitted IsolationForest
    threshold: float
    train_stats: FD002AnomalyStats
    val_stats: FD002AnomalyStats
    per_engine_val_anomaly_rate: dict[int, dict[str, Any]]
    sensor_context: dict[str, Any]
    seed: int
    n_train_rows: int
    n_val_rows: int


def get_anomaly_models(seed: int = 42) -> dict[str, Any]:
    """CP3 anomaly models: IsolationForest baseline only (no XGBoost)."""
    return {
        "IsolationForest": IsolationForest(
            contamination=DEFAULT_CONTAMINATION,
            random_state=seed,
            n_jobs=-1,
        )
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _normalization_config(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": bundle.get("version"),
        "n_clusters": bundle.get("n_clusters"),
        "random_state": bundle.get("random_state"),
        "fit_scope": "training-split engines only (CP1-validated)",
    }


def _engine_disjoint_gate(train_ids: list[int], val_ids: list[int]) -> dict[str, bool]:
    train_set = set(train_ids)
    val_set = set(val_ids)
    return {
        "engine_disjoint_split": train_set.isdisjoint(val_set),
        "train_engines_present": len(train_set) > 0,
        "val_engines_present": len(val_set) > 0,
    }


def _anomaly_stats(
    decision_scores: np.ndarray, threshold: float, n_rows: int, n_engines: int
) -> FD002AnomalyStats:
    flagged = decision_scores <= threshold
    return FD002AnomalyStats(
        n_rows=int(n_rows),
        n_engines=int(n_engines),
        n_anomaly_candidates=int(flagged.sum()),
        anomaly_rate=float(flagged.mean()) if n_rows else 0.0,
        decision_score_min=float(np.min(decision_scores)) if n_rows else float("nan"),
        decision_score_max=float(np.max(decision_scores)) if n_rows else float("nan"),
        decision_score_mean=float(np.mean(decision_scores)) if n_rows else float("nan"),
        threshold=float(threshold),
    )


def _per_engine_anomaly_rate(
    df: pd.DataFrame, decision_scores: np.ndarray, threshold: float
) -> dict[int, dict[str, Any]]:
    flagged = decision_scores <= threshold
    tmp = df[["unit_id"]].copy()
    tmp["flagged"] = flagged
    grouped = tmp.groupby("unit_id")["flagged"].agg(["mean", "sum", "size"])
    result: dict[int, dict[str, Any]] = {}
    for uid, row in grouped.iterrows():
        result[int(str(uid))] = {
            "anomaly_rate": float(row["mean"]),
            "n_flagged": int(row["sum"]),
            "n_cycles": int(row["size"]),
        }
    return result


def _sensor_context(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    val_decision_scores: np.ndarray,
    threshold: float,
    feature_cols: list[str],
    sensors: list[str] | None = None,
) -> dict[str, Any]:
    """Descriptive sensor context among flagged validation observations.

    For each flagged validation row, z-scores are computed against the
    training-split mean/std of each raw sensor (train-only statistics,
    no test involvement). Top-|z| sensors are tallied as descriptive
    context only -- not causal attribution.
    """
    sensors = sensors or [c for c in train_df.columns if c.startswith("sensor_")]
    flagged = val_decision_scores <= threshold
    if not flagged.any():
        return {
            "n_flagged_validation_rows": 0,
            "top_sensors_among_flagged": {},
            "note": "No validation anomaly candidates; sensor context unavailable.",
        }

    train_means = train_df[sensors].mean()
    train_stds = train_df[sensors].std().replace(0.0, np.nan)
    flagged_rows = val_df.loc[flagged, sensors]
    z = (flagged_rows - train_means) / train_stds
    top_counts: dict[str, int] = {}
    for _, row in z.iterrows():
        top3 = row.abs().sort_values(ascending=False).head(3).index.tolist()
        for s in top3:
            top_counts[str(s)] = top_counts.get(str(s), 0) + 1
    top_sensors = dict(sorted(top_counts.items(), key=lambda kv: kv[1], reverse=True)[:10])
    return {
        "n_flagged_validation_rows": int(flagged.sum()),
        "top_sensors_among_flagged": top_sensors,
        "note": (
            "Descriptive sensor context among flagged validation rows "
            "(z-score vs training-split sensor mean/std). Correlation, "
            "not causation; not confirmed faults."
        ),
    }


def _save_plots(
    plots_dir: Path,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    threshold: float,
    per_engine: dict[int, dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(train_scores, bins=40, alpha=0.6, label="train scores")
    ax.hist(val_scores, bins=40, alpha=0.6, label="validation scores")
    ax.axvline(threshold, color="red", linestyle="--", label="threshold")
    ax.set_xlabel("IsolationForest decision score (higher = more normal)")
    ax.set_ylabel("Count")
    ax.set_title("CP3 anomaly decision-score distributions (train vs validation)")
    ax.legend()
    path = plots_dir / "decision_score_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(str(path))

    engine_ids = sorted(per_engine)
    rates = [per_engine[e]["anomaly_rate"] for e in engine_ids]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([str(e) for e in engine_ids], rates)
    ax.set_xlabel("Validation engine (unit_id)")
    ax.set_ylabel("Anomaly candidate rate (fraction of cycles flagged)")
    ax.set_title("CP3 anomaly candidate rate per validation engine")
    path = plots_dir / "per_engine_anomaly_rate.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(str(path))
    return saved


def prepare_fd002_anomaly_data(
    raw_dir: Path, config: FD002AnomalyConfig | None = None
) -> dict[str, Any]:
    """Train table -> engine split -> train-only normalization -> causal
    features -> train-only imputer/scaler. Official test set never loaded."""
    config = config or FD002AnomalyConfig()
    raw_dir = Path(raw_dir)
    train_raw = load_fd002_table(raw_dir, "train_FD002.txt")
    train_ids, val_ids = split_engines(
        train_raw["unit_id"].unique(), config.val_fraction, config.seed
    )
    train_split_raw = train_raw[train_raw["unit_id"].isin(train_ids)]
    val_split_raw = train_raw[train_raw["unit_id"].isin(val_ids)]

    # Normalizer fitted on training-split engines only (approved decision).
    bundle = fit_condition_normalizer(train_split_raw, random_state=config.seed)
    train_norm = apply_condition_normalization(train_split_raw, bundle)
    val_norm = apply_condition_normalization(val_split_raw, bundle)

    train_df = add_sensor_features(train_norm)
    val_df = add_sensor_features(val_norm)
    feature_cols = [
        c
        for c in train_df.columns
        if any(
            c.endswith(suffix)
            for suffix in ("_lag1", "_diff1", "_rollmean5", "_rollstd5", "_slope5")
        )
    ]
    return {
        "train_df": train_df,
        "val_df": val_df,
        "feature_cols": feature_cols,
        "train_engine_ids": train_ids,
        "val_engine_ids": val_ids,
        "normalizer_bundle": bundle,
        "config": config,
    }


def run_fd002_anomaly(
    raw_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    config: FD002AnomalyConfig | None = None,
) -> FD002AnomalyArtifacts:
    """Train IsolationForest on train engines only; score train + val.

    Saves fd002_anomaly_v1.pkl and model_card_fd002_anomaly.json. Never
    touches CP1/CP2 artifacts or the official FD002 test set.
    """
    config = config or FD002AnomalyConfig()
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    out_models = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    out_reports = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    out_models.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    data = prepare_fd002_anomaly_data(raw_dir, config)
    train_df: pd.DataFrame = data["train_df"]
    val_df: pd.DataFrame = data["val_df"]
    feature_cols: list[str] = data["feature_cols"]

    gates = _engine_disjoint_gate(data["train_engine_ids"], data["val_engine_ids"])
    if not all(gates.values()):
        failed = [k for k, v in gates.items() if not v]
        raise RuntimeError(f"CP3 split-integrity gates failed: {failed}")

    # Imputer/scaler fitted on training-split engines only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(train_df[feature_cols]))
    X_val = scaler.transform(imputer.transform(val_df[feature_cols]))

    models = get_anomaly_models(config.seed)
    model = models["IsolationForest"]
    model.fit(X_train)

    train_scores = np.asarray(model.decision_function(X_train), dtype=float)
    val_scores = np.asarray(model.decision_function(X_val), dtype=float)
    # Threshold = contamination quantile of training decision scores.
    threshold = float(np.quantile(train_scores, config.contamination))

    train_stats = _anomaly_stats(
        train_scores, threshold, len(train_df), len(data["train_engine_ids"])
    )
    val_stats = _anomaly_stats(val_scores, threshold, len(val_df), len(data["val_engine_ids"]))
    per_engine_val = _per_engine_anomaly_rate(val_df, val_scores, threshold)

    sensors = [c for c in train_df.columns if c.startswith("sensor_")]
    sensor_context = _sensor_context(train_df, val_df, val_scores, threshold, feature_cols, sensors)

    artifacts = FD002AnomalyArtifacts(
        dataset_fingerprint=dataset_fingerprint(raw_dir),
        config=asdict(config),
        feature_names=feature_cols,
        train_engine_ids=data["train_engine_ids"],
        val_engine_ids=data["val_engine_ids"],
        imputer=imputer,
        scaler=scaler,
        normalizer_bundle=data["normalizer_bundle"],
        model=model,
        threshold=threshold,
        train_stats=train_stats,
        val_stats=val_stats,
        per_engine_val_anomaly_rate=per_engine_val,
        sensor_context=sensor_context,
        seed=config.seed,
        n_train_rows=int(len(train_df)),
        n_val_rows=int(len(val_df)),
    )

    joblib.dump(artifacts, out_models / SELECTED_ARTIFACT_NAME)

    card: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD002 (train/validation split only; official test unused)",
        "phase": "FD002 Phase 3 CP3 anomaly detection",
        "dataset_fingerprint": artifacts.dataset_fingerprint,
        "config": artifacts.config,
        "seed": artifacts.seed,
        "contamination": artifacts.config.get("contamination"),
        "threshold": artifacts.threshold,
        "normalization": _normalization_config(artifacts.normalizer_bundle),
        "feature_names": artifacts.feature_names,
        "n_features": len(artifacts.feature_names),
        "train_engine_ids": artifacts.train_engine_ids,
        "val_engine_ids": artifacts.val_engine_ids,
        "n_train_rows": artifacts.n_train_rows,
        "n_val_rows": artifacts.n_val_rows,
        "split_integrity_gates": gates,
        "algorithm": type(artifacts.model).__name__,
        "model_parameters": _json_safe(artifacts.model.get_params()),
        "train_stats": asdict(artifacts.train_stats),
        "validation_stats": asdict(artifacts.val_stats),
        "per_engine_validation_anomaly_rate": {
            str(k): v for k, v in artifacts.per_engine_val_anomaly_rate.items()
        },
        "sensor_context": artifacts.sensor_context,
        "limitations": [
            "FD002 has no official anomaly/fault labels; outputs are anomaly "
            "candidates, not confirmed faults (SRS FR-07).",
            "No precision/recall is claimed; contamination=0.05 is a documented "
            "baseline assumption, not a tuned threshold.",
            "IsolationForest decision scores are relative to the training-split "
            "distribution; validation rates are descriptive only.",
            "Threshold derived from training-split score quantile; no test-set involvement.",
        ],
        "artifact": SELECTED_ARTIFACT_NAME,
    }
    with open(out_reports / CARD_NAME, "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, sort_keys=True)

    per_engine_rows = [
        {
            "unit_id": int(uid),
            "anomaly_rate": v["anomaly_rate"],
            "n_flagged": v["n_flagged"],
            "n_cycles": v["n_cycles"],
        }
        for uid, v in sorted(per_engine_val.items())
    ]
    pd.DataFrame(per_engine_rows).to_csv(out_reports / PER_ENGINE_CSV_NAME, index=False)

    lines = [
        "# FD002 Phase 3 CP3 — Anomaly Detection (IsolationForest)",
        "",
        f"Algorithm: **{type(artifacts.model).__name__}**, contamination={config.contamination}, "
        f"seed={config.seed}.",
        "",
        "## Split integrity (engine-disjoint, seed 42)",
        "",
        f"- Train engines: {len(data['train_engine_ids'])} ({artifacts.n_train_rows} rows)",
        f"- Validation engines: {len(data['val_engine_ids'])} ({artifacts.n_val_rows} rows)",
        f"- Disjoint: {gates['engine_disjoint_split']}",
        "",
        "## Anomaly statistics (candidates, not confirmed faults)",
        "",
        "| Split | Rows | Engines | Candidates | Anomaly rate | Threshold |",
        "|---|---|---|---|---|---|",
        f"| Train | {artifacts.train_stats.n_rows} | {artifacts.train_stats.n_engines} | "
        f"{artifacts.train_stats.n_anomaly_candidates} | "
        f"{artifacts.train_stats.anomaly_rate:.4f} | {artifacts.threshold:.4f} |",
        f"| Validation | {artifacts.val_stats.n_rows} | {artifacts.val_stats.n_engines} | "
        f"{artifacts.val_stats.n_anomaly_candidates} | "
        f"{artifacts.val_stats.anomaly_rate:.4f} | {artifacts.threshold:.4f} |",
        "",
        "## Sensor context (descriptive, among flagged validation rows)",
        "",
    ]
    top = artifacts.sensor_context.get("top_sensors_among_flagged", {})
    if top:
        lines.append("| Rank | Sensor | Times in top-|z| among flagged |")
        lines.append("|---|---|---|")
        for rank, (sensor, count) in enumerate(top.items(), 1):
            lines.append(f"| {rank} | {sensor} | {count} |")
    else:
        lines.append("- No validation anomaly candidates flagged.")
    lines += [
        "",
        "## Limitations",
        "",
        "- No official FD002 anomaly/fault labels exist; outputs are unsupervised "
        "anomaly candidates, not confirmed faults.",
        "- No precision/recall is claimed (SRS FR-07).",
        "- contamination=0.05 is a documented baseline assumption, not tuned.",
        "",
        f"Frozen artifact: `models/{SELECTED_ARTIFACT_NAME}`. Card: `reports/{CARD_NAME}`.",
        "",
    ]
    (out_reports / REPORT_MD_NAME).write_text("\n".join(lines), encoding="utf-8")
    return artifacts


def main() -> None:
    """Main entry point (import-path invocation preferred)."""
    run_fd002_anomaly()


if __name__ == "__main__":
    # Delegate through the importable module name so artifact dataclasses
    # pickle as aviation_mro.models.fd002_anomaly.* (not __main__.*).
    from aviation_mro.models.fd002_anomaly import main as _main_impl

    _main_impl()
