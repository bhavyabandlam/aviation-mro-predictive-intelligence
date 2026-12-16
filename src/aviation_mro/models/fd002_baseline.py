"""FD002 Phase 3 CP1: baseline RUL models with engine-level validation.

Per SRS FR-05/FR-06 and handoff 9.2, with the approved CP1 decisions:
RUL cap 125 cycles, 20% of FD002 training engines as validation
(seed 42), operating-condition normalization refit on training-split
engines only, causal past-only features, Dummy/Linear/Ridge baselines,
validation-only evaluation (the official FD002 test set is not loaded
or evaluated in CP1).

Primary validation metric: row-level RMSE (``val_rmse``) over all
validation-engine cycles against capped RUL. Robustness check:
per-engine macro-averaged RMSE (``val_engine_rmse_mean``) — the mean of
per-engine RMSEs, weighting every validation engine equally so long
engines cannot dominate the pooled row metric.

Final-cycle-per-engine RMSE is retained as a diagnostic only, NOT for
model selection: for training-derived validation engines the true RUL
at the final observed cycle is 0 by construction (engines run to
failure), so that metric only measures residual predicted RUL at true
failure and cannot discriminate models across the life distribution.
A secondary truncated-life diagnostic (prediction at 80% of each
validation engine's life vs the true remaining life there) is also
recorded. Row-level MAE/R2 and per-engine error summaries are recorded
for every model.

Artifact dataclasses live in this importable module (never in a runner
script) so saved joblib artifacts reload cleanly.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from aviation_mro.features.fd002_features import add_sensor_features
from aviation_mro.ingestion.fd002 import FD002_FILES, load_fd002_table
from aviation_mro.preprocessing.fd002_normalization import (
    apply_condition_normalization,
    fit_condition_normalizer,
)
from aviation_mro.targets.fd002_rul import add_train_rul

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd002"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class FD002BaselineConfig:
    """Approved CP1 configuration (defaults are the approved decisions)."""

    rul_cap: int = 125
    val_fraction: float = 0.2
    seed: int = 42
    truncation_fraction: float = 0.8


@dataclass
class FD002ModelResult:
    """Validation results for one baseline model (validation engines only)."""

    name: str
    model_type: str
    params: dict[str, Any]
    # Row-level validation metrics (against capped RUL).
    # val_rmse is the PRIMARY selection metric.
    val_mae: float
    val_rmse: float
    val_r2: float
    # Robustness check: per-engine macro-averaged RMSE (mean of
    # per-engine RMSEs; every validation engine weighted equally).
    val_engine_rmse_mean: float
    val_engine_rmse_median: float
    val_engine_rmse_max: float
    # Diagnostic only (truth is 0 by construction at final cycle).
    val_final_cycle_rmse: float
    val_final_cycle_mae: float
    # Secondary diagnostic: prediction at truncation_fraction of life.
    val_truncated_rmse: float
    val_truncated_mae: float
    # Per-engine row-level MAE distribution summary.
    val_engine_mae_mean: float
    val_engine_mae_median: float
    val_engine_mae_max: float
    n_features: int


@dataclass
class FD002TrainingArtifacts:
    """Complete CP1 artifacts (importable-module dataclass for pickling)."""

    dataset_fingerprint: dict[str, str]
    config: dict[str, Any]
    feature_names: list[str]
    train_engine_ids: list[int]
    val_engine_ids: list[int]
    imputer: Any
    scaler: Any
    normalizer_bundle: dict[str, Any]
    model_results: list[FD002ModelResult]
    best_model_name: str  # selected by primary metric (row-level RMSE)
    best_model_by_macro_engine_rmse: str  # robustness-check winner
    best_model: Any
    rul_cap: int
    seed: int
    n_train_rows: int
    n_val_rows: int


def split_engines(
    unit_ids: np.ndarray | list[int], val_fraction: float = 0.2, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Deterministic engine-level train/validation split (seed-fixed).

    Returns sorted (train_ids, val_ids) partitioning the unique engine
    IDs with no overlap; validation size is round(val_fraction * n).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    unique_ids = sorted({int(u) for u in unit_ids})
    if len(unique_ids) < 2:
        raise ValueError("at least 2 engines are required for a train/validation split")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_ids)
    n_val = int(round(val_fraction * len(unique_ids)))
    n_val = min(max(n_val, 1), len(unique_ids) - 1)
    val_ids = sorted(int(u) for u in shuffled[:n_val])
    train_ids = sorted(int(u) for u in shuffled[n_val:])
    if set(train_ids) & set(val_ids):
        raise AssertionError("engine split overlap detected")
    return train_ids, val_ids


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(raw_dir: Path) -> dict[str, str]:
    """Full SHA-256 of each FD002 source file (provenance only in CP1)."""
    fingerprints: dict[str, str] = {}
    for name in FD002_FILES:
        path = Path(raw_dir) / name
        fingerprints[name] = _sha256_file(path) if path.exists() else "MISSING"
    return fingerprints


def get_baseline_models(seed: int = 42) -> dict[str, Any]:
    """Approved CP1 baselines: DummyRegressor + LinearRegression + Ridge."""
    return {
        "DummyMean": DummyRegressor(strategy="mean"),
        "DummyMedian": DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=seed),
    }


def prepare_fd002_model_data(
    raw_dir: Path, config: FD002BaselineConfig | None = None
) -> dict[str, Any]:
    """Raw train file -> engine split -> train-only normalization -> causal
    features -> capped targets. The official test set is never loaded."""
    config = config or FD002BaselineConfig()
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

    def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
        with_rul = add_train_rul(frame)
        with_rul["rul_capped"] = with_rul["rul"].clip(upper=config.rul_cap)
        return add_sensor_features(with_rul)

    train_df = _finalize(train_norm)
    val_df = _finalize(val_norm)
    # Engineered features only (add_sensor_features outputs), in frame order.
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


def _per_engine_errors(
    df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[dict[int, float], dict[int, float]]:
    """Per-validation-engine MAE and RMSE dicts keyed by engine id."""
    tmp = df[["unit_id"]].copy()
    tmp["abs_err"] = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    tmp["sq_err"] = tmp["abs_err"] ** 2
    grouped = tmp.groupby("unit_id").agg(mae=("abs_err", "mean"), mse=("sq_err", "mean"))
    mae_by_engine = {int(str(k)): float(v) for k, v in grouped["mae"].items()}
    rmse_by_engine = {int(str(k)): float(np.sqrt(v)) for k, v in grouped["mse"].items()}
    return mae_by_engine, rmse_by_engine


def _evaluate_model(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    config: FD002BaselineConfig,
) -> FD002ModelResult:
    model.fit(X_train, y_train)
    y_val = val_df["rul_capped"].to_numpy(dtype=float)
    pred = np.asarray(model.predict(X_val), dtype=float)

    final_mask = val_df.groupby("unit_id")["cycle"].transform("max") == val_df["cycle"]
    final_pred = pred[final_mask.to_numpy()]
    final_true = y_val[final_mask.to_numpy()]

    max_cycle = val_df.groupby("unit_id")["cycle"].transform("max")
    cutoff = val_df["cycle"].min() + config.truncation_fraction * (
        max_cycle - val_df["cycle"].min()
    )
    # Last cycle at or below each engine's truncation cutoff.
    trunc_rows = val_df.assign(_cutoff=cutoff)
    trunc_idx = (
        trunc_rows[trunc_rows["cycle"] <= trunc_rows["_cutoff"]]
        .groupby("unit_id")["cycle"]
        .idxmax()
    )
    trunc_pos = val_df.index.get_indexer(pd.Index(trunc_idx.to_numpy()))
    trunc_pred = pred[trunc_pos]
    trunc_true = y_val[trunc_pos]

    engine_mae, engine_rmse = _per_engine_errors(val_df, y_val, pred)
    mae_values = np.array(list(engine_mae.values()), dtype=float)
    rmse_values = np.array(list(engine_rmse.values()), dtype=float)
    return FD002ModelResult(
        name=name,
        model_type=type(model).__name__,
        params=model.get_params() if hasattr(model, "get_params") else {},
        val_mae=float(mean_absolute_error(y_val, pred)),
        val_rmse=float(np.sqrt(mean_squared_error(y_val, pred))),
        val_r2=float(r2_score(y_val, pred)) if np.unique(y_val).size > 1 else float("nan"),
        val_engine_rmse_mean=float(np.mean(rmse_values)),
        val_engine_rmse_median=float(np.median(rmse_values)),
        val_engine_rmse_max=float(np.max(rmse_values)),
        val_final_cycle_rmse=float(np.sqrt(mean_squared_error(final_true, final_pred))),
        val_final_cycle_mae=float(mean_absolute_error(final_true, final_pred)),
        val_truncated_rmse=float(np.sqrt(mean_squared_error(trunc_true, trunc_pred))),
        val_truncated_mae=float(mean_absolute_error(trunc_true, trunc_pred)),
        val_engine_mae_mean=float(np.mean(mae_values)),
        val_engine_mae_median=float(np.median(mae_values)),
        val_engine_mae_max=float(np.max(mae_values)),
        n_features=len(feature_cols),
    )


def run_fd002_baseline_training(
    raw_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    config: FD002BaselineConfig | None = None,
) -> FD002TrainingArtifacts:
    """Train CP1 baselines, evaluate on validation engines only, save artifacts."""
    config = config or FD002BaselineConfig()
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    out_models = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    out_reports = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    out_models.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    data = prepare_fd002_model_data(raw_dir, config)
    train_df: pd.DataFrame = data["train_df"]
    val_df: pd.DataFrame = data["val_df"]
    feature_cols: list[str] = data["feature_cols"]

    # Imputer/scaler fitted on training-split engines only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(train_df[feature_cols]))
    y_train = train_df["rul_capped"].to_numpy(dtype=float)
    X_val = scaler.transform(imputer.transform(val_df[feature_cols]))

    models = get_baseline_models(config.seed)
    results: list[FD002ModelResult] = []
    for name, model in models.items():
        results.append(
            _evaluate_model(name, model, X_train, y_train, X_val, val_df, feature_cols, config)
        )

    # Primary selection: row-level RMSE. Robustness check: macro RMSE.
    # Final-cycle RMSE is diagnostic only (truth = 0 by construction).
    best_result = min(results, key=lambda r: r.val_rmse)
    best_by_macro = min(results, key=lambda r: r.val_engine_rmse_mean)
    artifacts = FD002TrainingArtifacts(
        dataset_fingerprint=dataset_fingerprint(raw_dir),
        config=asdict(config),
        feature_names=feature_cols,
        train_engine_ids=data["train_engine_ids"],
        val_engine_ids=data["val_engine_ids"],
        imputer=imputer,
        scaler=scaler,
        normalizer_bundle=data["normalizer_bundle"],
        model_results=results,
        best_model_name=best_result.name,
        best_model_by_macro_engine_rmse=best_by_macro.name,
        best_model=models[best_result.name],
        rul_cap=config.rul_cap,
        seed=config.seed,
        n_train_rows=int(len(train_df)),
        n_val_rows=int(len(val_df)),
    )

    joblib.dump(artifacts, out_models / "fd002_rul_baseline_v1.pkl")
    card = {
        "dataset": "NASA C-MAPSS FD002 (train split only; official test not evaluated in CP1)",
        "dataset_fingerprint": artifacts.dataset_fingerprint,
        "config": artifacts.config,
        "rul_cap": artifacts.rul_cap,
        "seed": artifacts.seed,
        "normalizer_version": artifacts.normalizer_bundle.get("version"),
        "feature_names": artifacts.feature_names,
        "n_features": len(artifacts.feature_names),
        "train_engine_ids": artifacts.train_engine_ids,
        "val_engine_ids": artifacts.val_engine_ids,
        "n_train_rows": artifacts.n_train_rows,
        "n_val_rows": artifacts.n_val_rows,
        "primary_metric": (
            "val_rmse (row-level RMSE over validation-engine cycles vs capped RUL; "
            "corrected CP1 verification — final-cycle RMSE demoted to diagnostic "
            "because training-derived final-cycle truth is always 0)"
        ),
        "robustness_metric": (
            "val_engine_rmse_mean (per-engine macro-averaged RMSE; "
            "each validation engine weighted equally)"
        ),
        "secondary_diagnostics": [
            "val_final_cycle_rmse/val_final_cycle_mae (diagnostic only)",
            "val_truncated_rmse/val_truncated_mae",
            "val_engine_mae_mean/val_engine_mae_median/val_engine_mae_max",
        ],
        "model_comparison": [asdict(r) for r in results],
        "best_model": artifacts.best_model_name,
        "best_model_by_macro_engine_rmse": artifacts.best_model_by_macro_engine_rmse,
    }
    with open(out_reports / "model_card_fd002_baseline.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, sort_keys=True)
    return artifacts


def main() -> None:
    """Main entry point (import-path invocation preferred)."""
    run_fd002_baseline_training()


if __name__ == "__main__":
    # Delegate through the importable module name so artifact dataclasses
    # pickle as aviation_mro.models.fd002_baseline.* (not __main__.*),
    # keeping saved artifacts reloadable in any fresh process.
    from aviation_mro.models.fd002_baseline import main as _main_impl

    _main_impl()
