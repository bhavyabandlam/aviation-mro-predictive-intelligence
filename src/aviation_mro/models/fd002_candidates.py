"""FD002 Phase 3 CP2: candidate regressors, selection, freeze, one test eval.

Reuses the validated CP1 pipeline exactly (engine-level 208/52 split at
seed 42, RUL cap 125, operating-condition normalizer refit on
training-split engines only, causal past-only features, identical
imputer/scaler fitted on training-split engines only). CP1 baselines
(DummyMean/DummyMedian/LinearRegression/Ridge) are compared against
RandomForestRegressor, GradientBoostingRegressor and
HistGradientBoostingRegressor on identical validation data/features.
No XGBoost (per CP2 restrictions).

Selection uses the corrected CP1 primary metric: row-level RMSE on
validation engines (robustness check: per-engine macro-averaged RMSE),
validation data only. The selected model and its preprocessing
configuration are then frozen to a FD002-specific artifact. Only after
all leakage gates pass and the artifact is frozen is the official
FD002 test set evaluated — exactly once (a one-shot guard refuses any
second evaluation into the same reports directory). Official test
targets follow SRS 5.4: one row per test engine, the supplied RUL
label at the final observed cycle; no row-level test labels are
manufactured for earlier cycles.

CP1 artifacts (``fd002_rul_baseline_v1.pkl`` / CP1 card) are never
overwritten by CP2.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from aviation_mro.features.fd002_features import add_sensor_features
from aviation_mro.ingestion.fd002 import load_fd002_rul, load_fd002_table
from aviation_mro.models import fd002_baseline as fb
from aviation_mro.models.fd002_baseline import (
    FD002BaselineConfig,
    FD002ModelResult,
    dataset_fingerprint,
    prepare_fd002_model_data,
)
from aviation_mro.preprocessing.fd002_normalization import apply_condition_normalization
from aviation_mro.targets.fd002_rul import build_test_rul_targets

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd002"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

SELECTED_ARTIFACT_NAME = "fd002_rul_cp2_selected_v1.pkl"
CARD_NAME = "model_card_fd002_cp2.json"
OFFICIAL_EVAL_NAME = "fd002_official_test_evaluation_v1.json"
COMPARISON_CSV_NAME = "fd002_cp2_model_comparison.csv"
PER_ENGINE_CSV_NAME = "fd002_cp2_per_engine_errors.csv"
RESIDUALS_CSV_NAME = "fd002_cp2_residuals.csv"
OFFICIAL_PER_ENGINE_CSV_NAME = "fd002_official_test_per_engine.csv"
REPORT_MD_NAME = "FD002_CP2_REPORT.md"
PLOTS_DIR_NAME = "fd002_cp2_plots"


@dataclass
class FD002SelectionArtifacts:
    """Frozen CP2 selection (importable-module dataclass for pickling)."""

    dataset_fingerprint: dict[str, str]
    config: dict[str, Any]
    feature_names: list[str]
    train_engine_ids: list[int]
    val_engine_ids: list[int]
    imputer: Any
    scaler: Any
    normalizer_bundle: dict[str, Any]
    model_results: list[FD002ModelResult]
    hyperparameters: dict[str, dict[str, Any]]
    selected_model_name: str
    selected_model_by_macro_engine_rmse: str
    selected_model: Any
    rul_cap: int
    seed: int
    n_train_rows: int
    n_val_rows: int
    frozen: bool = True


def get_candidate_models(seed: int = 42) -> dict[str, Any]:
    """CP1 baselines + CP2 candidates (no XGBoost).

    Tree hyperparameters mirror the FD001 candidate defaults in
    ``aviation_mro.models.baseline.get_models`` for RandomForest /
    GradientBoosting; HistGradientBoosting uses conservative defaults.
    All use the CP1 training seed.
    """
    models = fb.get_baseline_models(seed)
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=seed,
    )
    models["HistGradientBoosting"] = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=seed,
    )
    return models


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _normalization_config(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": bundle.get("version"),
        "n_clusters": bundle.get("n_clusters"),
        "random_state": bundle.get("random_state"),
        "settings": list(bundle.get("settings", [])),
        "sensors": list(bundle.get("sensors", [])),
        "fit_scope": "training-split engines only (CP1-validated)",
    }


def _leakage_gates(data: dict[str, Any], results: list[FD002ModelResult]) -> dict[str, bool]:
    """Validation/leakage gates that must all pass before test evaluation."""
    train_ids = set(data["train_engine_ids"])
    val_ids = set(data["val_engine_ids"])
    all_ids = train_ids | val_ids
    return {
        "engine_disjoint_split": train_ids.isdisjoint(val_ids) and len(all_ids) > 0,
        "validation_engines_present": len(val_ids) > 0,
        "finite_validation_metrics": all(
            np.isfinite(r.val_rmse) and np.isfinite(r.val_mae) and np.isfinite(r.val_r2)
            for r in results
        ),
        "finite_macro_rmse": all(np.isfinite(r.val_engine_rmse_mean) for r in results),
        "identical_feature_count": len({r.n_features for r in results}) == 1,
        "normalizer_present": isinstance(data.get("normalizer_bundle"), dict),
    }


def _residual_analysis(
    val_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Residual summary for the selected model on validation engines."""
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    buckets: dict[str, Any] = {}
    edges = [(0, 25), (26, 50), (51, 75), (76, 100), (101, 125)]
    for lo, hi in edges:
        mask = (y_true >= lo) & (y_true <= hi)
        if mask.any():
            buckets[f"{lo}-{hi}"] = {
                "n": int(mask.sum()),
                "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                "bias": float(np.mean(residual[mask])),
            }
    return {
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
        "residual_min": float(np.min(residual)),
        "residual_max": float(np.max(residual)),
        "by_true_rul_bucket": buckets,
    }


def _per_engine_table(val_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    tmp = val_df[["unit_id"]].copy()
    tmp["abs_err"] = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    tmp["sq_err"] = (np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)) ** 2
    tmp["residual"] = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    grouped = (
        tmp.groupby("unit_id")
        .agg(
            n_cycles=("abs_err", "size"),
            mae=("abs_err", "mean"),
            mse=("sq_err", "mean"),
            bias=("residual", "mean"),
        )
        .reset_index()
    )
    grouped["rmse"] = np.sqrt(grouped["mse"])
    return grouped.drop(columns=["mse"])


def _save_plots(
    plots_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    per_engine: pd.DataFrame,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    residual = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residual, s=2, alpha=0.4)
    ax.axhline(0.0, color="red", linewidth=1)
    ax.set_xlabel("Predicted capped RUL (validation)")
    ax.set_ylabel("Residual (predicted - true)")
    ax.set_title("CP2 selected model: validation residuals vs prediction")
    path = plots_dir / "residual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(str(path))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(per_engine["unit_id"].astype(str), per_engine["rmse"])
    ax.set_xlabel("Validation engine (unit_id)")
    ax.set_ylabel("RMSE (capped RUL)")
    ax.set_title("CP2 selected model: per-engine validation RMSE")
    path = plots_dir / "per_engine_rmse.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(str(path))
    return saved


def _evaluate_official_test_once(
    raw_dir: Path,
    artifacts: FD002SelectionArtifacts,
    reports_dir: Path,
    config: FD002BaselineConfig,
) -> dict[str, Any]:
    """Single official FD002 test evaluation (SRS 5.4 final-cycle targets).

    Refuses to run if an evaluation report already exists in the reports
    directory, enforcing exactly-once evaluation per frozen artifact.
    """
    eval_path = Path(reports_dir) / OFFICIAL_EVAL_NAME
    if eval_path.exists():
        raise RuntimeError(
            f"Official FD002 test already evaluated ({eval_path}); "
            "refusing second evaluation (CP2 exactly-once rule)."
        )
    test_raw = load_fd002_table(raw_dir, "test_FD002.txt")
    rul_labels = load_fd002_rul(raw_dir)
    targets = build_test_rul_targets(test_raw, rul_labels)

    test_norm = apply_condition_normalization(test_raw, artifacts.normalizer_bundle)
    test_features = add_sensor_features(test_norm)
    feature_cols = artifacts.feature_names
    missing = [c for c in feature_cols if c not in test_features.columns]
    if missing:
        raise ValueError(f"official test features missing columns: {missing}")

    final_idx = test_features.groupby("unit_id")["cycle"].idxmax()
    final_rows = test_features.loc[sorted(final_idx.tolist())].sort_values("unit_id")
    if list(final_rows["unit_id"]) != list(targets["unit_id"]):
        raise ValueError("final-cycle test rows do not align with official RUL targets")
    X_final = artifacts.scaler.transform(artifacts.imputer.transform(final_rows[feature_cols]))
    y_true = targets["rul"].to_numpy(dtype=float)
    y_pred = np.asarray(artifacts.selected_model.predict(X_final), dtype=float)

    per_engine = pd.DataFrame(
        {
            "unit_id": targets["unit_id"].to_numpy(),
            "final_cycle": targets["cycle"].to_numpy(),
            "true_rul": y_true,
            "predicted_rul": y_pred,
            "abs_error": np.abs(y_pred - y_true),
            "residual": y_pred - y_true,
        }
    )
    per_engine.to_csv(Path(reports_dir) / OFFICIAL_PER_ENGINE_CSV_NAME, index=False)
    report: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD002 official test (final-cycle targets, SRS 5.4)",
        "selected_model": artifacts.selected_model_name,
        "n_test_engines": int(len(per_engine)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if np.unique(y_true).size > 1 else float("nan"),
        "bias": float(np.mean(y_pred - y_true)),
        "abs_error_median": float(np.median(np.abs(y_pred - y_true))),
        "abs_error_max": float(np.max(np.abs(y_pred - y_true))),
        "methodology": (
            "One prediction per test engine at its final observed cycle "
            "(causal features over the full test trajectory, frozen CP1/CP2 "
            "preprocessing); target is the supplied official RUL label. "
            "Evaluated exactly once after selection/freezing."
        ),
        "rul_cap": config.rul_cap,
        "note": "predictions are on the capped-RUL training scale (cap 125)",
    }
    with open(eval_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    return report


def run_fd002_cp2(
    raw_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    config: FD002BaselineConfig | None = None,
    evaluate_official: bool = True,
) -> tuple[FD002SelectionArtifacts, dict[str, Any] | None]:
    """Train CP2 candidates, select/freeze, report, evaluate test once.

    Returns (frozen artifacts, official test report or None when skipped).
    """
    config = config or FD002BaselineConfig()
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    out_models = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    out_reports = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    out_models.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    if evaluate_official and (out_reports / OFFICIAL_EVAL_NAME).exists():
        raise RuntimeError(
            "Official FD002 test already evaluated in this reports directory; "
            "refusing second evaluation (CP2 exactly-once rule)."
        )

    # --- Training/validation phase: official test files are NOT loaded. ---
    data = prepare_fd002_model_data(raw_dir, config)
    train_df: pd.DataFrame = data["train_df"]
    val_df: pd.DataFrame = data["val_df"]
    feature_cols: list[str] = data["feature_cols"]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(train_df[feature_cols]))
    y_train = train_df["rul_capped"].to_numpy(dtype=float)
    X_val = scaler.transform(imputer.transform(val_df[feature_cols]))

    models = get_candidate_models(config.seed)
    results: list[FD002ModelResult] = []
    for name, model in models.items():
        results.append(
            fb._evaluate_model(name, model, X_train, y_train, X_val, val_df, feature_cols, config)
        )

    gates = _leakage_gates(data, results)
    if not all(gates.values()):
        failed = [k for k, v in gates.items() if not v]
        raise RuntimeError(f"CP2 leakage/validation gates failed: {failed}")

    # --- Selection on validation only (primary: row RMSE). ---
    best = min(results, key=lambda r: r.val_rmse)
    best_macro = min(results, key=lambda r: r.val_engine_rmse_mean)
    hyperparameters = {r.name: _json_safe_params(r.params) for r in results}

    artifacts = FD002SelectionArtifacts(
        dataset_fingerprint=dataset_fingerprint(raw_dir),
        config=asdict(config),
        feature_names=feature_cols,
        train_engine_ids=data["train_engine_ids"],
        val_engine_ids=data["val_engine_ids"],
        imputer=imputer,
        scaler=scaler,
        normalizer_bundle=data["normalizer_bundle"],
        model_results=results,
        hyperparameters=hyperparameters,
        selected_model_name=best.name,
        selected_model_by_macro_engine_rmse=best_macro.name,
        selected_model=models[best.name],
        rul_cap=config.rul_cap,
        seed=config.seed,
        n_train_rows=int(len(train_df)),
        n_val_rows=int(len(val_df)),
    )

    # --- Freeze BEFORE any official test access. ---
    joblib.dump(artifacts, out_models / SELECTED_ARTIFACT_NAME)

    # --- Residual analysis for the selected model (validation). ---
    y_val = val_df["rul_capped"].to_numpy(dtype=float)
    pred_val = np.asarray(artifacts.selected_model.predict(X_val), dtype=float)
    residual_summary = _residual_analysis(val_df, y_val, pred_val)
    per_engine = _per_engine_table(val_df, y_val, pred_val)
    per_engine.to_csv(out_reports / PER_ENGINE_CSV_NAME, index=False)
    pd.DataFrame(
        {
            "unit_id": val_df["unit_id"].to_numpy(),
            "cycle": val_df["cycle"].to_numpy(),
            "true_rul_capped": y_val,
            "predicted_rul": pred_val,
            "residual": pred_val - y_val,
        }
    ).to_csv(out_reports / RESIDUALS_CSV_NAME, index=False)
    pd.DataFrame([asdict(r) for r in results]).to_csv(
        out_reports / COMPARISON_CSV_NAME, index=False
    )
    _save_plots(out_reports / PLOTS_DIR_NAME, y_val, pred_val, per_engine)

    card: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD002 (CP2 selection on train/validation split only)",
        "phase": "FD002 Phase 3 CP2 candidate regressors and model selection",
        "dataset_fingerprint": artifacts.dataset_fingerprint,
        "config": artifacts.config,
        "rul_cap": artifacts.rul_cap,
        "seed": artifacts.seed,
        "normalization": _normalization_config(artifacts.normalizer_bundle),
        "feature_names": artifacts.feature_names,
        "n_features": len(artifacts.feature_names),
        "train_engine_ids": artifacts.train_engine_ids,
        "val_engine_ids": artifacts.val_engine_ids,
        "n_train_rows": artifacts.n_train_rows,
        "n_val_rows": artifacts.n_val_rows,
        "primary_metric": "val_rmse (row-level RMSE, validation engines, capped RUL)",
        "robustness_metric": "val_engine_rmse_mean (per-engine macro-averaged RMSE)",
        "leakage_gates": gates,
        "hyperparameters": hyperparameters,
        "model_comparison": [asdict(r) for r in results],
        "selected_model": artifacts.selected_model_name,
        "selected_model_by_macro_engine_rmse": artifacts.selected_model_by_macro_engine_rmse,
        "residual_analysis_selected_validation": residual_summary,
        "frozen_artifact": SELECTED_ARTIFACT_NAME,
        "xgboost_used": False,
    }
    with open(out_reports / CARD_NAME, "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, sort_keys=True)

    lines = [
        "# FD002 Phase 3 CP2 — Candidate Regressors and Model Selection",
        "",
        f"Selected model (primary metric: validation row-level RMSE): **{best.name}** "
        f"(macro-RMSE winner: {best_macro.name}).",
        "",
        "## Validation comparison (engine-disjoint split, seed 42, cap 125)",
        "",
        "| Model | MAE | RMSE | R² | Macro-eng RMSE | Eng-MAE med |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.val_mae:.3f} | {r.val_rmse:.3f} | {r.val_r2:.4f} | "
            f"{r.val_engine_rmse_mean:.3f} | {r.val_engine_mae_median:.2f} |"
        )
    lines += [
        "",
        "## Residual analysis (selected model, validation)",
        "",
        f"- Residual mean {residual_summary['residual_mean']:.3f}, "
        f"std {residual_summary['residual_std']:.3f}, "
        f"range [{residual_summary['residual_min']:.1f}, {residual_summary['residual_max']:.1f}].",
        "- By true-RUL bucket (MAE / bias): "
        + "; ".join(
            f"{k}: {v['mae']:.2f}/{v['bias']:+.2f} (n={v['n']})"
            for k, v in residual_summary["by_true_rul_bucket"].items()
        )
        + ".",
        "",
        f"Frozen artifact: `models/{SELECTED_ARTIFACT_NAME}`. "
        "Official test evaluation (exactly once, after freezing) is recorded in "
        f"`reports/{OFFICIAL_EVAL_NAME}` when enabled.",
        "",
    ]
    (out_reports / REPORT_MD_NAME).write_text("\n".join(lines), encoding="utf-8")

    # --- Official test phase: exactly once, after freeze + gates. ---
    official_report: dict[str, Any] | None = None
    if evaluate_official:
        official_report = _evaluate_official_test_once(raw_dir, artifacts, out_reports, config)
        lines += [
            "## Official FD002 test evaluation (final-cycle, exactly once)",
            "",
            f"- Selected model: {official_report['selected_model']}",
            f"- n engines: {official_report['n_test_engines']}",
            f"- MAE {official_report['mae']:.3f}, RMSE {official_report['rmse']:.3f}, "
            f"R² {official_report['r2']:.4f}, bias {official_report['bias']:+.3f}.",
            "",
        ]
        (out_reports / REPORT_MD_NAME).write_text("\n".join(lines), encoding="utf-8")

    return artifacts, official_report


def main() -> None:
    """Main entry point (import-path invocation preferred)."""
    run_fd002_cp2()


if __name__ == "__main__":
    # Delegate through the importable module name so artifact dataclasses
    # pickle as aviation_mro.models.fd002_candidates.* (not __main__.*).
    from aviation_mro.models.fd002_candidates import main as _main_impl

    _main_impl()
