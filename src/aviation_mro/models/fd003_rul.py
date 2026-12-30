"""FD003 grouped-CV RUL ablations and one-shot official test evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from aviation_mro.features.fd003_features import add_fd003_features
from aviation_mro.ingestion.fd003 import load_fd003_rul, load_fd003_table
from aviation_mro.preprocessing.fd003_preprocessing import (
    FD003Preprocessor,
    ScalingMode,
    fit_fd003_preprocessor,
)
from aviation_mro.targets.fd003_rul import add_fd003_train_rul, build_fd003_test_targets
from aviation_mro.validation.fd003 import (
    sha256_file,
    validate_fd003_table,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fd003"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
RUL_CAP = 125
CV_FOLDS = 5
SEED = 42
ARTIFACT_NAME = "fd003_rul_selected_v1.joblib"
CV_JSON_NAME = "fd003_rul_cv.json"
CV_CSV_NAME = "fd003_rul_cv_comparison.csv"
CV_ENGINE_CSV_NAME = "fd003_rul_cv_per_engine_errors.csv"
MODEL_CARD_NAME = "model_card_fd003_rul.json"
OFFICIAL_EVAL_NAME = "fd003_rul_official_test_evaluation.json"
OFFICIAL_ENGINE_CSV_NAME = "fd003_rul_official_test_per_engine.csv"


@dataclass
class FD003RULArtifacts:
    selected_model_name: str
    selected_scaling: ScalingMode
    include_sensor_10: bool
    feature_names: list[str]
    selected_sensors: list[str]
    dropped_constant_sensors: list[str]
    preprocessor: FD003Preprocessor
    model: Any
    rul_cap: int
    seed: int
    cv_folds: int
    train_engine_ids: list[int]
    training_sha256: str


def get_fd003_candidates(seed: int = SEED) -> dict[str, Any]:
    """CPU-bounded FD002-style baseline and candidate estimator family."""
    return {
        "DummyMean": DummyRegressor(strategy="mean"),
        "DummyMedian": DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=seed),
        "RandomForest": RandomForestRegressor(
            n_estimators=20,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=30,
            max_depth=2,
            learning_rate=0.05,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=seed,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=40,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            random_state=seed,
        ),
    }


def _variant_name(scaling: ScalingMode, include_sensor_10: bool) -> str:
    sensor_mode = "keep_sensor10" if include_sensor_10 else "drop_sensor10"
    return f"{scaling}_{sensor_mode}"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if np.unique(y_true).size > 1 else float("nan"),
    }


def _per_engine_errors(
    frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    errors = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    for unit_id in sorted(int(value) for value in frame["unit_id"].unique()):
        mask = frame["unit_id"].to_numpy() == unit_id
        engine_metrics = _metrics(y_true[mask], y_pred[mask])
        records.append(
            {
                "unit_id": unit_id,
                "mae": engine_metrics["mae"],
                "rmse": engine_metrics["rmse"],
                "bias": float(np.mean(errors[mask])),
                "n_cycles": int(mask.sum()),
            }
        )
    return records


def _load_train(raw_dir: Path) -> pd.DataFrame:
    train = load_fd003_table(raw_dir, "train_FD003.txt")
    validate_fd003_table(train, "FD003 train")
    with_targets = add_fd003_train_rul(train, RUL_CAP)
    return add_fd003_features(with_targets).reset_index(drop=True)


def _cross_validate(
    train: pd.DataFrame,
    *,
    seed: int,
    folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    engine_count = int(train["unit_id"].nunique())
    if folds < 2 or folds > engine_count:
        raise ValueError(f"fold count must be between 2 and {engine_count}")
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    y = train["rul_capped"].to_numpy(dtype=float)
    groups = train["unit_id"].to_numpy()
    fold_records: list[dict[str, Any]] = []
    engine_records: list[dict[str, Any]] = []

    for scaling in ("none", "robust"):
        for include_sensor_10 in (True, False):
            variant = _variant_name(scaling, include_sensor_10)
            for fold_index, (train_indices, val_indices) in enumerate(
                splitter.split(train, y, groups), start=1
            ):
                train_fold = train.iloc[train_indices]
                val_fold = train.iloc[val_indices]
                train_ids = {int(value) for value in train_fold["unit_id"].unique()}
                val_ids = {int(value) for value in val_fold["unit_id"].unique()}
                if not train_ids.isdisjoint(val_ids):
                    raise RuntimeError(f"FD003 GroupKFold engine overlap in fold {fold_index}")

                preprocessor = fit_fd003_preprocessor(
                    train_fold,
                    include_sensor_10=include_sensor_10,
                    scaling=scaling,
                )
                x_train = preprocessor.transform(train_fold)
                x_val = preprocessor.transform(val_fold)
                y_train = train_fold["rul_capped"].to_numpy(dtype=float)
                y_val = val_fold["rul_capped"].to_numpy(dtype=float)
                for model_name, model in get_fd003_candidates(seed).items():
                    model.fit(x_train, y_train)
                    predictions = np.asarray(model.predict(x_val), dtype=float)
                    measured = _metrics(y_val, predictions)
                    fold_records.append(
                        {
                            "model": model_name,
                            "variant": variant,
                            "scaling": scaling,
                            "include_sensor_10": include_sensor_10,
                            "fold": fold_index,
                            "n_train_engines": len(train_ids),
                            "n_validation_engines": len(val_ids),
                            "n_features": len(preprocessor.feature_names),
                            **measured,
                        }
                    )
                    for record in _per_engine_errors(val_fold, y_val, predictions):
                        engine_records.append(
                            {
                                "model": model_name,
                                "variant": variant,
                                "fold": fold_index,
                                **record,
                            }
                        )
    return pd.DataFrame(fold_records), pd.DataFrame(engine_records)


def _select_winner(fold_metrics: pd.DataFrame) -> tuple[str, ScalingMode, bool, pd.DataFrame]:
    summary = (
        fold_metrics.groupby(["model", "scaling", "include_sensor_10"], as_index=False)
        .agg(
            mean_cv_rmse=("rmse", "mean"),
            std_cv_rmse=("rmse", "std"),
            mean_cv_mae=("mae", "mean"),
            std_cv_mae=("mae", "std"),
            mean_cv_r2=("r2", "mean"),
        )
        .sort_values(["mean_cv_rmse", "model", "scaling", "include_sensor_10"])
        .reset_index(drop=True)
    )
    winner = summary.iloc[0]
    return (
        str(winner["model"]),
        str(winner["scaling"]),  # type: ignore[return-value]
        bool(winner["include_sensor_10"]),
        summary,
    )


def run_fd003_rul(
    raw_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    *,
    seed: int = SEED,
    folds: int = CV_FOLDS,
    rul_cap: int = RUL_CAP,
    evaluate_official: bool = True,
) -> tuple[FD003RULArtifacts, dict[str, Any] | None]:
    """Run train-only grouped CV, freeze the selected pipeline, then evaluate once."""
    raw_root = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    model_root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    report_root = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    model_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    official_path = report_root / OFFICIAL_EVAL_NAME
    if evaluate_official and official_path.exists():
        raise RuntimeError(
            f"FD003 official test report already exists ({official_path}); refusing a second run"
        )

    if rul_cap != RUL_CAP:
        raise ValueError(f"FD003 uses the documented comparison cap {RUL_CAP}, got {rul_cap}")
    train = _load_train(raw_root)
    folds_frame, engine_frame = _cross_validate(train, seed=seed, folds=folds)
    selected_name, selected_scaling, include_sensor_10, summary = _select_winner(folds_frame)
    folds_frame.to_csv(report_root / CV_CSV_NAME, index=False)
    engine_frame.to_csv(report_root / CV_ENGINE_CSV_NAME, index=False)
    summary.to_csv(report_root / "fd003_rul_cv_summary.csv", index=False)
    cv_report = {
        "dataset": "NASA C-MAPSS FD003 training split only",
        "selection_metric": "mean 5-fold row-level RMSE on capped train RUL",
        "splitter": "GroupKFold",
        "folds": folds,
        "seed": seed,
        "engine_grouping": "unit_id; train and validation engine IDs are disjoint in every fold",
        "rul_cap": rul_cap,
        "variants": ["no scaling", "train-fitted safe robust scaling"],
        "sensor_10_ablation": ["kept", "dropped"],
        "model_family": list(get_fd003_candidates(seed)),
        "fold_metrics": folds_frame.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
        "selected": {
            "model": selected_name,
            "scaling": selected_scaling,
            "include_sensor_10": include_sensor_10,
        },
        "nasa_asymmetric_score": (
            "Not reported: the FD002 RUL implementation does not calculate this metric."
        ),
        "official_test_used_for_selection": False,
    }
    (report_root / CV_JSON_NAME).write_text(
        json.dumps(cv_report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )

    full_preprocessor = fit_fd003_preprocessor(
        train,
        include_sensor_10=include_sensor_10,
        scaling=selected_scaling,
    )
    final_model = get_fd003_candidates(seed)[selected_name]
    final_model.fit(
        full_preprocessor.transform(train),
        train["rul_capped"].to_numpy(dtype=float),
    )
    train_hash = sha256_file(raw_root / "train_FD003.txt")
    artifact = FD003RULArtifacts(
        selected_model_name=selected_name,
        selected_scaling=selected_scaling,
        include_sensor_10=include_sensor_10,
        feature_names=full_preprocessor.feature_names,
        selected_sensors=full_preprocessor.selected_sensors,
        dropped_constant_sensors=full_preprocessor.dropped_constant_sensors,
        preprocessor=full_preprocessor,
        model=final_model,
        rul_cap=rul_cap,
        seed=seed,
        cv_folds=folds,
        train_engine_ids=sorted(int(value) for value in train["unit_id"].unique()),
        training_sha256=train_hash,
    )
    joblib.dump(artifact, model_root / ARTIFACT_NAME)

    selected_variant = _variant_name(selected_scaling, include_sensor_10)
    selected_errors = engine_frame[
        (engine_frame["model"] == selected_name) & (engine_frame["variant"] == selected_variant)
    ]
    model_card: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD003",
        "phase": "FD003 preprocessing and grouped-CV RUL baseline/candidate comparison",
        "training_sha256": train_hash,
        "seed": seed,
        "cv_folds": folds,
        "rul_cap": rul_cap,
        "rul_cap_note": (
            "Training targets are max_cycle(unit)-cycle, clipped at 125 as a modelling choice."
        ),
        "splitter": "5-fold GroupKFold grouped by unit_id",
        "selection_metric": "mean CV row-level RMSE",
        "selected_model": selected_name,
        "selected_scaling": selected_scaling,
        "sensor_10_included": include_sensor_10,
        "selected_features": artifact.feature_names,
        "selected_sensors": artifact.selected_sensors,
        "dropped_constant_sensors": artifact.dropped_constant_sensors,
        "cv_summary": summary.to_dict(orient="records"),
        "selected_model_per_engine_cv_errors": selected_errors.to_dict(orient="records"),
        "candidate_parameters": {
            name: model.get_params() for name, model in get_fd003_candidates(seed).items()
        },
        "leakage_controls": {
            "grouped_engine_splits": True,
            "sensor_filter_imputer_scaler_fit_per_training_fold": True,
            "official_test_used_for_selection": False,
            "official_rul_used_for_selection": False,
        },
        "limitations": [
            "NASA C-MAPSS is simulated data, not physical engine telemetry.",
            "The FD003 source provides no per-engine fault-mode labels.",
            "No NASA asymmetric score is included because the FD002 implementation does not "
            "report it.",
            "Model estimates are not maintenance instructions or airworthiness determinations.",
        ],
        "artifact": ARTIFACT_NAME,
    }
    official: dict[str, Any] | None = None
    if evaluate_official:
        test = load_fd003_table(raw_root, "test_FD003.txt")
        validate_fd003_table(test, "FD003 official test")
        labels = load_fd003_rul(raw_root)
        targets = build_fd003_test_targets(test, labels)
        featured_test = add_fd003_features(test, artifact.selected_sensors)
        final_indices = featured_test.groupby("unit_id")["cycle"].idxmax().sort_values()
        final_rows = featured_test.loc[final_indices].sort_values("unit_id")
        if final_rows["unit_id"].astype(int).tolist() != targets["unit_id"].astype(int).tolist():
            raise ValueError("FD003 final-cycle predictions do not align with official RUL labels")
        predictions = np.asarray(
            artifact.model.predict(artifact.preprocessor.transform(final_rows))
        )
        baseline = DummyRegressor(strategy="mean")
        baseline.fit(
            artifact.preprocessor.transform(train),
            train["rul_capped"].to_numpy(dtype=float),
        )
        baseline_predictions = np.asarray(
            baseline.predict(artifact.preprocessor.transform(final_rows)), dtype=float
        )
        truth = targets["rul"].to_numpy(dtype=float)
        errors = predictions - truth
        per_engine = pd.DataFrame(
            {
                "unit_id": targets["unit_id"].to_numpy(dtype=int),
                "final_cycle": targets["cycle"].to_numpy(dtype=int),
                "true_rul": truth,
                "predicted_rul": predictions,
                "abs_error": np.abs(errors),
                "residual": errors,
                "dummy_mean_prediction": baseline_predictions,
                "dummy_mean_abs_error": np.abs(baseline_predictions - truth),
            }
        )
        per_engine.to_csv(report_root / OFFICIAL_ENGINE_CSV_NAME, index=False)
        test_hash = sha256_file(raw_root / "test_FD003.txt")
        rul_hash = sha256_file(raw_root / "RUL_FD003.txt")
        official = {
            "dataset": "NASA C-MAPSS FD003 official test; one final-cycle row per engine",
            "selected_model": selected_name,
            "selected_scaling": selected_scaling,
            "sensor_10_included": include_sensor_10,
            "n_test_engines": int(len(targets)),
            "test_sha256": test_hash,
            "rul_sha256": rul_hash,
            "selected_model_metrics": _metrics(truth, predictions),
            "dummy_mean_baseline_metrics": _metrics(truth, baseline_predictions),
            "bias": float(np.mean(errors)),
            "median_absolute_error": float(np.median(np.abs(errors))),
            "max_absolute_error": float(np.max(np.abs(errors))),
            "methodology": (
                "Official RUL labels are evaluated only at each engine's final observed cycle, "
                "after grouped-CV selection and model freeze. Predictions remain on the "
                "training capped-RUL scale; supplied official labels are not clipped."
            ),
        }
        official_path.write_text(
            json.dumps(official, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
        )
        model_card["official_test_evaluation"] = official
        model_card["official_test_fingerprints"] = {
            "test_FD003.txt": test_hash,
            "RUL_FD003.txt": rul_hash,
        }

    (report_root / MODEL_CARD_NAME).write_text(
        json.dumps(model_card, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return artifact, official


def main() -> None:
    run_fd003_rul()


if __name__ == "__main__":
    main()
