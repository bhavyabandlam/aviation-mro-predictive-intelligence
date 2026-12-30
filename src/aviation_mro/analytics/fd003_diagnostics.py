"""Read-only post-hoc diagnostics for the frozen FD003 Phase 2 models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance

from aviation_mro.models.fd003_anomaly import (
    ARTIFACT_NAME as ANOMALY_ARTIFACT_NAME,
)
from aviation_mro.models.fd003_anomaly import (
    CONTAMINATION,
    EARLY_LIFE_FRACTION,
    SEED,
    FD003AnomalyArtifacts,
)
from aviation_mro.models.fd003_rul import (
    ARTIFACT_NAME as RUL_ARTIFACT_NAME,
)
from aviation_mro.models.fd003_rul import (
    FD003RULArtifacts,
)
from aviation_mro.persistence.fd003_parquet import current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "fd003"
ANOMALY_CANDIDATES_NAME = "fd003_anomaly_validation_candidates.csv"
CV_ERRORS_NAME = "fd003_rul_cv_per_engine_errors.csv"
OFFICIAL_ERRORS_NAME = "fd003_rul_official_test_per_engine.csv"
EXPLORATORY_GROUPS_NAME = Path("eda_fd003") / "exploratory_engine_groups.csv"
CAUSATION_DISCLAIMER = (
    "Feature importance and SHAP values describe model associations in simulated "
    "NASA C-MAPSS FD003 data; they do not establish causal degradation drivers."
)


def _top_context(
    fit_values: np.ndarray,
    candidate_values: np.ndarray,
    feature_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if candidate_values.size == 0:
        return [], []
    center = np.mean(fit_values, axis=0)
    deviations = np.abs(candidate_values - center)
    feature_counts: dict[str, int] = {}
    sensor_counts: dict[str, int] = {}
    for row in deviations:
        for index in np.argsort(row)[-3:]:
            feature = feature_names[int(index)]
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
            if feature != "engine_age":
                sensor = feature.split("_", maxsplit=2)
                name = "_".join(sensor[:2])
                sensor_counts[name] = sensor_counts.get(name, 0) + 1
    top_features = [
        {"feature": key, "count": value}
        for key, value in sorted(feature_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    top_sensors = [
        {"sensor": key, "count": value}
        for key, value in sorted(sensor_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    return top_features, top_sensors


def lifecycle_flag_rates(frame: pd.DataFrame, flag_column: str) -> pd.DataFrame:
    """Return candidate rates by each engine's observed lifecycle and cycle bins."""
    required = {"unit_id", "cycle", flag_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"lifecycle frame is missing columns: {sorted(missing)}")
    data = frame[["unit_id", "cycle", flag_column]].copy()
    maxima = data.groupby("unit_id")["cycle"].transform("max")
    minima = data.groupby("unit_id")["cycle"].transform("min")
    span = (maxima - minima).replace(0, 1)
    data["lifecycle_fraction"] = (data["cycle"] - minima) / span
    data["bucket"] = pd.cut(
        data["lifecycle_fraction"],
        [-0.001, 0.2, 0.6, 1.001],
        labels=["early 0-20%", "mid >20-60%", "late >60-100%"],
        include_lowest=True,
    )
    cycle_edges = [0, 50, 100, 150, 200, 250, 300, 400, np.inf]
    cycle_labels = ["1-50", "51-100", "101-150", "151-200", "201-250", "251-300", "301-400", "401+"]
    data["cycle_bin"] = pd.cut(data["cycle"], cycle_edges, labels=cycle_labels)
    lifecycle = (
        data.groupby("bucket", observed=True)[flag_column]
        .agg(cycles="size", candidates="sum", rate="mean")
        .reset_index()
        .rename(columns={"bucket": "slice"})
    )
    lifecycle.insert(0, "slice_type", "lifecycle")
    cycle = (
        data.groupby("cycle_bin", observed=True)[flag_column]
        .agg(cycles="size", candidates="sum", rate="mean")
        .reset_index()
        .rename(columns={"cycle_bin": "slice"})
    )
    cycle.insert(0, "slice_type", "cycle")
    return pd.concat([lifecycle, cycle], ignore_index=True)


def cv_error_slices(
    errors: pd.DataFrame,
    lifetimes: pd.Series,
    groups: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join engine-level CV errors to exploratory groups and lifetime quartiles."""
    required = {"unit_id", "rmse", "mae", "bias", "n_cycles"}
    missing = required.difference(errors.columns)
    if missing:
        raise ValueError(f"CV error frame is missing columns: {sorted(missing)}")
    rows = errors.copy()
    rows["lifetime"] = rows["unit_id"].map(lifetimes)
    rows["exploratory_group"] = rows["unit_id"].map(groups)
    if rows[["lifetime", "exploratory_group"]].isna().any().any():
        raise ValueError("CV errors could not be aligned to lifetime and exploratory group data")
    order = rows["lifetime"].rank(method="first")
    rows["lifetime_quartile"] = pd.qcut(order, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    summaries: list[pd.DataFrame] = []
    for category in ("exploratory_group", "lifetime_quartile"):
        summary = (
            rows.groupby(category, observed=True)
            .agg(
                engines=("unit_id", "nunique"),
                mean_lifetime=("lifetime", "mean"),
                mean_rmse=("rmse", "mean"),
                mean_mae=("mae", "mean"),
                mean_bias=("bias", "mean"),
                underpredicted=("bias", lambda values: int((values < 0).sum())),
                overpredicted=("bias", lambda values: int((values > 0).sum())),
            )
            .reset_index()
            .rename(columns={category: "slice"})
        )
        summary.insert(0, "slice_type", category)
        summaries.append(summary)
    return rows, cast(pd.DataFrame, pd.concat(summaries, ignore_index=True))


def _early_life_rows(frame: pd.DataFrame, engine_ids: list[int]) -> pd.DataFrame:
    fit = frame.loc[frame["unit_id"].isin(engine_ids)].sort_values(["unit_id", "cycle"]).copy()
    counts = fit.groupby("unit_id")["cycle"].transform("size")
    positions = fit.groupby("unit_id", sort=False).cumcount()
    limits = np.maximum(1, np.ceil(counts.to_numpy(dtype=float) * EARLY_LIFE_FRACTION).astype(int))
    return cast(pd.DataFrame, fit.loc[positions.to_numpy() < limits].copy())


def _anomaly_ablation(
    train: pd.DataFrame,
    baseline: FD003AnomalyArtifacts,
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not set(baseline.train_engine_ids).isdisjoint(baseline.validation_engine_ids):
        raise RuntimeError("Frozen FD003 anomaly split is not engine-disjoint")
    if not set(train["unit_id"].unique()).issuperset(
        baseline.train_engine_ids + baseline.validation_engine_ids
    ):
        raise ValueError("FD003 train Parquet does not contain the frozen anomaly split engines")

    fit_raw = _early_life_rows(train, baseline.train_engine_ids)
    validation = train.loc[train["unit_id"].isin(baseline.validation_engine_ids)].copy()
    feature_names = baseline.feature_names
    missing = set(feature_names).difference(train.columns)
    if missing:
        raise ValueError(f"FD003 train Parquet lacks anomaly features: {sorted(missing)}")
    x_fit = baseline.preprocessor.transform(fit_raw[feature_names])
    x_validation = baseline.preprocessor.transform(validation[feature_names])
    if not np.isfinite(x_fit).all() or not np.isfinite(x_validation).all():
        raise ValueError("FD003 anomaly diagnostic inputs contain non-finite values")

    with_scores = np.asarray(baseline.model.decision_function(x_validation), dtype=float)
    with_flags = with_scores <= baseline.threshold
    validation["with_engine_age"] = with_flags

    without_age_indices = [i for i, name in enumerate(feature_names) if name != "engine_age"]
    if not without_age_indices:
        raise ValueError("FD003 anomaly feature set has no sensor-derived features")
    sensor_model = IsolationForest(
        n_estimators=100,
        contamination=CONTAMINATION,
        random_state=SEED,
        n_jobs=1,
    )
    sensor_model.fit(x_fit[:, without_age_indices])
    fit_scores = np.asarray(sensor_model.decision_function(x_fit[:, without_age_indices]))
    sensor_threshold = float(np.quantile(fit_scores, CONTAMINATION))
    sensor_scores = np.asarray(
        sensor_model.decision_function(x_validation[:, without_age_indices]), dtype=float
    )
    validation["sensor_only"] = sensor_scores <= sensor_threshold

    persisted_keys = candidates[["unit_id", "cycle"]].drop_duplicates()
    actual_keys = validation.loc[with_flags, ["unit_id", "cycle"]].drop_duplicates()
    if len(
        actual_keys.merge(
            persisted_keys, on=["unit_id", "cycle"], how="outer", indicator=True
        ).query("_merge != 'both'")
    ):
        raise RuntimeError("Replayed frozen anomaly scores do not match persisted candidate rows")

    baseline_fit_values = x_fit
    baseline_candidate_values = x_validation[with_flags]
    baseline_features, baseline_sensors = _top_context(
        baseline_fit_values, baseline_candidate_values, feature_names
    )
    sensor_features, sensor_sensors = _top_context(
        x_fit[:, without_age_indices],
        x_validation[validation["sensor_only"].to_numpy()][:, without_age_indices],
        [feature_names[index] for index in without_age_indices],
    )
    combined_rates: list[pd.DataFrame] = []
    for variant, column in (
        ("with_engine_age", "with_engine_age"),
        ("sensor_only", "sensor_only"),
    ):
        rates = lifecycle_flag_rates(validation, column)
        rates.insert(0, "variant", variant)
        combined_rates.append(rates)
    details = {
        "fit_engines": len(baseline.train_engine_ids),
        "validation_engines": len(baseline.validation_engine_ids),
        "fit_rows_ceil_20pct": len(fit_raw),
        "validation_rows": len(validation),
        "seed": SEED,
        "contamination_assumption": CONTAMINATION,
        "threshold_with_engine_age": baseline.threshold,
        "threshold_sensor_only": sensor_threshold,
        "validation_candidates_with_engine_age": int(with_flags.sum()),
        "validation_candidate_rate_with_engine_age": float(with_flags.mean()),
        "validation_candidates_sensor_only": int(validation["sensor_only"].sum()),
        "validation_candidate_rate_sensor_only": float(validation["sensor_only"].mean()),
        "top_features_with_engine_age": baseline_features,
        "top_sensor_context_with_engine_age": baseline_sensors,
        "top_features_sensor_only": sensor_features,
        "top_sensor_context_sensor_only": sensor_sensors,
        "interpretation": (
            "Rates and sensor context are descriptive anomaly candidates only; "
            "FD003 has no confirmed anomaly labels."
        ),
    }
    return pd.concat(combined_rates, ignore_index=True), details


def _rul_explainability(
    train: pd.DataFrame,
    artifact: FD003RULArtifacts,
    output_dir: Path,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    feature_names = artifact.feature_names
    missing = set(feature_names + ["rul_capped"]).difference(train.columns)
    if missing:
        raise ValueError(f"FD003 train Parquet lacks RUL explanation columns: {sorted(missing)}")
    sample_n = min(2500, len(train))
    sampled = train.sample(n=sample_n, random_state=seed).sort_values(["unit_id", "cycle"])
    x = artifact.preprocessor.transform(sampled[feature_names])
    y = sampled["rul_capped"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("FD003 RUL explanation sample contains non-finite values")

    model = artifact.model
    native = np.asarray(model.feature_importances_, dtype=float)
    permutation = permutation_importance(
        model,
        x,
        y,
        scoring="neg_root_mean_squared_error",
        n_repeats=3,
        random_state=seed,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "native_impurity_importance": native,
            "in_sample_permutation_mean_rmse_increase": permutation.importances_mean,
            "in_sample_permutation_std": permutation.importances_std,
        }
    ).sort_values("in_sample_permutation_mean_rmse_increase", ascending=False)
    importance.to_csv(output_dir / "fd003_rul_feature_importance.csv", index=False)

    shap_summary: dict[str, Any]
    try:
        import shap
    except ImportError:
        shap_summary = {"available": False, "reason": "SHAP is not installed"}
    else:
        shap_n = min(512, len(x))
        shap_x = x[:shap_n]
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        shap_values = np.asarray(explainer.shap_values(shap_x), dtype=float)
        if shap_values.ndim == 3:
            shap_values = shap_values[..., 0]
        mean_absolute = np.mean(np.abs(shap_values), axis=0)
        shap_frame = pd.DataFrame(
            {"feature": feature_names, "mean_abs_shap": mean_absolute}
        ).sort_values("mean_abs_shap", ascending=False)
        shap_frame.to_csv(output_dir / "fd003_rul_shap_importance.csv", index=False)
        shap_summary = {
            "available": True,
            "version": str(shap.__version__),
            "explainer": "TreeExplainer",
            "rows_explained": shap_n,
            "global_attribution": "mean absolute SHAP value on sampled training rows",
            "top_features": shap_frame.head(20).to_dict(orient="records"),
        }

    return {
        "model": RUL_ARTIFACT_NAME,
        "algorithm": type(model).__name__,
        "feature_count": len(feature_names),
        "training_rows_sampled": sample_n,
        "training_engines": int(sampled["unit_id"].nunique()),
        "permutation_repeats": 3,
        "permutation_scope": (
            "In-sample descriptive permutation on the frozen full-training model; "
            "persisted Phase 2 reports contain engine-level CV errors but no OOF feature rows."
        ),
        "top_importance": importance.head(20).to_dict(orient="records"),
        "shap": shap_summary,
        "causation_disclaimer": CAUSATION_DISCLAIMER,
    }


def run_fd003_diagnostics(
    reports_dir: Path | None = None,
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate Phase 3 diagnostics without modifying Phase 1/2 evidence or models."""
    reports_root = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    output_root = Path(output_dir) if output_dir is not None else reports_root / "fd003_diagnostics"
    model_root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    parquet_root = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    output_root.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(current_version_dir(parquet_root) / "train_processed.parquet")
    rul_artifact = joblib.load(model_root / RUL_ARTIFACT_NAME)
    anomaly_artifact = joblib.load(model_root / ANOMALY_ARTIFACT_NAME)
    if not isinstance(rul_artifact, FD003RULArtifacts):
        raise TypeError("Unexpected frozen FD003 RUL artifact type")
    if not isinstance(anomaly_artifact, FD003AnomalyArtifacts):
        raise TypeError("Unexpected frozen FD003 anomaly artifact type")

    candidates = pd.read_csv(reports_root / ANOMALY_CANDIDATES_NAME)
    anomaly_rates, anomaly_summary = _anomaly_ablation(train, anomaly_artifact, candidates)
    anomaly_rates.to_csv(output_root / "fd003_anomaly_lifecycle_rates.csv", index=False)

    cv = pd.read_csv(reports_root / CV_ERRORS_NAME)
    cv = cv.loc[
        (cv["model"] == rul_artifact.selected_model_name)
        & (cv["variant"] == f"{rul_artifact.selected_scaling}_drop_sensor10")
    ].copy()
    if cv["unit_id"].nunique() != len(rul_artifact.train_engine_ids):
        raise ValueError("Selected Phase 2 CV error rows do not cover each training engine once")
    lifetimes = train.groupby("unit_id")["cycle"].max()
    groups_frame = pd.read_csv(reports_root / EXPLORATORY_GROUPS_NAME)
    groups = groups_frame.set_index("unit_id")["exploratory_group"]
    cv_rows, cv_slices = cv_error_slices(cv, lifetimes, groups)
    cv_rows.sort_values("rmse", ascending=False).to_csv(
        output_root / "fd003_rul_cv_engine_errors_enriched.csv", index=False
    )
    cv_slices.to_csv(output_root / "fd003_rul_cv_error_slices.csv", index=False)
    cv_rul_exposure = (
        train.assign(
            true_rul_band=pd.cut(
                train["rul"],
                [-np.inf, 30, 75, 125, np.inf],
                labels=["<=30", "31-75", "76-124", ">=125"],
            )
        )
        .groupby("true_rul_band", observed=True)
        .agg(rows=("cycle", "size"), engines=("unit_id", "nunique"))
        .reset_index()
    )
    cv_rul_exposure.to_csv(output_root / "fd003_rul_train_band_exposure.csv", index=False)

    official = pd.read_csv(reports_root / OFFICIAL_ERRORS_NAME)
    official["rul_band"] = pd.cut(
        official["true_rul"],
        [-np.inf, 30, 75, 125, np.inf],
        labels=["<=30", "31-75", "76-125", ">125"],
    )
    official["trajectory_quartile"] = pd.qcut(
        official["final_cycle"].rank(method="first"),
        4,
        labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"],
    )
    official["error_direction"] = np.where(official["residual"] < 0, "underpredict", "overpredict")
    official_band = (
        official.groupby("rul_band", observed=True)
        .agg(
            engines=("unit_id", "size"),
            mean_true_rul=("true_rul", "mean"),
            mean_prediction=("predicted_rul", "mean"),
            mae=("abs_error", "mean"),
            rmse=("abs_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            mean_bias=("residual", "mean"),
            underpredicted=("residual", lambda values: int((values < 0).sum())),
            overpredicted=("residual", lambda values: int((values > 0).sum())),
        )
        .reset_index()
    )
    official_lifetime = (
        official.groupby("trajectory_quartile", observed=True)
        .agg(
            engines=("unit_id", "size"),
            mean_final_cycle=("final_cycle", "mean"),
            mae=("abs_error", "mean"),
            mean_bias=("residual", "mean"),
            underpredicted=("residual", lambda values: int((values < 0).sum())),
            overpredicted=("residual", lambda values: int((values > 0).sum())),
        )
        .reset_index()
    )
    official_band.to_csv(output_root / "fd003_rul_official_error_by_band.csv", index=False)
    official_lifetime.to_csv(
        output_root / "fd003_rul_official_error_by_trajectory.csv", index=False
    )
    official.sort_values("abs_error", ascending=False).to_csv(
        output_root / "fd003_rul_official_errors_posthoc.csv", index=False
    )
    explainability = _rul_explainability(train, rul_artifact, output_root)

    results: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD003",
        "frozen_models_loaded_read_only": [
            RUL_ARTIFACT_NAME,
            ANOMALY_ARTIFACT_NAME,
        ],
        "official_test_file_loaded": False,
        "official_test_analysis_source": OFFICIAL_ERRORS_NAME,
        "anomaly": anomaly_summary,
        "rul_cv": {
            "model": rul_artifact.selected_model_name,
            "variant": "no scaling; sensor_10 dropped",
            "cv_engines": int(cv["unit_id"].nunique()),
            "mean_engine_rmse": float(cv["rmse"].mean()),
            "mean_engine_mae": float(cv["mae"].mean()),
            "mean_engine_bias_prediction_minus_truth": float(cv["bias"].mean()),
            "underpredicted_engines": int((cv["bias"] < 0).sum()),
            "overpredicted_engines": int((cv["bias"] > 0).sum()),
            "error_by_exploratory_group_and_lifetime_quartile": cv_slices.to_dict(orient="records"),
            "worst_engines": cv_rows.nlargest(10, "rmse")[
                [
                    "unit_id",
                    "rmse",
                    "mae",
                    "bias",
                    "n_cycles",
                    "lifetime",
                    "exploratory_group",
                    "lifetime_quartile",
                ]
            ].to_dict(orient="records"),
            "true_rul_error_slice_limitation": (
                "Not available: frozen Phase 2 per-engine CV errors contain engine-aggregated "
                "metrics, not per-cycle OOF residuals. No model was retrained."
            ),
            "training_true_rul_band_exposure": cv_rul_exposure.to_dict(orient="records"),
            "exploratory_groups_warning": (
                "Groups are Phase 1 exploratory late-life slope groupings (sizes 45, 14, 11, 30; "
                "silhouette 0.4017), not confirmed fault-mode labels."
            ),
        },
        "official_test_posthoc": {
            "rows": int(len(official)),
            "band_summaries": official_band.to_dict(orient="records"),
            "trajectory_quartile_summaries": official_lifetime.to_dict(orient="records"),
            "largest_errors": official.nlargest(10, "abs_error")[
                [
                    "unit_id",
                    "final_cycle",
                    "true_rul",
                    "predicted_rul",
                    "residual",
                    "abs_error",
                    "error_direction",
                ]
            ].to_dict(orient="records"),
        },
        "rul_explainability": explainability,
        "interpretation_limitations": [
            (
                "Anomaly rows are candidates only; no verified anomaly labels or precision/recall "
                "exist."
            ),
            "The 20% early-life fit window is an explicit healthy assumption, not ground truth.",
            "CV error slicing is engine-level and cannot be allocated to per-cycle true-RUL bands.",
            (
                "Official test analysis reads only the existing per-engine CSV; no raw test or "
                "RUL file is read."
            ),
            (
                "The official test error report is post-hoc description only and does not affect "
                "model selection."
            ),
            CAUSATION_DISCLAIMER,
        ],
    }
    (output_root / "fd003_diagnostics.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return results


def main() -> None:
    run_fd003_diagnostics()


if __name__ == "__main__":
    main()
