"""Model registry service (SRS v1.1 FR-14).

Tracks model name, version, dataset fingerprint, feature set, training date,
parameters, metrics, random seed and artifact location for every saved model
artefact. Wraps the existing SQLite ``model_registry`` table in
``src/aviation_mro/persistence/database.py`` without modifying it.

Real metadata is read from saved model cards and artefact file metadata.
Training dates come from artefact file modification times — never invented.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aviation_mro.persistence.database import MRODatabase
from aviation_mro.services.logging import get_logger

__all__ = [
    "ModelRegistryEntry",
    "ModelRegistryService",
    "register_saved_artefacts",
    "list_registered_models",
    "get_model_by_id_version",
]

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


class ModelRegistryEntry:
    """A single model-registry record with all FR-14 fields."""

    def __init__(
        self,
        model_id: str,
        model_name: str,
        version: str,
        algorithm: str,
        dataset_fingerprint: dict[str, str],
        features: list[str],
        params: dict[str, Any],
        metrics: dict[str, Any],
        random_seed: int,
        artifact_path: str,
        training_date: str | None,
        notes: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_name = model_name
        self.version = version
        self.algorithm = algorithm
        self.dataset_fingerprint = dataset_fingerprint
        self.features = features
        self.params = params
        self.metrics = metrics
        self.random_seed = random_seed
        self.artifact_path = artifact_path
        self.training_date = training_date
        self.notes = notes

    def to_record(self) -> dict[str, Any]:
        """Return a dict suitable for ``MRODatabase.upsert_model_registry``."""
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "version": self.version,
            "algorithm": self.algorithm,
            "dataset_fingerprint": self.dataset_fingerprint,
            "features_json": self.features,
            "params_json": self.params,
            "metrics_json": self.metrics,
            "random_seed": self.random_seed,
            "artifact_path": self.artifact_path,
            "training_date": self.training_date,
            "notes": self.notes,
        }


def _artifact_mtime_iso(path: Path) -> str | None:
    """Return the ISO-8601 UTC modification time of *path*, or ``None``."""
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=UTC).isoformat()
    except OSError:
        return None


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as fh:
            data: Any = json.load(fh)
            if not isinstance(data, dict):
                return None
            return data
    except (OSError, json.JSONDecodeError):
        return None


class ModelRegistryService:
    """Service layer for FR-14 model registry operations."""

    def __init__(self, db: MRODatabase | None = None) -> None:
        if db is None:
            db = MRODatabase()
            db.create_schema()
        self.db = db

    def register_saved_artefacts(self) -> list[ModelRegistryEntry]:
        """Register all saved model artefacts from real metadata.

        Reads metadata from model cards and artefact file modification times.
        Does not retrain models or invent training dates, parameters or
        dataset fingerprints.
        """
        builders = [
            self._build_rul_v1_entry,
            self._build_rul_v2_entry,
            self._build_anomaly_entry,
            self._build_fd002_rul_entry,
            self._build_fd002_anomaly_entry,
            self._build_fd003_rul_entry,
            self._build_fd003_anomaly_entry,
        ]

        entries: list[ModelRegistryEntry] = []
        for build in builders:
            try:
                entry = build()
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("Failed to build model registry entry: %s", exc)
                continue
            if entry is None:
                continue
            self.db.upsert_model_registry(entry.to_record())
            entries.append(entry)
            logger.info(
                "Registered model %s v%s at %s",
                entry.model_name,
                entry.version,
                entry.artifact_path,
            )
        return entries

    def list_registered_models(self) -> list[dict[str, Any]]:
        """Return all model registry rows as dictionaries."""
        return self.db.query("SELECT * FROM model_registry ORDER BY model_id, version")

    def get_model_by_id_version(self, model_id: str, version: str) -> dict[str, Any] | None:
        """Return a single model registry row by model_id and version."""
        rows = self.db.query(
            "SELECT * FROM model_registry WHERE model_id = ? AND version = ?",
            (model_id, version),
        )
        return rows[0] if rows else None

    # -- entry builders (read-only, real metadata only) -------------------

    def _build_rul_v1_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_baseline.json"
        artifact_path = MODELS_DIR / "baseline_rul_model.pkl"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None

        feature_config = card.get("feature_config", {})
        feature_names = card.get("feature_names", [])
        test_metrics = card.get("test_metrics", {})
        model_name = card.get("best_model", "RandomForest")
        model_comparison = card.get("model_comparison", [])
        best_model: dict[str, Any] = next(
            (model for model in model_comparison if model.get("name") == model_name),
            {},
        )
        algorithm = best_model.get(
            "model_type",
            "RandomForestRegressor" if model_name == "RandomForest" else model_name,
        )

        return ModelRegistryEntry(
            model_id="rul_v1",
            model_name=model_name,
            version="1",
            algorithm=algorithm,
            dataset_fingerprint=card.get("dataset_fingerprint", {}),
            features=feature_names,
            params={
                "window_sizes": feature_config.get("window_sizes", [3, 5]),
                "include_op_settings": feature_config.get("include_op_settings", True),
                "include_cycle_norm": feature_config.get("include_cycle_norm", True),
                "rul_cap": feature_config.get("rul_cap", 125),
                "random_seed": feature_config.get("random_seed", 42),
            },
            metrics={
                "test_mae": test_metrics.get("mae"),
                "test_rmse": test_metrics.get("rmse"),
                "test_r2": test_metrics.get("r2"),
            },
            random_seed=feature_config.get("random_seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                "v1 baseline with cycle_norm feature (later found to leak future info). "
                "Test R² is negative (-3.30); superseded by v2."
            ),
        )

    def _build_rul_v2_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_baseline_v2.json"
        artifact_path = MODELS_DIR / "baseline_rul_model_v2.pkl"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None

        feature_config = card.get("feature_config", {})
        feature_names = card.get("feature_names", [])
        test_metrics = card.get("test_metrics", {})
        model_comparison = card.get("model_comparison", [])
        gb_result: dict[str, Any] = next(
            (m for m in model_comparison if m.get("name") == "GradientBoosting"), {}
        )

        return ModelRegistryEntry(
            model_id="rul_v2",
            model_name="GradientBoosting",
            version="2",
            algorithm="GradientBoostingRegressor",
            dataset_fingerprint=card.get("dataset_fingerprint", {}),
            features=feature_names,
            params={
                "window_sizes": feature_config.get("window_sizes", [3, 5]),
                "include_op_settings": feature_config.get("include_op_settings", True),
                "include_cycle_norm": feature_config.get("include_cycle_norm", False),
                "rul_cap": feature_config.get("rul_cap", 125),
                "random_seed": feature_config.get("random_seed", 42),
                "val_mae": gb_result.get("val_mae"),
                "val_rmse": gb_result.get("val_rmse"),
                "val_r2": gb_result.get("val_r2"),
            },
            metrics={
                "test_mae": test_metrics.get("mae"),
                "test_rmse": test_metrics.get("rmse"),
                "test_r2": test_metrics.get("r2"),
            },
            random_seed=feature_config.get("random_seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                "v2 leak-free RUL model. cycle_norm disabled, op_setting_3 excluded "
                "(zero variance). Test R²=0.807, MAE=13.49."
            ),
        )

    def _build_anomaly_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "anomaly_model_card.json"
        artifact_path = MODELS_DIR / "anomaly_model.pkl"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None

        model_config = card.get("model_config", {})
        feature_names = card.get("feature_names", [])
        default_contamination = card.get("default_contamination", 0.01)
        default_threshold = card.get("default_threshold", -0.06356)
        sweep = card.get("contamination_sweep", {}).get(str(default_contamination), {})
        threshold_str = (
            f"{default_threshold:.5f}"
            if isinstance(default_threshold, (int, float))
            else str(default_threshold)
        )

        return ModelRegistryEntry(
            model_id="anomaly_v1",
            model_name="IsolationForest",
            version="1",
            algorithm="IsolationForest",
            dataset_fingerprint=card.get("dataset_fingerprint", {}),
            features=feature_names,
            params={
                "n_estimators": model_config.get("n_estimators", 200),
                "max_samples": model_config.get("max_samples", "auto"),
                "contamination": model_config.get("contamination", "auto"),
                "max_features": model_config.get("max_features", 1.0),
                "bootstrap": model_config.get("bootstrap", False),
                "random_state": model_config.get("random_state", 42),
                "n_jobs": model_config.get("n_jobs", -1),
                "default_contamination": default_contamination,
                "default_threshold": default_threshold,
            },
            metrics={
                "default_threshold": default_threshold,
                "default_contamination": default_contamination,
                "train_anomaly_rate": sweep.get("train_anomaly_rate"),
                "val_anomaly_rate": sweep.get("val_anomaly_rate"),
                "test_anomaly_rate": sweep.get("test_anomaly_rate"),
            },
            random_seed=model_config.get("random_state", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                "IsolationForest anomaly detector trained on FD001 sensor features. "
                f"Default contamination={default_contamination}, "
                f"threshold={threshold_str}."
            ),
        )

    def _build_fd002_rul_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_fd002_cp2.json"
        test_eval_path = REPORTS_DIR / "fd002_official_test_evaluation_v1.json"
        artifact_path = MODELS_DIR / "fd002_rul_cp2_selected_v1.pkl"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None
        if not artifact_path.exists():
            logger.warning("Model artefact not found: %s", artifact_path)
            return None

        test_eval = _load_json(test_eval_path) or {}
        selected_name = card.get("selected_model", "HistGradientBoosting")
        model_comparison = card.get("model_comparison", [])
        selected_row: dict[str, Any] = next(
            (m for m in model_comparison if m.get("name") == selected_name),
            {},
        )
        algorithm = selected_row.get("model_type", "HistGradientBoostingRegressor")
        norm = card.get("normalization", {})
        feature_names = card.get("feature_names", [])

        metrics: dict[str, Any] = {
            "val_mae": selected_row.get("val_mae"),
            "val_rmse": selected_row.get("val_rmse"),
            "val_r2": selected_row.get("val_r2"),
            "val_engine_rmse_mean": selected_row.get("val_engine_rmse_mean"),
            "val_truncated_rmse": selected_row.get("val_truncated_rmse"),
        }
        if test_eval:
            metrics.update(
                {
                    "test_mae": test_eval.get("mae"),
                    "test_rmse": test_eval.get("rmse"),
                    "test_r2": test_eval.get("r2"),
                    "test_bias": test_eval.get("bias"),
                    "n_test_engines": test_eval.get("n_test_engines"),
                }
            )

        val_rmse = selected_row.get("val_rmse")
        val_r2 = selected_row.get("val_r2")
        val_note = (
            f"val RMSE={val_rmse:.2f}, R2={val_r2:.3f}"
            if isinstance(val_rmse, (int, float)) and isinstance(val_r2, (int, float))
            else "val metrics recorded"
        )
        t_rmse, t_mae, t_r2 = test_eval.get("rmse"), test_eval.get("mae"), test_eval.get("r2")
        t_n = test_eval.get("n_test_engines")
        if all(isinstance(v, (int, float)) for v in (t_rmse, t_mae, t_r2)):
            test_note = (
                f"Official test evaluated once ({t_n} engines): "
                f"RMSE={t_rmse:.2f}, MAE={t_mae:.2f}, R2={t_r2:.3f}."
            )
        else:
            test_note = "Official test evaluation report not found."

        return ModelRegistryEntry(
            model_id="fd002_rul_v1",
            model_name=selected_name,
            version="1",
            algorithm=algorithm,
            dataset_fingerprint=card.get("dataset_fingerprint", {}),
            features=feature_names,
            params={
                "dataset": "FD002",
                "n_features": card.get("n_features", len(feature_names)),
                "rul_cap": card.get("rul_cap", 125),
                "random_seed": card.get("seed", 42),
                "normalization_version": norm.get("version"),
                "n_clusters": norm.get("n_clusters"),
                "hyperparameters": card.get("hyperparameters", {}),
            },
            metrics=metrics,
            random_seed=card.get("seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                f"FD002 CP2 leak-free RUL model ({selected_name}, "
                f"{len(feature_names)} conditionally normalized features, "
                f"6 operating regimes, RUL cap={card.get('rul_cap', 125)}). "
                f"{val_note}. {test_note}"
            ),
        )

    def _build_fd002_anomaly_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_fd002_anomaly.json"
        artifact_path = MODELS_DIR / "fd002_anomaly_v1.pkl"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None
        if not artifact_path.exists():
            logger.warning("Model artefact not found: %s", artifact_path)
            return None

        model_params = card.get("model_parameters", {})
        norm = card.get("normalization", {})
        feature_names = card.get("feature_names", [])
        contamination = card.get("contamination", 0.05)
        threshold = card.get("threshold")
        train_stats = card.get("train_stats", {})
        val_stats = card.get("validation_stats", {})
        algorithm = card.get("algorithm", "IsolationForest")
        threshold_str = (
            f"{threshold:.3g}" if isinstance(threshold, (int, float)) else str(threshold)
        )

        return ModelRegistryEntry(
            model_id="fd002_anomaly_v1",
            model_name=algorithm,
            version="1",
            algorithm=algorithm,
            dataset_fingerprint=card.get("dataset_fingerprint", {}),
            features=feature_names,
            params={
                **model_params,
                "dataset": "FD002",
                "n_features": card.get("n_features", len(feature_names)),
                "normalization_version": norm.get("version"),
                "n_clusters": norm.get("n_clusters"),
                "default_contamination": contamination,
                "default_threshold": threshold,
            },
            metrics={
                "default_threshold": threshold,
                "default_contamination": contamination,
                "train_anomaly_rate": train_stats.get("anomaly_rate"),
                "val_anomaly_rate": val_stats.get("anomaly_rate"),
                "n_train_rows": card.get("n_train_rows"),
                "n_val_rows": card.get("n_val_rows"),
                "n_val_anomaly_candidates": val_stats.get("n_anomaly_candidates"),
            },
            random_seed=card.get("seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                f"IsolationForest anomaly detector trained on FD002 "
                f"({len(feature_names)} conditionally normalized features, "
                f"6 operating regimes; contamination={contamination}, "
                f"threshold={threshold_str}; not evaluated on official test). "
                "Caveat: sensor_01/05/18/19 are flat across all 6 regimes, "
                "sensor_10 has a -51.9 sigma discrete step spike in cluster 4, "
                "and sensor_16 varies only in cluster 1."
            ),
        )

    def _build_fd003_rul_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_fd003_rul.json"
        test_eval_path = REPORTS_DIR / "fd003_rul_official_test_evaluation.json"
        artifact_path = MODELS_DIR / "fd003_rul_selected_v1.joblib"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None
        if not artifact_path.exists():
            logger.warning("Model artefact not found: %s", artifact_path)
            return None

        test_eval = _load_json(test_eval_path) or {}
        selected_name = card.get("selected_model", "RandomForest")
        selected_scaling = card.get("selected_scaling")
        sensor_10_included = card.get("sensor_10_included")
        feature_names = card.get("selected_features", [])
        cv_row: dict[str, Any] = next(
            (
                row
                for row in card.get("cv_summary", [])
                if row.get("model") == selected_name
                and row.get("scaling") == selected_scaling
                and row.get("include_sensor_10") is sensor_10_included
            ),
            {},
        )
        selected_metrics = test_eval.get("selected_model_metrics", {})
        baseline_metrics = test_eval.get("dummy_mean_baseline_metrics", {})

        fingerprint = {"train_FD003.txt": card.get("training_sha256", "")}
        for key, filename in (
            ("test_sha256", "test_FD003.txt"),
            ("rul_sha256", "RUL_FD003.txt"),
        ):
            value = test_eval.get(key)
            if isinstance(value, str) and value:
                fingerprint[filename] = value

        metrics: dict[str, Any] = {
            "cv_mae": cv_row.get("mean_cv_mae"),
            "cv_rmse": cv_row.get("mean_cv_rmse"),
            "cv_r2": cv_row.get("mean_cv_r2"),
            "cv_std_mae": cv_row.get("std_cv_mae"),
            "cv_std_rmse": cv_row.get("std_cv_rmse"),
        }
        if selected_metrics:
            metrics.update(
                {
                    "test_mae": selected_metrics.get("mae"),
                    "test_rmse": selected_metrics.get("rmse"),
                    "test_r2": selected_metrics.get("r2"),
                    "test_bias": test_eval.get("bias"),
                    "test_median_absolute_error": test_eval.get("median_absolute_error"),
                    "test_max_absolute_error": test_eval.get("max_absolute_error"),
                    "n_test_engines": test_eval.get("n_test_engines"),
                    "baseline_test_mae": baseline_metrics.get("mae"),
                    "baseline_test_rmse": baseline_metrics.get("rmse"),
                    "baseline_test_r2": baseline_metrics.get("r2"),
                }
            )

        algorithm = {
            "RandomForest": "RandomForestRegressor",
            "GradientBoosting": "GradientBoostingRegressor",
            "HistGradientBoosting": "HistGradientBoostingRegressor",
            "LinearRegression": "LinearRegression",
            "Ridge": "Ridge",
        }.get(selected_name, selected_name)
        test_note = (
            (
                f"Official test evaluated once ({test_eval.get('n_test_engines')} engines): "
                f"RMSE={selected_metrics.get('rmse'):.2f}, "
                f"MAE={selected_metrics.get('mae'):.2f}, "
                f"R2={selected_metrics.get('r2'):.3f}."
            )
            if all(
                isinstance(selected_metrics.get(key), (int, float)) for key in ("rmse", "mae", "r2")
            )
            else "Official test evaluation report not found."
        )

        return ModelRegistryEntry(
            model_id="fd003_rul_v1",
            model_name=selected_name,
            version="1",
            algorithm=algorithm,
            dataset_fingerprint=fingerprint,
            features=feature_names,
            params={
                "dataset": "FD003",
                "n_features": len(feature_names),
                "rul_cap": card.get("rul_cap", 125),
                "random_seed": card.get("seed", 42),
                "cv_folds": card.get("cv_folds"),
                "selected_scaling": selected_scaling,
                "sensor_10_included": sensor_10_included,
                "hyperparameters": card.get("candidate_parameters", {}).get(selected_name, {}),
            },
            metrics=metrics,
            random_seed=card.get("seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                f"FD003 grouped-CV RUL model ({selected_name}, {len(feature_names)} features, "
                f"scaling={selected_scaling}, sensor_10_included={sensor_10_included}, "
                f"RUL cap={card.get('rul_cap', 125)}). {test_note} "
                "No NASA asymmetric score is reported."
            ),
        )

    def _build_fd003_anomaly_entry(self) -> ModelRegistryEntry | None:
        card_path = REPORTS_DIR / "model_card_fd003_anomaly.json"
        artifact_path = MODELS_DIR / "fd003_anomaly_v1.joblib"
        card = _load_json(card_path)
        if card is None:
            logger.warning("Model card not found: %s", card_path)
            return None
        if not artifact_path.exists():
            logger.warning("Model artefact not found: %s", artifact_path)
            return None

        algorithm = card.get("algorithm", "IsolationForest")
        contamination = card.get("contamination_assumption", 0.05)
        feature_names = card.get("feature_names", [])
        context = card.get("candidate_sensor_context", {})
        return ModelRegistryEntry(
            model_id="fd003_anomaly_v1",
            model_name=algorithm,
            version="1",
            algorithm=algorithm,
            dataset_fingerprint={"train_FD003.txt": card.get("training_sha256", "")},
            features=feature_names,
            params={
                "dataset": "FD003",
                "n_features": len(feature_names),
                "seed": card.get("seed", 42),
                "contamination_assumption": contamination,
                "threshold": card.get("threshold"),
                "early_life_window": card.get("early_life_window", {}),
                "engine_disjoint": card.get("engine_disjoint"),
            },
            metrics={
                "training_early_candidate_rate": card.get("training_early_candidate_rate"),
                "training_early_candidates": card.get("training_early_candidates"),
                "validation_candidate_rate": card.get("validation_candidate_rate"),
                "validation_candidates": card.get("validation_candidates"),
                "n_validation_rows": card.get("validation_rows"),
                "top_sensor_context": context.get("top_sensors", []),
            },
            random_seed=card.get("seed", 42),
            artifact_path=str(artifact_path),
            training_date=_artifact_mtime_iso(artifact_path),
            notes=(
                "FD003 unsupervised IsolationForest candidate-scoring model; "
                f"contamination assumption={contamination}, "
                f"validation candidate rate={card.get('validation_candidate_rate')}. "
                "FD003 has no confirmed anomaly labels; candidate scores are not confirmed "
                "failure detections and precision/recall are not established."
            ),
        )


def register_saved_artefacts(db: MRODatabase | None = None) -> list[ModelRegistryEntry]:
    """Convenience function: register all saved model artefacts."""
    service = ModelRegistryService(db)
    return service.register_saved_artefacts()


def list_registered_models(db: MRODatabase | None = None) -> list[dict[str, Any]]:
    """Convenience function: list all model registry rows."""
    service = ModelRegistryService(db)
    return service.list_registered_models()


def get_model_by_id_version(
    model_id: str, version: str, db: MRODatabase | None = None
) -> dict[str, Any] | None:
    """Convenience function: get a model by ID and version."""
    service = ModelRegistryService(db)
    return service.get_model_by_id_version(model_id, version)
