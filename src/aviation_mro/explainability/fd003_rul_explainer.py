"""SHAP explanations for the frozen FD003 RUL RandomForest model.

Only the processed FD003 training split is loaded. Explanations are
in-sample, use the model's native unscaled feature space, and do not establish
causation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from aviation_mro.models.fd003_rul import ARTIFACT_NAME, FD003RULArtifacts
from aviation_mro.persistence.fd003_parquet import current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "fd003"
SELECTED_MODEL_ARTIFACT = ARTIFACT_NAME
MODEL_CARD_NAME = "model_card_fd003_rul.json"
DEFAULT_OUTPUT = REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json"
CAUSATION_DISCLAIMER = (
    "SHAP attributions reflect correlations learned by the frozen RandomForest "
    "on simulated NASA FD003 training data; they do not establish causal "
    "degradation drivers."
)
FEATURE_SPACE_NOTE = (
    "FD003 has a single operating condition. SHAP values use the model's "
    "unscaled engineered feature space after the frozen training-fitted median "
    "imputer, with sensor_10 excluded. Features include engine_age and causal "
    "lag, delta, trailing-5-cycle mean/std/slope terms. Contributions are in "
    "predicted RUL-cycle units, not original sensor units."
)


def shap_available() -> bool:
    """Return whether SHAP can be imported."""
    try:
        import shap  # noqa: F401
    except ImportError:
        return False
    return True


def shap_version() -> str:
    """Return installed SHAP version or an explicit unavailable marker."""
    try:
        import shap
    except ImportError:
        return "not-installed"
    return str(getattr(shap, "__version__", "unknown"))


@dataclass
class FD003ExplainerConfig:
    """Paths and bounds for the deterministic training-only explanation."""

    models_dir: Path = MODELS_DIR
    reports_dir: Path = REPORTS_DIR
    processed_dir: Path = PROCESSED_DIR
    sample_size: int = 2500
    n_shap_rows: int = 512
    n_local_per_group: int = 6
    random_seed: int = 42


@dataclass
class FD003LocalExplanation:
    """An in-sample explanation for one engine's final training cycle."""

    unit_id: int
    cycle: int
    prediction: float
    true_rul_capped: float
    absolute_error: float
    base_value: float
    shap_values: dict[str, float]
    feature_values_model_input: dict[str, float]
    feature_values_raw: dict[str, float]
    top_contributions: list[dict[str, Any]]
    consistency_max_abs_error: float


@dataclass
class FD003ExplanationResult:
    """JSON-serializable explanation summary for the frozen FD003 model."""

    model_version: str
    model_algorithm: str
    dataset_fingerprint: dict[str, str]
    feature_names: list[str]
    n_features: int
    explainer_type: str
    model_output: str
    background_size: int
    background_method: str
    n_training_rows: int
    n_training_engines: int
    n_sampled_training_rows: int
    n_global_rows_explained: int
    random_seed: int
    sampling_method: str
    global_importance: list[dict[str, Any]]
    local_explanations: list[FD003LocalExplanation]
    consistency: dict[str, Any]
    shap_version: str
    feature_space_note: str
    causation_disclaimer: str
    limitations: list[str] = field(default_factory=list)


def _load_fd003_selected_artifact(path: Path | None = None) -> FD003RULArtifacts:
    """Load the frozen FD003 model with joblib, without fitting or mutation."""
    artifact_path = path or MODELS_DIR / SELECTED_MODEL_ARTIFACT
    if not artifact_path.is_file():
        raise FileNotFoundError(f"FD003 RUL model artifact not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, FD003RULArtifacts):
        raise TypeError(f"Unexpected FD003 RUL artifact type: {type(artifact).__name__}")
    return artifact


def _load_fd003_model_card(path: Path | None = None) -> dict[str, Any]:
    """Load the saved Phase 2 model card used to verify frozen metadata."""
    card_path = path or REPORTS_DIR / MODEL_CARD_NAME
    if not card_path.is_file():
        raise FileNotFoundError(f"FD003 RUL model card not found: {card_path}")
    with card_path.open(encoding="utf-8") as stream:
        data: Any = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"FD003 RUL model card must be a JSON object: {card_path}")
    return data


def _load_training_data(processed_dir: Path) -> pd.DataFrame:
    """Read only the published train Parquet; never load test rows or RUL labels."""
    parquet = current_version_dir(processed_dir) / "train_processed.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(f"FD003 processed training Parquet not found: {parquet}")
    return pd.read_parquet(parquet)


def _select_local_engines(
    unit_ids: list[int], absolute_errors: np.ndarray, per_group: int
) -> list[int]:
    order = np.argsort(absolute_errors)
    chosen = [unit_ids[index] for index in order[:per_group]]
    chosen.extend(unit_ids[index] for index in order[-per_group:])
    seen: set[int] = set()
    selected: list[int] = []
    for unit_id in chosen:
        if unit_id not in seen:
            seen.add(unit_id)
            selected.append(unit_id)
    return selected


def run(cfg: FD003ExplainerConfig | None = None) -> FD003ExplanationResult:
    """Explain the frozen Phase 2 model using deterministic training rows only."""
    config = cfg or FD003ExplainerConfig()
    if config.sample_size <= 0 or config.n_shap_rows <= 0 or config.n_local_per_group <= 0:
        raise ValueError("explanation sample sizes must be positive")
    if not shap_available():
        raise RuntimeError(
            "SHAP is not installed; install the declared shap dependency to explain FD003."
        )

    import shap

    artifact = _load_fd003_selected_artifact(config.models_dir / SELECTED_MODEL_ARTIFACT)
    card = _load_fd003_model_card(config.reports_dir / MODEL_CARD_NAME)
    if artifact.training_sha256 != card.get("training_sha256"):
        raise ValueError("FD003 RUL artifact and model-card training fingerprints do not match")
    if list(card.get("selected_features", [])) != artifact.feature_names:
        raise ValueError("FD003 RUL artifact feature order does not match the model card")
    if (
        card.get("selected_model") != artifact.selected_model_name
        or card.get("selected_scaling") != artifact.selected_scaling
        or card.get("sensor_10_included") != artifact.include_sensor_10
    ):
        raise ValueError("FD003 RUL artifact selection metadata does not match the model card")
    if artifact.selected_model_name != "RandomForest":
        raise ValueError(
            "FD003 RUL explainer expects the frozen Phase 2 RandomForest selection, "
            f"got {artifact.selected_model_name}"
        )
    if artifact.selected_scaling != "none" or artifact.include_sensor_10:
        raise ValueError("FD003 RUL artifact must use no scaling and exclude sensor_10")

    train = _load_training_data(config.processed_dir)
    feature_names = list(artifact.feature_names)
    required = set(feature_names + ["unit_id", "cycle", "rul_capped"])
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"FD003 training Parquet is missing required columns: {sorted(missing)}")
    if train.empty:
        raise ValueError("FD003 training Parquet contains no rows")

    sampled = train.sample(
        n=min(config.sample_size, len(train)), random_state=config.random_seed
    ).sort_values(["unit_id", "cycle"])
    x_sample = artifact.preprocessor.transform(sampled[feature_names])
    if not np.isfinite(x_sample).all():
        raise ValueError("FD003 explanation sample contains non-finite model inputs")
    n_global = min(config.n_shap_rows, len(x_sample))
    explainer = shap.TreeExplainer(
        artifact.model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    expected_value = float(np.asarray(explainer.expected_value).ravel()[0])
    shap_global = np.asarray(
        explainer.shap_values(x_sample[:n_global], check_additivity=False), dtype=float
    )
    if shap_global.ndim == 3:
        shap_global = shap_global[..., 0]
    mean_absolute = np.mean(np.abs(shap_global), axis=0)
    order = np.argsort(mean_absolute)[::-1]
    global_importance = [
        {
            "rank": int(rank + 1),
            "feature": feature_names[int(index)],
            "mean_abs_shap": float(mean_absolute[int(index)]),
        }
        for rank, index in enumerate(order)
    ]

    final_indices = train.groupby("unit_id")["cycle"].idxmax()
    final_rows = train.loc[final_indices].sort_values("unit_id").reset_index(drop=True)
    x_final = artifact.preprocessor.transform(final_rows[feature_names])
    y_final = final_rows["rul_capped"].to_numpy(dtype=float)
    predictions = np.asarray(artifact.model.predict(x_final), dtype=float)
    absolute_errors = np.abs(predictions - y_final)
    unit_ids = final_rows["unit_id"].astype(int).tolist()
    selected_units = _select_local_engines(unit_ids, absolute_errors, config.n_local_per_group)
    row_lookup = {unit_id: index for index, unit_id in enumerate(unit_ids)}
    local_indices = [row_lookup[unit_id] for unit_id in selected_units]
    shap_local = np.asarray(
        explainer.shap_values(x_final[local_indices], check_additivity=False), dtype=float
    )
    if shap_local.ndim == 3:
        shap_local = shap_local[..., 0]

    local_explanations: list[FD003LocalExplanation] = []
    consistency_errors: list[float] = []
    for local_index, frame_index in enumerate(local_indices):
        contributions = shap_local[local_index]
        prediction = float(predictions[frame_index])
        residual_error = float(abs(prediction - y_final[frame_index]))
        consistency_error = abs(expected_value + float(np.sum(contributions)) - prediction)
        consistency_errors.append(consistency_error)
        contribution_order = np.argsort(np.abs(contributions))[::-1]
        top_contributions = [
            {
                "feature": feature_names[int(index)],
                "shap_value": float(contributions[int(index)]),
                "direction": "increases" if contributions[int(index)] >= 0 else "decreases",
            }
            for index in contribution_order[:10]
        ]
        local_explanations.append(
            FD003LocalExplanation(
                unit_id=unit_ids[frame_index],
                cycle=int(final_rows.iloc[frame_index]["cycle"]),
                prediction=prediction,
                true_rul_capped=float(y_final[frame_index]),
                absolute_error=residual_error,
                base_value=expected_value,
                shap_values={
                    name: float(contributions[index]) for index, name in enumerate(feature_names)
                },
                feature_values_model_input={
                    name: float(x_final[frame_index, index])
                    for index, name in enumerate(feature_names)
                },
                feature_values_raw={
                    name: float(final_rows.iloc[frame_index][name]) for name in feature_names
                },
                top_contributions=top_contributions,
                consistency_max_abs_error=float(consistency_error),
            )
        )

    max_consistency = max(consistency_errors, default=0.0)
    return FD003ExplanationResult(
        model_version="fd003_rul_selected_v1",
        model_algorithm=type(artifact.model).__name__,
        dataset_fingerprint={"train_FD003.txt": artifact.training_sha256},
        feature_names=feature_names,
        n_features=len(feature_names),
        explainer_type=type(explainer).__name__,
        model_output="raw",
        background_size=0,
        background_method="tree_path_dependent training counts; no explicit background sample",
        n_training_rows=int(len(train)),
        n_training_engines=int(train["unit_id"].nunique()),
        n_sampled_training_rows=int(len(sampled)),
        n_global_rows_explained=n_global,
        random_seed=config.random_seed,
        sampling_method=(
            f"sample {len(sampled)} training rows with random_state={config.random_seed}, "
            "sort by unit_id/cycle, explain the first "
            f"{n_global} rows; matches the Phase 3 diagnostics sample procedure."
        ),
        global_importance=global_importance,
        local_explanations=local_explanations,
        consistency={
            "method": "base_value + sum(shap_values) == prediction",
            "tolerance": 1e-3,
            "max_abs_error": float(max_consistency),
            "n_checked": len(consistency_errors),
            "passed": bool(max_consistency < 1e-3),
        },
        shap_version=str(getattr(shap, "__version__", "unknown")),
        feature_space_note=FEATURE_SPACE_NOTE,
        causation_disclaimer=CAUSATION_DISCLAIMER,
        limitations=[
            "The official FD003 test rows and RUL_FD003.txt labels are never loaded.",
            (
                "Global and local explanations use training rows seen by the frozen model; "
                "they are in-sample."
            ),
            "The processed Parquet training targets are capped at 125 cycles.",
            (
                "No explicit SHAP background rows are supplied; TreeExplainer uses tree-path "
                "training counts."
            ),
            "Correlated features may share or mask attribution; importance is not causal.",
            (
                "NASA C-MAPSS is simulated data and explanations are not maintenance or "
                "airworthiness decisions."
            ),
        ],
    )


def to_json_dict(result: FD003ExplanationResult) -> dict[str, Any]:
    """Convert an explanation result to a JSON-serializable dictionary."""
    data = asdict(result)
    data["generated_by"] = "aviation_mro.explainability.fd003_rul_explainer"
    return data


def save(result: FD003ExplanationResult, path: Path | None = None) -> Path:
    """Save explanation JSON to *path* or the FD003 default output."""
    output = path or DEFAULT_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(to_json_dict(result), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return output


def load(path: Path | None = None) -> dict[str, Any] | None:
    """Load a saved explanation if present and valid JSON."""
    source = path or DEFAULT_OUTPUT
    if not source.is_file():
        return None
    try:
        value: Any = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def main() -> None:
    """Generate and save the frozen FD003 RUL explanation summary."""
    result = run()
    output = save(result)
    if not result.consistency["passed"]:
        raise SystemExit(
            f"SHAP consistency failed: max_abs_error={result.consistency['max_abs_error']}"
        )
    _ = output


if __name__ == "__main__":
    main()
