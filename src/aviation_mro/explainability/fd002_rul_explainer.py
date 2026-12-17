"""FD002 Phase 3 CP4: SHAP explainability for the selected RUL model.

Design
------
This module explains the EXISTING CP2-selected FD002 RUL model
(``models/fd002_rul_cp2_selected_v1.pkl``, a HistGradientBoostingRegressor).
It does NOT retrain, overwrite, or tune the model.

Tree models are exactly and efficiently explained by SHAP's ``TreeExplainer``,
which supports scikit-learn ``HistGradientBoostingRegressor``.

This module:
- Loads the existing trained artefact (``fd002_rul_cp2_selected_v1.pkl``).
  It does NOT retrain or replace the model.
- Reconstructs train/validation features using the same CP1/CP2 pipeline
  (engine-disjoint seed-42 split, RUL cap 125, operating-condition
  normalisation refit on training-split engines only, causal past-only
  features, fitted imputer + StandardScaler).
- Uses a deterministic, bounded background sample of TRAINING engines and
  explains a bounded sample of VALIDATION engines only.
  The official FD002 test set is NEVER loaded or used.
- Computes global feature importance (mean |SHAP|) and local explanations
  for representative validation engines (best- and worst-predicted).
- Verifies numerical consistency: ``base_value + sum(shap) == prediction``.
- Persists model version/algorithm, dataset fingerprint, feature names,
  sample selection, random seed, SHAP version, scaled + raw feature values,
  SHAP values, metadata, and limitations to JSON.

Feature-space note
------------------
SHAP values are computed in the SCALED model-input space (median-imputed,
then StandardScaler-transformed). Feature names are the engineered causal
sensor features (``_lag1``, ``_diff1``, ``_rollmean5``, ``_rollstd5``,
``_slope5`` suffixes). Values are standardised, NOT original sensor units.

Causation disclaimer
--------------------
SHAP attributions reflect learned correlations in the NASA FD002 training
data. They DO NOT establish causation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPLAIN_DIR = REPORTS_DIR / "explainability"
DEFAULT_OUTPUT = EXPLAIN_DIR / "fd002_rul_shap_summary.json"

SELECTED_MODEL_ARTIFACT = "fd002_rul_cp2_selected_v1.pkl"
CAUSATION_DISCLAIMER = (
    "SHAP values show how each feature pushes the model prediction higher or "
    "lower for a specific engine. They reflect correlations learned from the "
    "NASA C-MAPSS FD002 simulated training data and DO NOT establish "
    "causation."
)
FEATURE_SPACE_NOTE = (
    "SHAP values and feature values are in the SCALED model-input space "
    "(median-imputed, then StandardScaler-transformed). They are standardised "
    "values, NOT original sensor units. Feature names are engineered causal "
    "sensor features (_lag1, _diff1, _rollmean5, _rollstd5, _slope5) over the "
    "21 FD002 sensors plus the operating-condition cluster column."
)


# ---------------------------------------------------------------------------
# SHAP availability
# ---------------------------------------------------------------------------
def shap_available() -> bool:
    """Return True if SHAP can be imported."""
    try:
        import shap  # noqa: F401

        return True
    except Exception:
        return False


def shap_version() -> str:
    """Return the installed SHAP version string, or 'not-installed'."""
    try:
        import shap

        return str(getattr(shap, "__version__", "unknown"))
    except Exception:
        return "not-installed"


# ---------------------------------------------------------------------------
# Configuration & result containers
# ---------------------------------------------------------------------------
@dataclass
class Fd002ExplainerConfig:
    """Configuration for FD002 RUL SHAP explanation generation."""

    background_size: int = 100
    n_local_per_group: int = 6
    random_seed: int = 42


@dataclass
class Fd002LocalExplanation:
    """A single prediction explanation (one validation engine's last cycle)."""

    unit_id: int
    cycle: int
    prediction: float
    base_value: float
    absolute_error: float
    shap_values: dict[str, float]
    feature_values_scaled: dict[str, float]
    feature_values_raw: dict[str, float]
    top_contributions: list[dict[str, Any]]
    consistency_max_abs_error: float


@dataclass
class Fd002ExplanationResult:
    """Full explanation artefact, serialisable to JSON."""

    model_version: str
    model_algorithm: str
    dataset_fingerprint: dict[str, str]
    feature_names: list[str]
    n_features: int
    explainer_type: str
    model_output: str
    background_size: int
    n_validation_rows: int
    n_validation_engines: int
    global_importance: list[dict[str, Any]]
    local_explanations: list[Fd002LocalExplanation]
    consistency: dict[str, Any]
    shap_version: str
    feature_space_note: str
    causation_disclaimer: str
    limitations: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Artifact / data loading
# ---------------------------------------------------------------------------
def _load_fd002_selected_artifact() -> Any:
    """Load the CP2-selected FD002 RUL artefact, aliasing __main__ dataclasses.

    The artefact is pickled under its importable-module name
    (``aviation_mro.models.fd002_candidates.FD002SelectionArtifacts``). The
    __main__ aliasing below mirrors the FD001 explainer and guards against
    any legacy __main__-pickled artefacts.
    """
    import joblib

    import __main__
    from aviation_mro.models.fd002_candidates import FD002SelectionArtifacts

    path = MODELS_DIR / SELECTED_MODEL_ARTIFACT
    if not path.exists():
        raise FileNotFoundError(f"CP2-selected FD002 RUL artefact not found: {path}")

    if not hasattr(__main__, "FD002SelectionArtifacts"):
        setattr(__main__, "FD002SelectionArtifacts", FD002SelectionArtifacts)  # noqa: B010
    return joblib.load(path)


def _load_fd002_cp2_card() -> dict[str, Any]:
    """Load the CP2 model card (source of fingerprints + selected model name)."""
    path = REPORTS_DIR / "model_card_fd002_cp2.json"
    if not path.exists():
        raise FileNotFoundError(f"CP2 model card not found: {path}")
    with open(path, encoding="utf-8") as fh:
        card: dict[str, Any] = json.load(fh)
        return card


def _reconstruct_features(artifact: Any) -> dict[str, Any]:
    """Reconstruct train/validation feature frames using the CP1/CP2 pipeline.

    The official FD002 test set is never loaded (``prepare_fd002_model_data``
    reads only ``train_FD002.txt``).
    """
    from aviation_mro.models.fd002_baseline import FD002BaselineConfig, prepare_fd002_model_data

    config = FD002BaselineConfig()  # seed 42, cap 125, val_fraction 0.2
    data = prepare_fd002_model_data(PROJECT_ROOT / "data" / "raw" / "fd002", config)

    feature_names = list(artifact.feature_names)
    train_df: pd.DataFrame = data["train_df"]
    val_df: pd.DataFrame = data["val_df"]
    # Align the model-input columns exactly to the trained model's feature
    # order, but keep cycle/rul_capped on val_df for error computation.
    train_df = train_df[feature_names]
    return {
        "train_df": train_df,
        "val_df": val_df,
        "train_engine_ids": data["train_engine_ids"],
        "val_engine_ids": data["val_engine_ids"],
    }


def _transform_features(artifact: Any, df: pd.DataFrame) -> np.ndarray:
    """Apply the fitted imputer + scaler to a feature DataFrame.

    Passing a DataFrame preserves feature names for the imputer and avoids
    spurious sklearn warnings.
    """
    imputed = artifact.imputer.transform(df)
    return np.asarray(artifact.scaler.transform(imputed), dtype=float)


# ---------------------------------------------------------------------------
# Core explanation logic
# ---------------------------------------------------------------------------
def _select_local_engines(unit_ids: list[int], abs_errors: np.ndarray, per_group: int) -> list[int]:
    """Pick best- and worst-predicted validation engines for local explanation."""
    order = np.argsort(abs_errors)
    best = [unit_ids[i] for i in order[:per_group]]
    worst = [unit_ids[i] for i in order[-per_group:]]
    seen: set[int] = set()
    selected: list[int] = []
    for uid in best + worst:
        if uid not in seen:
            seen.add(uid)
            selected.append(uid)
    return selected


def run(cfg: Fd002ExplainerConfig | None = None) -> Fd002ExplanationResult:
    """Compute SHAP explanations and return the result object.

    Raises a clear error if SHAP is unavailable or required artefacts are
    missing. Does not modify the model, model card, or evaluation metrics.
    Never loads the official FD002 test set.
    """
    cfg = cfg or Fd002ExplainerConfig()

    if not shap_available():
        raise RuntimeError(
            "SHAP is not installed. Install shap==0.54.1 before running FD002 RUL explanations."
        )

    import shap

    artifact = _load_fd002_selected_artifact()
    card = _load_fd002_cp2_card()
    data = _reconstruct_features(artifact)
    feature_names: list[str] = list(artifact.feature_names)

    train_df: pd.DataFrame = data["train_df"]
    val_df: pd.DataFrame = data["val_df"]

    X_train_scaled = _transform_features(artifact, train_df[feature_names])
    X_val_scaled = _transform_features(artifact, val_df[feature_names])

    # Deterministic background sample of training engines.
    rng = np.random.RandomState(cfg.random_seed)
    bg_n = min(cfg.background_size, len(X_train_scaled))
    bg_idx = rng.choice(len(X_train_scaled), size=bg_n, replace=False)
    background = X_train_scaled[bg_idx]

    explainer = shap.TreeExplainer(
        artifact.selected_model,
        data=background,
        model_output="raw",
        feature_perturbation="tree_path_dependent",  # exact, additive for trees
    )
    expected_value = float(np.asarray(explainer.expected_value).ravel()[0])

    shap_values = np.asarray(
        explainer.shap_values(X_val_scaled, check_additivity=False), dtype=float
    )
    predictions = np.asarray(artifact.selected_model.predict(X_val_scaled), dtype=float)

    # Raw (unscaled) engineered feature values for display/provenance.
    raw_engineered = val_df[feature_names].astype(float)

    y_true = val_df["rul_capped"].to_numpy(dtype=float)
    abs_errors = np.abs(predictions - y_true)

    unit_ids = [int(u) for u in val_df["unit_id"].to_numpy()]
    cycles = [int(c) for c in val_df["cycle"].to_numpy()]

    # Global importance: mean |SHAP| across all validation rows.
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1]
    global_importance = [
        {
            "rank": int(rank + 1),
            "feature": feature_names[idx],
            "mean_abs_shap": round(float(mean_abs[idx]), 6),
        }
        for rank, idx in enumerate(order)
    ]

    # Local explanations for a representative subset of validation engines.
    selected_units = _select_local_engines(unit_ids, abs_errors, cfg.n_local_per_group)
    unit_to_row = {uid: i for i, uid in enumerate(unit_ids)}

    local: list[Fd002LocalExplanation] = []
    consistency_errors: list[float] = []
    for uid in selected_units:
        i = unit_to_row[uid]
        sv = shap_values[i]
        pred = float(predictions[i])
        reconstructed = expected_value + float(np.sum(sv))
        row_err = abs(reconstructed - pred)
        consistency_errors.append(row_err)

        contrib_order = np.argsort(np.abs(sv))[::-1]
        top = [
            {
                "feature": feature_names[j],
                "shap_value": round(float(sv[j]), 6),
                "direction": "increases" if sv[j] >= 0 else "decreases",
            }
            for j in contrib_order[:10]
        ]

        local.append(
            Fd002LocalExplanation(
                unit_id=uid,
                cycle=cycles[i],
                prediction=round(pred, 4),
                base_value=round(expected_value, 4),
                absolute_error=round(float(abs_errors[i]), 4),
                shap_values={
                    feature_names[j]: round(float(sv[j]), 6) for j in range(len(feature_names))
                },
                feature_values_scaled={
                    feature_names[j]: round(float(X_val_scaled[i, j]), 6)
                    for j in range(len(feature_names))
                },
                feature_values_raw={
                    feature_names[j]: round(float(np.asarray(raw_engineered.iloc[i, j]).item()), 6)
                    for j in range(len(feature_names))
                },
                top_contributions=top,
                consistency_max_abs_error=round(float(row_err), 8),
            )
        )

    max_consistency_error = float(max(consistency_errors)) if consistency_errors else 0.0
    consistency = {
        "method": "base_value + sum(shap_values) == prediction",
        "tolerance": 1e-3,
        "max_abs_error": max_consistency_error,
        "n_checked": len(consistency_errors),
        "passed": bool(max_consistency_error < 1e-3),
    }

    return Fd002ExplanationResult(
        model_version="fd002_rul_cp2_selected_v1",
        model_algorithm=type(artifact.selected_model).__name__,
        dataset_fingerprint=dict(card.get("dataset_fingerprint", {}) or {}),
        feature_names=feature_names,
        n_features=len(feature_names),
        explainer_type=type(explainer).__name__,
        model_output="raw",
        background_size=int(bg_n),
        n_validation_rows=int(len(val_df)),
        n_validation_engines=int(len(data["val_engine_ids"])),
        global_importance=global_importance,
        local_explanations=local,
        consistency=consistency,
        shap_version=shap_version(),
        feature_space_note=FEATURE_SPACE_NOTE,
        causation_disclaimer=CAUSATION_DISCLAIMER,
        limitations=[
            "FD002 has no official anomaly/fault labels; this module explains "
            "the RUL regression model only.",
            "SHAP values are in the scaled model-input space (standardised), "
            "not original sensor units.",
            "Correlations do not imply causation.",
            "Background sample is a deterministic subset of training engines; "
            "local explanations use validation engines only.",
            "The official FD002 test set is never used for explanation.",
        ],
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def to_json_dict(result: Fd002ExplanationResult) -> dict[str, Any]:
    """Convert the result to a JSON-serialisable dict."""
    data = asdict(result)
    data["local_explanations"] = [asdict(local) for local in result.local_explanations]
    data["generated_by"] = "aviation_mro.explainability.fd002_rul_explainer"
    return data


def save(result: Fd002ExplanationResult, path: Path | None = None) -> Path:
    """Persist the explanation result to JSON."""
    path = path or DEFAULT_OUTPUT
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_json_dict(result), fh, indent=2)
    return path


def load(path: Path | None = None) -> dict[str, Any] | None:
    """Load a previously generated explanation summary, or None if absent."""
    path = path or DEFAULT_OUTPUT
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
            return data
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    """Generate and save FD002 RUL SHAP explanations (offline batch entry)."""
    if not shap_available():
        raise SystemExit("SHAP not installed. Install shap==0.54.1 to generate explanations.")
    result = run()
    path = save(result)
    if not result.consistency["passed"]:
        raise SystemExit(
            f"Consistency check failed: max_abs_error={result.consistency['max_abs_error']}"
        )
    _ = path


if __name__ == "__main__":
    main()
