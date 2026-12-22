"""Pytest configuration and shared fixtures for aviation-mro tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aviation_mro.features.rul_features import FeatureConfig


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--run-integration`` flag.

    Integration tests train models on the full FD001 dataset and take many
    minutes; they are opt-in so the default suite stays fast.
    """
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="run integration tests that train models on the real FD001 dataset (slow)",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``integration`` marker."""
    config.addinivalue_line(
        "markers",
        "integration: test trains a model on the real FD001 dataset "
        "(slow; opt-in via --run-integration)",
    )


def _published_fd002_present(project_root: Path) -> bool:
    """True when a published FD002 processed version exists locally."""
    try:
        from aviation_mro.persistence.fd002_parquet import current_version_dir

        current_version_dir(project_root / "data" / "processed" / "fd002")
    except (FileNotFoundError, ImportError):
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip slow integration tests and tests whose gitignored data is absent.

    Skips are explicit (``SKIPPED`` with a reason), never silent. When the
    required raw NASA data / published artifacts are present (local full-data
    runs, or CI steps that provision synthetic processed artifacts) the tests
    run unchanged with all assertions intact.
    """
    project_root = Path(__file__).resolve().parents[1]
    raw_fd002 = (project_root / "data" / "raw" / "fd002" / "train_FD002.txt").exists()
    zip_fd002 = (
        project_root
        / "data"
        / "raw"
        / "extracted"
        / "6. Turbofan Engine Degradation Simulation Data Set"
        / "CMAPSSData.zip"
    ).exists()
    published_fd002 = _published_fd002_present(project_root)
    demand_parquet = project_root / "data" / "processed" / "maintenance_demand.parquet"
    inventory_parquet = project_root / "data" / "processed" / "inventory_data.parquet"
    fd001_raw = (project_root / "data" / "raw" / "fd001" / "train_FD001.txt").exists()
    models_dir = project_root / "models"
    rul_model = (models_dir / "baseline_rul_model_v2.pkl").exists() or (
        models_dir / "baseline_rul_model.pkl"
    ).exists()
    fd002_cp2_model = (models_dir / "fd002_rul_cp2_selected_v1.pkl").exists()
    fd002_anomaly_model = (models_dir / "fd002_anomaly_v1.pkl").exists()
    any_model_pkl = models_dir.exists() and any(models_dir.glob("*.pkl"))

    fd002_raw_reason = "requires local NASA FD002 raw data (gitignored); provision data/raw/fd002"
    fd002_zip_reason = (
        "requires local NASA FD002 archive (gitignored); provision data/raw/extracted"
    )
    demand_reason = (
        "requires synthetic maintenance_demand.parquet; run "
        "python -m aviation_mro.analytics.forecasting.data_prep"
    )
    inventory_reason = (
        "requires synthetic inventory_data.parquet; run "
        "python -m aviation_mro.analytics.inventory.data_prep"
    )
    rul_model_reason = "requires trained RUL model artefact under models/ (gitignored)"
    fd002_cp2_model_reason = "requires FD002 CP2 selected model artefact under models/ (gitignored)"
    fd002_anomaly_model_reason = "requires FD002 anomaly model artefact under models/ (gitignored)"
    fd001_raw_reason = "requires local NASA FD001 raw data (gitignored); provision data/raw/fd001"

    for item in items:
        if "integration" in item.keywords and not config.getoption("--run-integration"):
            item.add_marker(
                pytest.mark.skip(
                    reason="integration test (trains on real FD001 data); "
                    "run with --run-integration"
                )
            )
            continue

        filename = item.path.name
        if filename == "test_fd002_ingestion.py" and not zip_fd002:
            item.add_marker(pytest.mark.skip(reason=fd002_zip_reason))
        elif filename in {"test_fd002_normalization.py", "test_fd002_publication.py"}:
            if not raw_fd002:
                item.add_marker(pytest.mark.skip(reason=fd002_raw_reason))
        elif filename in {"test_fd002_parquet.py", "test_fd002_leakage.py"}:
            if not published_fd002:
                item.add_marker(
                    pytest.mark.skip(reason="requires published FD002 processed data (gitignored)")
                )
        elif filename == "test_dashboard.py" and item.name == "test_maintenance_demand_schema":
            if not demand_parquet.exists():
                item.add_marker(pytest.mark.skip(reason=demand_reason))
        elif filename == "test_dashboard.py" and item.name == "test_inventory_data_schema":
            if not inventory_parquet.exists():
                item.add_marker(pytest.mark.skip(reason=inventory_reason))
        elif (
            filename == "test_forecasting_multi_target.py"
            and item.name
            in {
                "test_run_pipeline_for_each_target",
                "test_pipeline_saves_per_target_models",
                "test_seasonal_naive_better_than_naive",
                "test_results_have_required_metrics",
            }
            and not demand_parquet.exists()
        ):
            item.add_marker(pytest.mark.skip(reason=demand_reason))
        elif (
            filename == "test_explainability.py"
            and item.name
            in {
                "test_explainer_matches_model",
                "test_artifact_card_result_order_match",
                "test_reconstruction_matches_artifact_order",
                "test_global_consistency_passed",
                "test_local_base_plus_shap_equals_prediction",
                "test_global_importance_sorted_and_finite",
                "test_metadata_present",
                "test_local_explanations_have_feature_values",
                "test_json_roundtrip",
            }
            and not rul_model
        ):
            item.add_marker(pytest.mark.skip(reason=rul_model_reason))
        elif (
            filename == "test_fd002_explainability.py"
            and item.name != "test_shap_available_and_version"
            and not fd002_cp2_model
        ):
            item.add_marker(pytest.mark.skip(reason=fd002_cp2_model_reason))
        elif (
            filename == "test_baseline.py"
            and item.name == "test_dataset_fingerprint_returns_dict"
            and not fd001_raw
        ):
            item.add_marker(pytest.mark.skip(reason=fd001_raw_reason))
        elif (
            filename == "test_model_registry_service.py"
            and item.name
            in {
                "test_training_date_from_file_mtime_not_invented",
                "test_artifact_paths_point_to_real_files",
            }
            and not any_model_pkl
        ):
            item.add_marker(pytest.mark.skip(reason=rul_model_reason))
        elif (
            filename == "test_model_registry_service.py"
            and item.name == "test_fd002_rul_v1_has_real_metrics_and_features"
            and not fd002_cp2_model
        ):
            item.add_marker(pytest.mark.skip(reason=fd002_cp2_model_reason))
        elif (
            filename == "test_model_registry_service.py"
            and item.name == "test_fd002_anomaly_v1_has_real_stats_and_caveats"
            and not fd002_anomaly_model
        ):
            item.add_marker(pytest.mark.skip(reason=fd002_anomaly_model_reason))


# Column names matching the FD001 dataset
COLUMNS = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]


@pytest.fixture(scope="session")
def constant_sensors() -> list[str]:
    """Sensors identified as constant (zero variance) in EDA."""
    return ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]


@pytest.fixture(scope="session")
def informative_sensors() -> list[str]:
    """Sensors that vary with degradation (non-constant)."""
    return [
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_6",
        "sensor_7",
        "sensor_8",
        "sensor_9",
        "sensor_11",
        "sensor_12",
        "sensor_13",
        "sensor_14",
        "sensor_15",
        "sensor_17",
        "sensor_20",
        "sensor_21",
    ]


@pytest.fixture(scope="function")
def synthetic_train_data() -> pd.DataFrame:
    """Create small synthetic train data for unit testing.

    3 engines, varying life lengths, with known degradation trends.
    """
    np.random.seed(42)
    rows = []

    # Engine 1: 10 cycles, sensor_3 increases by ~0.5 per cycle
    for cycle in range(1, 11):
        rows.append(
            {
                "unit_id": 1,
                "cycle": cycle,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,  # constant
                "sensor_2": 640.0 + 0.1 * cycle + np.random.normal(0, 0.05),
                "sensor_3": 1580.0 + 0.5 * cycle + np.random.normal(0, 0.1),  # strong trend
                "sensor_4": 1400.0 - 0.2 * cycle + np.random.normal(0, 0.1),
                "sensor_5": 14.62,  # constant
                "sensor_6": 21.61 + np.random.normal(0, 0.01),
                "sensor_7": 550.0 - 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_8": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_9": 9040.0 - 0.3 * cycle + np.random.normal(0, 1.0),
                "sensor_10": 1.30,  # constant
                "sensor_11": 47.0 - 0.02 * cycle + np.random.normal(0, 0.05),
                "sensor_12": 520.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_13": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_14": 8130.0 + 0.2 * cycle + np.random.normal(0, 1.0),
                "sensor_15": 8.4 + np.random.normal(0, 0.01),
                "sensor_16": 0.03,  # constant
                "sensor_17": 390.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_18": 2388.0,  # constant
                "sensor_19": 100.0,  # constant
                "sensor_20": 39.0 - 0.01 * cycle + np.random.normal(0, 0.05),
                "sensor_21": 23.4 + np.random.normal(0, 0.01),
            }
        )

    # Engine 2: 8 cycles, different starting point
    for cycle in range(1, 9):
        rows.append(
            {
                "unit_id": 2,
                "cycle": cycle,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,
                "sensor_2": 642.0 + 0.1 * cycle + np.random.normal(0, 0.05),
                "sensor_3": 1585.0 + 0.5 * cycle + np.random.normal(0, 0.1),
                "sensor_4": 1395.0 - 0.2 * cycle + np.random.normal(0, 0.1),
                "sensor_5": 14.62,
                "sensor_6": 21.61 + np.random.normal(0, 0.01),
                "sensor_7": 552.0 - 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_8": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_9": 9050.0 - 0.3 * cycle + np.random.normal(0, 1.0),
                "sensor_10": 1.30,
                "sensor_11": 47.5 - 0.02 * cycle + np.random.normal(0, 0.05),
                "sensor_12": 522.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_13": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_14": 8140.0 + 0.2 * cycle + np.random.normal(0, 1.0),
                "sensor_15": 8.4 + np.random.normal(0, 0.01),
                "sensor_16": 0.03,
                "sensor_17": 392.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_18": 2388.0,
                "sensor_19": 100.0,
                "sensor_20": 39.2 - 0.01 * cycle + np.random.normal(0, 0.05),
                "sensor_21": 23.5 + np.random.normal(0, 0.01),
            }
        )

    # Engine 3: 12 cycles
    for cycle in range(1, 13):
        rows.append(
            {
                "unit_id": 3,
                "cycle": cycle,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,
                "sensor_2": 638.0 + 0.1 * cycle + np.random.normal(0, 0.05),
                "sensor_3": 1575.0 + 0.5 * cycle + np.random.normal(0, 0.1),
                "sensor_4": 1405.0 - 0.2 * cycle + np.random.normal(0, 0.1),
                "sensor_5": 14.62,
                "sensor_6": 21.61 + np.random.normal(0, 0.01),
                "sensor_7": 548.0 - 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_8": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_9": 9030.0 - 0.3 * cycle + np.random.normal(0, 1.0),
                "sensor_10": 1.30,
                "sensor_11": 46.5 - 0.02 * cycle + np.random.normal(0, 0.05),
                "sensor_12": 518.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_13": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_14": 8120.0 + 0.2 * cycle + np.random.normal(0, 1.0),
                "sensor_15": 8.4 + np.random.normal(0, 0.01),
                "sensor_16": 0.03,
                "sensor_17": 388.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_18": 2388.0,
                "sensor_19": 100.0,
                "sensor_20": 38.8 - 0.01 * cycle + np.random.normal(0, 0.05),
                "sensor_21": 23.3 + np.random.normal(0, 0.01),
            }
        )

    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture(scope="function")
def synthetic_test_data() -> pd.DataFrame:
    """Create small synthetic test data (truncated trajectories)."""
    np.random.seed(123)
    rows = []

    # Engine 1: truncated at cycle 7 (true RUL = 3)
    for cycle in range(1, 8):
        rows.append(
            {
                "unit_id": 1,
                "cycle": cycle,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,
                "sensor_2": 640.0 + 0.1 * cycle + np.random.normal(0, 0.05),
                "sensor_3": 1580.0 + 0.5 * cycle + np.random.normal(0, 0.1),
                "sensor_4": 1400.0 - 0.2 * cycle + np.random.normal(0, 0.1),
                "sensor_5": 14.62,
                "sensor_6": 21.61 + np.random.normal(0, 0.01),
                "sensor_7": 550.0 - 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_8": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_9": 9040.0 - 0.3 * cycle + np.random.normal(0, 1.0),
                "sensor_10": 1.30,
                "sensor_11": 47.0 - 0.02 * cycle + np.random.normal(0, 0.05),
                "sensor_12": 520.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_13": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_14": 8130.0 + 0.2 * cycle + np.random.normal(0, 1.0),
                "sensor_15": 8.4 + np.random.normal(0, 0.01),
                "sensor_16": 0.03,
                "sensor_17": 390.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_18": 2388.0,
                "sensor_19": 100.0,
                "sensor_20": 39.0 - 0.01 * cycle + np.random.normal(0, 0.05),
                "sensor_21": 23.4 + np.random.normal(0, 0.01),
            }
        )

    # Engine 2: truncated at cycle 5 (true RUL = 3)
    for cycle in range(1, 6):
        rows.append(
            {
                "unit_id": 2,
                "cycle": cycle,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,
                "sensor_2": 642.0 + 0.1 * cycle + np.random.normal(0, 0.05),
                "sensor_3": 1585.0 + 0.5 * cycle + np.random.normal(0, 0.1),
                "sensor_4": 1395.0 - 0.2 * cycle + np.random.normal(0, 0.1),
                "sensor_5": 14.62,
                "sensor_6": 21.61 + np.random.normal(0, 0.01),
                "sensor_7": 552.0 - 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_8": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_9": 9050.0 - 0.3 * cycle + np.random.normal(0, 1.0),
                "sensor_10": 1.30,
                "sensor_11": 47.5 - 0.02 * cycle + np.random.normal(0, 0.05),
                "sensor_12": 522.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_13": 2388.0 + 0.05 * cycle + np.random.normal(0, 0.1),
                "sensor_14": 8140.0 + 0.2 * cycle + np.random.normal(0, 1.0),
                "sensor_15": 8.4 + np.random.normal(0, 0.01),
                "sensor_16": 0.03,
                "sensor_17": 392.0 + 0.1 * cycle + np.random.normal(0, 0.1),
                "sensor_18": 2388.0,
                "sensor_19": 100.0,
                "sensor_20": 39.2 - 0.01 * cycle + np.random.normal(0, 0.05),
                "sensor_21": 23.5 + np.random.normal(0, 0.01),
            }
        )

    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture(scope="function")
def synthetic_rul_data() -> pd.DataFrame:
    """True RUL values for synthetic test engines."""
    return pd.DataFrame(
        {
            "unit_id": [1, 2],
            "rul": [3, 3],  # cycles remaining after truncation
        }
    )


@pytest.fixture
def synthetic_fd001_split_loader(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_train_data: pd.DataFrame,
    synthetic_test_data: pd.DataFrame,
) -> None:
    """Provide deterministic raw-split equivalents to dashboard AppTests only."""
    from dashboard import data_loader as dl

    splits = {
        "train": synthetic_train_data,
        "test": synthetic_test_data,
    }

    def load_split(split: str) -> pd.DataFrame:
        if split not in splits:
            raise ValueError(f"Unsupported FD001 split: {split}")
        return splits[split].copy(deep=True)

    monkeypatch.setattr(dl, "load_fd001_split", load_split)


@pytest.fixture(scope="function")
def feature_config() -> FeatureConfig:
    """Default feature configuration for testing (cycle_norm disabled by default)."""
    return FeatureConfig(
        window_sizes=(3, 5),  # smaller windows for small synthetic data
        include_op_settings=True,
        include_cycle_norm=False,
        rul_cap=125,
        random_seed=42,
    )


@pytest.fixture(autouse=True)
def synthetic_fd001_dashboard_splits(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Keep dashboard EDA smoke tests independent of gitignored NASA files."""
    if request.node.name not in {
        "test_each_page_renders_via_navigation",
        "test_sensor_categories_and_findings_remain_visible",
    }:
        return

    from dashboard import data_loader

    random_state = np.random.get_state()
    try:
        splits = {
            "train": request.getfixturevalue("synthetic_train_data"),
            "test": request.getfixturevalue("synthetic_test_data"),
        }
    finally:
        np.random.set_state(random_state)

    def load_synthetic_split(split: str) -> pd.DataFrame:
        if split not in splits:
            raise ValueError(f"Unsupported FD001 split: {split}")
        return splits[split].copy()

    monkeypatch.setattr(data_loader, "load_fd001_split", load_synthetic_split, raising=False)
