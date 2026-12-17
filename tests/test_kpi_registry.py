"""Tests for the central KPI registry (SRS v1.1 §11).

Covers KPI registration, lookup, all required fields (definition, formula,
unit, source, provenance, synthetic-data disclosure), and the full set of
§11 KPIs.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from aviation_mro.persistence import MRODatabase
from aviation_mro.services.kpi_registry import (
    KPIDefinition,
    KPIRegistry,
    get_kpi,
    register_all_kpis,
)

# All KPI IDs required by SRS §11
SRS_KPI_IDS = [
    "total_engines",
    "high_risk_engines",
    "mean_predicted_rul",
    "maintenance_expenditure",
    "completion_rate",
    "downtime_hours",
    "inventory_value",
    "stockout_risk",
    "technician_utilisation",
    "inventory_turnover",
]

# Additional financial KPIs from the existing code
FINANCIAL_KPI_IDS = [
    "cost_per_flight_hour",
    "maintenance_cost_pct_revenue",
]


@pytest.fixture
def kpi_db(tmp_path: Path) -> Iterator[MRODatabase]:
    db = MRODatabase(tmp_path / "kpi-test.sqlite")
    db.create_schema()
    conn = db.connect()
    conn.executemany(
        "INSERT INTO technicians "
        "(technician_id, shop_id, role, hourly_rate, available_hours, is_synthetic) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [("TECH-1", "SHOP-1", "Technician", 50, 2080, 1)],
    )
    conn.executemany(
        "INSERT INTO aircraft "
        "(aircraft_id, registration, aircraft_type, manufacturer, manufacture_year, "
        "operator_id, status, is_synthetic) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("AC-1", "SYN-AIRFRAME-0001", "Synthetic", "Synthetic", 2020, "SYN-OP", "ACTIVE", 1),
            ("AC-2", "SYN-AIRFRAME-0002", "Synthetic", "Synthetic", 2020, "SYN-OP", "ACTIVE", 1),
            ("AC-3", "SYN-AIRFRAME-0003", "Synthetic", "Synthetic", 2020, "SYN-OP", "ACTIVE", 0),
        ],
    )
    conn.executemany(
        "INSERT INTO engines "
        "(engine_id, aircraft_id, engine_model, installation_date, total_cycles, "
        "total_flight_hours, status, shop_id, part_family, is_synthetic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("ENG-1", "AC-1", "SYN-ENGINE", "2020-01-01", 100, 1000, "ACTIVE", "SHOP-1", "A", 1),
            ("ENG-2", "AC-2", "SYN-ENGINE", "2020-01-01", 100, 1000, "ACTIVE", "SHOP-1", "A", 1),
            ("ENG-3", "AC-3", "SYN-ENGINE", "2020-01-01", 100, 1000, "ACTIVE", "SHOP-1", "A", 0),
        ],
    )
    conn.executemany(
        "INSERT INTO inventory_parts "
        "(part_id, part_number, description, category, part_family, shop_id, current_stock, "
        "minimum_stock, unit_cost, lead_time_days, lead_time_std_days, demand_mean_weekly, "
        "demand_std_weekly, service_level_target, supplier_id, is_synthetic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "PART-1",
                "SYN-PART-00001",
                "Part 1",
                "A",
                "A",
                "SHOP-1",
                10,
                4,
                5,
                14,
                1,
                7,
                1,
                0.95,
                "SYN-SUP",
                1,
            ),
            (
                "PART-2",
                "SYN-PART-00002",
                "Part 2",
                "A",
                "A",
                "SHOP-1",
                20,
                2,
                2,
                7,
                1,
                1,
                1,
                0.95,
                "SYN-SUP",
                1,
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO maintenance_orders "
        "(work_order_id, aircraft_id, engine_id, technician_id, part_id, maintenance_type, "
        "maintenance_category, opened_at, scheduled_at, completed_at, labour_hours, labour_cost, "
        "material_cost, total_cost, status, downtime_hours, is_synthetic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "WO-1",
                "AC-1",
                "ENG-1",
                "TECH-1",
                "PART-1",
                "Repair",
                "A",
                "2024-01-02",
                None,
                "2024-01-02",
                10,
                500,
                100,
                100,
                "COMPLETED",
                3,
                1,
            ),
            (
                "WO-2",
                "AC-2",
                "ENG-2",
                "TECH-1",
                "PART-2",
                "Repair",
                "A",
                "2024-01-03",
                None,
                None,
                5,
                250,
                50,
                50,
                "OPEN",
                0,
                1,
            ),
            (
                "WO-3",
                "AC-1",
                "ENG-1",
                "TECH-1",
                "PART-1",
                "Repair",
                "A",
                "2024-02-01",
                None,
                None,
                5,
                250,
                20,
                20,
                "IN_PROGRESS",
                0,
                1,
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO inventory_transactions "
        "(transaction_id, part_id, work_order_id, transaction_date, transaction_type, "
        "quantity, unit_cost, is_synthetic) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("TX-1", "PART-1", "WO-1", "2024-01-02", "CONSUMPTION", -2, 5, 1),
            ("TX-2", "PART-1", None, "2024-01-03", "REPLENISHMENT", 4, 5, 1),
        ],
    )
    conn.execute(
        "INSERT INTO downtime_events "
        "(downtime_id, aircraft_id, engine_id, work_order_id, start_at, end_at, "
        "downtime_hours, downtime_reason, estimated_cost_per_hour, is_synthetic) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "DOWN-1",
            "AC-1",
            "ENG-1",
            "WO-1",
            "2024-01-02T00:00:00",
            "2024-01-02T03:00:00",
            3,
            "Repair",
            0,
            1,
        ),
    )
    conn.executemany(
        "INSERT INTO engine_predictions "
        "(prediction_id, engine_id, model_name, model_version, predicted_rul, actual_rul, "
        "prediction_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("PRED-1", "ENG-1", "test", "1", 10, None, "2024-01-02"),
            ("PRED-2", "ENG-2", "test", "1", 40, None, "2024-01-03"),
            ("PRED-3", "ENG-1", "test", "1", 30, None, "2024-02-01"),
            ("PRED-4", "ENG-3", "test", "1", 1, None, "2024-01-02"),
        ],
    )
    conn.execute(
        "INSERT INTO anomaly_results "
        "(result_id, engine_id, model_name, anomaly_score, is_anomaly, threshold, run_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ANOM-1", "ENG-2", "test", -0.2, 1, -0.1, "2024-01-03"),
    )
    conn.commit()
    yield db
    db.close()


class TestKPIRegistryRegistration:
    """Tests for KPI registration and lookup."""

    def test_register_all_creates_srs_kpis(self) -> None:
        """register_all_kpis() creates all SRS §11 KPIs."""
        registry = register_all_kpis()
        registered_ids = {k.kpi_id for k in registry.list()}
        for kpi_id in SRS_KPI_IDS:
            assert kpi_id in registered_ids, f"Missing SRS KPI: {kpi_id}"

    def test_register_all_creates_financial_kpis(self) -> None:
        """register_all_kpis() creates financial KPIs."""
        registry = register_all_kpis()
        registered_ids = {k.kpi_id for k in registry.list()}
        for kpi_id in FINANCIAL_KPI_IDS:
            assert kpi_id in registered_ids, f"Missing financial KPI: {kpi_id}"

    def test_get_kpi_returns_definition(self) -> None:
        """get_kpi() returns the correct KPIDefinition."""
        registry = KPIRegistry()
        kpi = registry.get("total_engines")
        assert kpi is not None
        assert kpi.name == "Total Engines"
        assert kpi.unit == "engines"

    def test_get_kpi_unknown_returns_none(self) -> None:
        """get_kpi() returns None for unknown KPI ID."""
        registry = KPIRegistry()
        assert registry.get("nonexistent_kpi") is None

    def test_list_returns_all_registered(self) -> None:
        """list() returns all registered KPIs."""
        registry = KPIRegistry()
        kpis = registry.list()
        assert len(kpis) >= len(SRS_KPI_IDS)


class TestKPIFieldCompleteness:
    """Tests that every KPI has all required fields."""

    def test_every_kpi_has_definition(self) -> None:
        """Every KPI has a non-empty definition."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.definition, f"KPI {kpi.kpi_id} missing definition"

    def test_every_kpi_has_formula(self) -> None:
        """Every KPI has a non-empty formula."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.formula, f"KPI {kpi.kpi_id} missing formula"

    def test_every_kpi_has_unit(self) -> None:
        """Every KPI has a non-empty unit."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.unit, f"KPI {kpi.kpi_id} missing unit"

    def test_every_kpi_has_data_source(self) -> None:
        """Every KPI has a non-empty data source."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.data_source, f"KPI {kpi.kpi_id} missing data source"

    def test_every_kpi_has_provenance(self) -> None:
        """Every KPI has non-empty provenance."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.provenance, f"KPI {kpi.kpi_id} missing provenance"

    def test_every_kpi_has_null_policy(self) -> None:
        """Every KPI has a non-empty null policy."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.null_policy, f"KPI {kpi.kpi_id} missing null policy"

    def test_every_kpi_has_synthetic_disclosure(self) -> None:
        """Every KPI has a synthetic-data disclosure."""
        registry = KPIRegistry()
        for kpi in registry.list():
            assert kpi.synthetic_disclosure, f"KPI {kpi.kpi_id} missing synthetic disclosure"
            assert "synthetic" in kpi.synthetic_disclosure.lower(), (
                f"KPI {kpi.kpi_id} disclosure does not mention synthetic"
            )


class TestIndividualKPIs:
    """Tests for specific KPI definitions."""

    def test_total_engines_fields(self) -> None:
        """total_engines KPI has correct fields."""
        kpi = get_kpi("total_engines")
        assert kpi is not None
        assert kpi.unit == "engines"
        assert "COUNT(DISTINCT engine_id)" in kpi.formula
        assert "synthetic MRO" in kpi.data_source

    def test_mean_predicted_rul_fields(self) -> None:
        """mean_predicted_rul KPI has correct fields."""
        kpi = get_kpi("mean_predicted_rul")
        assert kpi is not None
        assert kpi.unit == "cycles"
        assert "AVG(predicted_rul" in kpi.formula

    def test_maintenance_expenditure_fields(self) -> None:
        """maintenance_expenditure KPI has correct fields."""
        kpi = get_kpi("maintenance_expenditure")
        assert kpi is not None
        assert kpi.unit == "USD"
        assert "SUM(total_cost" in kpi.formula

    def test_completion_rate_fields(self) -> None:
        """completion_rate KPI has correct fields."""
        kpi = get_kpi("completion_rate")
        assert kpi is not None
        assert kpi.unit == "%"

    def test_inventory_turnover_fields(self) -> None:
        """inventory_turnover KPI has correct fields."""
        kpi = get_kpi("inventory_turnover")
        assert kpi is not None
        assert kpi.unit == "times/year"

    def test_cost_per_flight_hour_fields(self) -> None:
        """cost_per_flight_hour KPI has correct fields."""
        kpi = get_kpi("cost_per_flight_hour")
        assert kpi is not None
        assert kpi.unit == "USD/flight_hour"
        assert "Total Annual Maintenance Cost" in kpi.formula


class TestKPIRegistryToDict:
    """Tests for KPI registry serialization."""

    def test_to_dict_returns_all_kpis(self) -> None:
        """to_dict() returns all KPIs as dictionaries."""
        registry = KPIRegistry()
        result = registry.to_dict()
        assert isinstance(result, dict)
        assert len(result) >= len(SRS_KPI_IDS)
        for kpi_id in SRS_KPI_IDS:
            assert kpi_id in result
            entry = result[kpi_id]
            assert "name" in entry
            assert "definition" in entry
            assert "formula" in entry
            assert "unit" in entry
            assert "data_source" in entry
            assert "provenance" in entry
            assert "null_policy" in entry
            assert "synthetic_disclosure" in entry
            assert "assumptions" in entry
            assert "example_value" in entry

    def test_register_is_idempotent(self) -> None:
        """Registering the same KPI twice replaces rather than duplicates."""
        registry = KPIRegistry()
        initial_count = len(registry.list())

        kpi = KPIDefinition(
            kpi_id="total_engines",
            name="Updated Total Engines",
            definition="Updated definition",
            formula="COUNT(DISTINCT engine_id)",
            unit="engines",
            data_source="test",
            provenance="test provenance",
            null_policy="Returns 0",
            synthetic_disclosure="Synthetic data",
        )
        registry.register(kpi)
        assert len(registry.list()) == initial_count
        updated = registry.get("total_engines")
        assert updated is not None
        assert updated.name == "Updated Total Engines"


class TestKPICalculations:
    def test_all_srs_kpis_calculate_from_sqlite(self, kpi_db: MRODatabase) -> None:
        registry = KPIRegistry()
        window = {"start_date": "2024-01-02", "end_date": "2024-02-01"}

        assert registry.calculate("total_engines", kpi_db) == 2
        assert registry.calculate("high_risk_engines", kpi_db, **window) == 2
        assert registry.calculate("mean_predicted_rul", kpi_db, **window) == pytest.approx(80 / 3)
        assert registry.calculate("maintenance_expenditure", kpi_db, **window) == 150
        assert registry.calculate("completion_rate", kpi_db, **window) == pytest.approx(100 / 3)
        assert registry.calculate("downtime_hours", kpi_db, **window) == pytest.approx(3)
        assert registry.calculate("inventory_value", kpi_db) == 90
        assert registry.calculate("stockout_risk", kpi_db) == 1
        assert registry.calculate(
            "technician_utilisation",
            kpi_db,
            start_date="2024-01-02",
            end_date="2024-02-01",
        ) == pytest.approx(20 / (2080 * 31 / 365.25) * 100)
        assert registry.calculate("inventory_turnover", kpi_db) == pytest.approx(10 / 85)

    def test_date_window_and_empty_prediction_policy(self, kpi_db: MRODatabase) -> None:
        registry = KPIRegistry()
        assert (
            registry.calculate(
                "maintenance_expenditure",
                kpi_db,
                start_date="2024-01-01",
                end_date="2024-01-31",
            )
            == 150
        )
        assert (
            registry.calculate(
                "mean_predicted_rul",
                kpi_db,
                start_date="2025-01-01",
                end_date="2025-01-31",
            )
            is None
        )
        assert registry.calculate("completion_rate", kpi_db, start_date="2025-01-01") == 0

    def test_metadata_has_windows_and_no_demo_values(self) -> None:
        registry = KPIRegistry()
        for kpi_id in SRS_KPI_IDS:
            definition = registry.get(kpi_id)
            assert definition is not None
            assert definition.time_window
            assert definition.example_value is None
            assert registry.to_dict()[kpi_id]["time_window"] == definition.time_window
            assert registry.to_dict()[kpi_id]["example_value"] is None

    def test_synthetic_ids_and_foreign_key_enforcement(self, kpi_db: MRODatabase) -> None:
        assert all(
            row["registration"].startswith("SYN-AIRFRAME-")
            for row in kpi_db.query("SELECT registration FROM aircraft")
        )
        assert (
            kpi_db.query("SELECT COUNT(*) AS count FROM engines WHERE is_synthetic = 1")[0]["count"]
            == 2
        )
        assert kpi_db.connect().execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            kpi_db.connect().execute(
                "INSERT INTO inventory_transactions "
                "(transaction_id, part_id, transaction_date, transaction_type, quantity, "
                "unit_cost) "
                "VALUES ('BAD-TX', 'NO-SUCH-PART', '2024-01-01', 'CONSUMPTION', -1, 1)"
            )

    def test_inventory_turnover_rejects_unsupported_date_range(self, kpi_db: MRODatabase) -> None:
        with pytest.raises(ValueError, match="complete transaction ledger"):
            KPIRegistry().calculate("inventory_turnover", kpi_db, start_date="2024-01-01")
