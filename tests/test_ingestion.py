"""Tests for the synthetic MRO generator + SQLite/Parquet integration.

Covers schema shape, primary/foreign-key integrity, synthetic labelling,
determinism, and end-to-end load into the SQLite business database with
Parquet exports (SRS v1.1 §5.3, FR-03; §10).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion import (  # noqa: E402
    SyntheticConfig,
    SyntheticGenerator,
    build_business_database,
)
from aviation_mro.persistence import MRODatabase  # noqa: E402

EXPECTED_TABLES = {
    "technicians",
    "aircraft",
    "engines",
    "inventory_parts",
    "maintenance_orders",
    "inventory_transactions",
    "downtime_events",
}


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return SyntheticGenerator(SyntheticConfig(random_seed=42)).generate_all()


class TestGeneration:
    def test_all_tables_present(self, tables: dict[str, pd.DataFrame]) -> None:
        assert set(tables.keys()) == EXPECTED_TABLES

    def test_primary_keys_unique(self, tables: dict[str, pd.DataFrame]) -> None:
        pk = {
            "technicians": "technician_id",
            "aircraft": "aircraft_id",
            "engines": "engine_id",
            "inventory_parts": "part_id",
            "maintenance_orders": "work_order_id",
            "inventory_transactions": "transaction_id",
            "downtime_events": "downtime_id",
        }
        for name, col in pk.items():
            assert tables[name][col].is_unique, f"{name}.{col} not unique"

    def test_foreign_keys_valid(self, tables: dict[str, pd.DataFrame]) -> None:
        aircraft_ids = set(tables["aircraft"]["aircraft_id"])
        engine_ids = set(tables["engines"]["engine_id"])
        tech_ids = set(tables["technicians"]["technician_id"])
        part_ids = set(tables["inventory_parts"]["part_id"])
        order_ids = set(tables["maintenance_orders"]["work_order_id"])

        orders = tables["maintenance_orders"]
        assert set(orders["aircraft_id"]) <= aircraft_ids
        assert set(orders["technician_id"]) <= tech_ids
        assert set(orders["part_id"]) <= part_ids
        assert set(orders["engine_id"].dropna()) <= engine_ids

        txns = tables["inventory_transactions"]
        assert set(txns["part_id"]) <= part_ids
        assert set(txns["work_order_id"].dropna()) <= order_ids

        dt = tables["downtime_events"]
        assert set(dt["aircraft_id"]) <= aircraft_ids
        assert set(dt["work_order_id"].dropna()) <= order_ids
        engine_aircraft = dict(
            zip(tables["engines"]["engine_id"], tables["engines"]["aircraft_id"], strict=False)
        )
        for frame in (orders, dt):
            for row in frame.dropna(subset=["engine_id"]).itertuples():
                assert engine_aircraft[row.engine_id] == row.aircraft_id

    def test_every_generated_table_is_synthetic(self, tables: dict[str, pd.DataFrame]) -> None:
        for name, frame in tables.items():
            assert (frame["is_synthetic"] == 1).all(), name

    def test_required_fields_and_project_only_identifiers(
        self, tables: dict[str, pd.DataFrame]
    ) -> None:
        assert tables["aircraft"]["registration"].str.startswith("SYN-AIRFRAME-").all()
        assert tables["inventory_parts"]["part_number"].str.startswith("SYN-PART-").all()
        assert {
            "aircraft_type",
            "manufacturer",
            "manufacture_year",
            "operator_id",
            "status",
        } <= set(tables["aircraft"].columns)
        assert {
            "engine_model",
            "installation_date",
            "total_cycles",
            "total_flight_hours",
        } <= set(tables["engines"].columns)
        assert {
            "maintenance_type",
            "maintenance_category",
            "opened_at",
            "scheduled_at",
            "completed_at",
            "labour_cost",
            "material_cost",
            "total_cost",
        } <= set(tables["maintenance_orders"].columns)

    def test_generated_costs_and_transaction_stock_reconcile(
        self, tables: dict[str, pd.DataFrame]
    ) -> None:
        orders = tables["maintenance_orders"]
        assert (
            orders["total_cost"] == (orders["labour_cost"] + orders["material_cost"]).round(2)
        ).all()
        parts = tables["inventory_parts"].set_index("part_id")
        for part_id, group in tables["inventory_transactions"].groupby("part_id"):
            initial_stock = parts.loc[part_id, "current_stock"] - group["quantity"].sum()
            assert initial_stock >= 0
        downtime = tables["downtime_events"]
        actual_hours = (
            pd.to_datetime(downtime["end_at"], utc=True)
            - pd.to_datetime(downtime["start_at"], utc=True)
        ).dt.total_seconds() / 3600
        pd.testing.assert_series_equal(
            actual_hours.reset_index(drop=True),
            downtime["downtime_hours"].reset_index(drop=True),
            check_names=False,
            check_exact=False,
            atol=1e-8,
        )

    def test_deterministic(self) -> None:
        a = SyntheticGenerator(SyntheticConfig(random_seed=42)).generate_all()
        b = SyntheticGenerator(SyntheticConfig(random_seed=42)).generate_all()
        pd.testing.assert_frame_equal(a["aircraft"], b["aircraft"])
        pd.testing.assert_frame_equal(a["maintenance_orders"], b["maintenance_orders"])


class TestDatabaseIntegration:
    def test_build_business_database(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mro.db"
        out_dir = tmp_path / "synthetic"
        tables, manifest = build_business_database(db_path=db_path, out_dir=out_dir)

        assert manifest["is_synthetic"] is True
        assert manifest["random_seed"] == 42
        assert "data_dictionary" in manifest
        assert db_path.exists()

        db = MRODatabase(db_path)
        db.connect()
        assert db.connect().execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert db.foreign_key_violations() == []
        # All 7 business tables + registry tables exist and are populated.
        for name in EXPECTED_TABLES:
            assert db.count(name) == len(tables[name])
        # Lineage + source registry.
        assert db.count("ingestion_runs") == len(EXPECTED_TABLES)
        sources = db.read_table("data_sources")
        assert "SYN-MRO-BIZ" in set(sources["source_id"])
        db.close()

        # Parquet exports exist.
        for name in EXPECTED_TABLES:
            assert (out_dir / f"{name}.parquet").exists()
        assert (out_dir / "manifest.json").exists()
        assert (out_dir / "data_dictionary.json").exists()

    def test_sqlite_fk_enforced(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mro.db"
        build_business_database(db_path=db_path, out_dir=tmp_path / "s")
        db = MRODatabase(db_path)
        db.connect()
        # Every order's aircraft exists (FK integrity held at insert time).
        orphans = db.query(
            "SELECT COUNT(*) AS n FROM maintenance_orders o "
            "LEFT JOIN aircraft a ON o.aircraft_id = a.aircraft_id "
            "WHERE a.aircraft_id IS NULL"
        )
        assert orphans[0]["n"] == 0
        db.close()
