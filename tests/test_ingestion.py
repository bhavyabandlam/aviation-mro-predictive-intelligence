"""Tests for the synthetic MRO generator + SQLite/Parquet integration.

Covers schema shape, primary/foreign-key integrity, synthetic labelling,
determinism, and end-to-end load into the SQLite business database with
Parquet exports (SRS v1.1 §5.3, FR-03; §10).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.config import load_data_sources  # noqa: E402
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

    def test_active_nasa_source_checksums_are_full_and_match_available_files(self) -> None:
        catalog = load_data_sources()["sources"]
        expected_fd001 = {
            "data/raw/fd001/train_FD001.txt": (
                "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8"
            ),
            "data/raw/fd001/test_FD001.txt": (
                "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851"
            ),
            "data/raw/fd001/RUL_FD001.txt": (
                "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca"
            ),
            "data/raw/fd001/readme.txt": (
                "4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b"
            ),
            "data/raw/fd001/Damage Propagation Modeling.pdf": (
                "e7aaef80c177333f400a4c1099fe76e67d244569b9397c937ec4cd3ed5b44a27"
            ),
        }
        actual_fd001 = {file["path"]: file["sha256"] for file in catalog["DS-01"]["files"]}
        assert actual_fd001 == expected_fd001

        for source_id in ("DS-01", "DS-08"):
            source = catalog[source_id]
            assert source["status"] == "active"
            assert isinstance(source["files"], list) and source["files"]
            if source_id == "DS-08":
                assert re.fullmatch(r"[0-9a-f]{64}", source["archive_sha256"])
            for entry in source["files"]:
                assert set(entry) == {"path", "sha256"}
                assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                file_path = PROJECT_ROOT / entry["path"]
                if file_path.is_file():
                    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
                    assert digest == entry["sha256"], entry["path"]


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
        configured_source_ids = set(load_data_sources()["sources"])
        assert set(sources["source_id"]) <= configured_source_ids
        ingestion_runs = db.read_table("ingestion_runs")
        assert set(ingestion_runs["source_id"]) <= configured_source_ids
        assert all(
            re.fullmatch(r"[0-9a-f]{64}", checksum) for checksum in ingestion_runs["checksum"]
        )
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
