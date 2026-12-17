"""SQLite schema for the Aviation MRO business-data layer (SRS v1.1 §10).

All generated MRO entities include ``is_synthetic``. Foreign keys are
enforced by each :class:`MRODatabase` connection.
"""

from __future__ import annotations

# Ordered list of table names (creation order respects FK dependencies).
TABLE_NAMES: list[str] = [
    "data_sources",
    "technicians",
    "aircraft",
    "engines",
    "inventory_parts",
    "maintenance_orders",
    "inventory_transactions",
    "downtime_events",
    "ingestion_runs",
    "engine_predictions",
    "anomaly_results",
    "model_registry",
    "experiments",
]

# Table -> CREATE statement. Types: TEXT, INTEGER, REAL.
TABLE_DDL: dict[str, str] = {
    "data_sources": """
        CREATE TABLE IF NOT EXISTS data_sources (
            source_id   TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            source_type TEXT NOT NULL,
            status      TEXT NOT NULL,
            local_path  TEXT
        )
    """,
    "technicians": """
        CREATE TABLE IF NOT EXISTS technicians (
            technician_id    TEXT PRIMARY KEY,
            shop_id          TEXT NOT NULL,
            role             TEXT NOT NULL,
            skill_category   TEXT NOT NULL DEFAULT 'UNSPECIFIED',
            experience_years INTEGER NOT NULL DEFAULT 0 CHECK (experience_years >= 0),
            available_hours  REAL NOT NULL DEFAULT 2080 CHECK (available_hours >= 0),
            employment_status TEXT NOT NULL DEFAULT 'ACTIVE',
            hourly_rate      REAL NOT NULL CHECK (hourly_rate >= 0),
            is_synthetic     INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1))
        )
    """,
    "aircraft": """
        CREATE TABLE IF NOT EXISTS aircraft (
            aircraft_id     TEXT PRIMARY KEY,
            registration    TEXT NOT NULL UNIQUE,
            aircraft_type   TEXT NOT NULL DEFAULT 'UNKNOWN',
            manufacturer    TEXT NOT NULL DEFAULT 'SYNTHETIC',
            manufacture_year INTEGER NOT NULL DEFAULT 2000,
            operator_id     TEXT NOT NULL DEFAULT 'SYN-OP-00',
            status          TEXT NOT NULL DEFAULT 'ACTIVE',
            is_synthetic    INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1))
        )
    """,
    "engines": """
        CREATE TABLE IF NOT EXISTS engines (
            engine_id          TEXT PRIMARY KEY,
            aircraft_id        TEXT NOT NULL,
            engine_model       TEXT NOT NULL DEFAULT 'SYNTHETIC-UNKNOWN-MODEL',
            installation_date  TEXT NOT NULL DEFAULT '2000-01-01',
            total_cycles       INTEGER NOT NULL DEFAULT 0 CHECK (total_cycles >= 0),
            total_flight_hours REAL NOT NULL DEFAULT 0 CHECK (total_flight_hours >= 0),
            status             TEXT NOT NULL DEFAULT 'ACTIVE',
            shop_id            TEXT NOT NULL DEFAULT 'SYN-SHOP-00',
            part_family        TEXT,
            is_synthetic       INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1)),
            UNIQUE (engine_id, aircraft_id),
            FOREIGN KEY (aircraft_id) REFERENCES aircraft(aircraft_id)
        )
    """,
    "inventory_parts": """
        CREATE TABLE IF NOT EXISTS inventory_parts (
            part_id            TEXT PRIMARY KEY,
            part_number        TEXT NOT NULL UNIQUE,
            description        TEXT NOT NULL DEFAULT 'Synthetic part',
            category           TEXT NOT NULL DEFAULT 'UNSPECIFIED',
            part_family        TEXT NOT NULL,
            shop_id            TEXT NOT NULL,
            current_stock      REAL NOT NULL CHECK (current_stock >= 0),
            minimum_stock      REAL NOT NULL DEFAULT 0 CHECK (minimum_stock >= 0),
            unit_cost          REAL NOT NULL CHECK (unit_cost >= 0),
            lead_time_days     REAL NOT NULL CHECK (lead_time_days >= 0),
            lead_time_std_days REAL NOT NULL CHECK (lead_time_std_days >= 0),
            demand_mean_weekly REAL NOT NULL DEFAULT 0 CHECK (demand_mean_weekly >= 0),
            demand_std_weekly  REAL NOT NULL DEFAULT 0 CHECK (demand_std_weekly >= 0),
            service_level_target REAL NOT NULL DEFAULT 0.95 CHECK (
                service_level_target > 0 AND service_level_target < 1
            ),
            supplier_id        TEXT NOT NULL DEFAULT 'SYN-SUP-00',
            is_synthetic       INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1))
        )
    """,
    "maintenance_orders": """
        CREATE TABLE IF NOT EXISTS maintenance_orders (
            work_order_id       TEXT PRIMARY KEY,
            aircraft_id         TEXT NOT NULL,
            engine_id           TEXT,
            technician_id       TEXT,
            part_id             TEXT,
            maintenance_type    TEXT NOT NULL,
            maintenance_category TEXT NOT NULL,
            opened_at           TEXT NOT NULL,
            scheduled_at        TEXT,
            completed_at        TEXT,
            labour_hours        REAL NOT NULL CHECK (labour_hours >= 0),
            labour_cost         REAL NOT NULL CHECK (labour_cost >= 0),
            material_cost       REAL NOT NULL CHECK (material_cost >= 0),
            total_cost          REAL NOT NULL CHECK (total_cost >= 0),
            status              TEXT NOT NULL,
            downtime_hours      REAL NOT NULL CHECK (downtime_hours >= 0),
            is_synthetic        INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1)),
            FOREIGN KEY (aircraft_id) REFERENCES aircraft(aircraft_id),
            FOREIGN KEY (engine_id, aircraft_id)
                REFERENCES engines(engine_id, aircraft_id),
            FOREIGN KEY (technician_id) REFERENCES technicians(technician_id),
            FOREIGN KEY (part_id) REFERENCES inventory_parts(part_id)
        )
    """,
    "inventory_transactions": """
        CREATE TABLE IF NOT EXISTS inventory_transactions (
            transaction_id   TEXT PRIMARY KEY,
            part_id          TEXT NOT NULL,
            work_order_id    TEXT,
            transaction_date TEXT NOT NULL,
            transaction_type TEXT NOT NULL,
            quantity         REAL NOT NULL CHECK (quantity != 0),
            unit_cost        REAL NOT NULL CHECK (unit_cost >= 0),
            is_synthetic     INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1)),
            FOREIGN KEY (part_id) REFERENCES inventory_parts(part_id),
            FOREIGN KEY (work_order_id) REFERENCES maintenance_orders(work_order_id)
        )
    """,
    "downtime_events": """
        CREATE TABLE IF NOT EXISTS downtime_events (
            downtime_id              TEXT PRIMARY KEY,
            aircraft_id              TEXT NOT NULL,
            engine_id                TEXT,
            work_order_id            TEXT,
            start_at                 TEXT NOT NULL,
            end_at                   TEXT NOT NULL,
            downtime_hours           REAL NOT NULL DEFAULT 0 CHECK (downtime_hours >= 0),
            downtime_reason          TEXT NOT NULL DEFAULT 'UNSPECIFIED',
            estimated_cost_per_hour  REAL NOT NULL DEFAULT 0 CHECK (estimated_cost_per_hour >= 0),
            is_synthetic             INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic IN (0, 1)),
            FOREIGN KEY (aircraft_id) REFERENCES aircraft(aircraft_id),
            FOREIGN KEY (engine_id, aircraft_id)
                REFERENCES engines(engine_id, aircraft_id),
            FOREIGN KEY (work_order_id) REFERENCES maintenance_orders(work_order_id)
        )
    """,
    "ingestion_runs": """
        CREATE TABLE IF NOT EXISTS ingestion_runs (
            run_id         TEXT PRIMARY KEY,
            source_id      TEXT NOT NULL,
            run_timestamp  TEXT NOT NULL,
            file_name      TEXT,
            rows_ingested  INTEGER,
            checksum       TEXT,
            status         TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES data_sources(source_id)
        )
    """,
    "engine_predictions": """
        CREATE TABLE IF NOT EXISTS engine_predictions (
            prediction_id   TEXT PRIMARY KEY,
            engine_id       TEXT NOT NULL,
            model_name      TEXT NOT NULL,
            model_version   TEXT,
            predicted_rul   REAL NOT NULL,
            actual_rul      REAL,
            prediction_date TEXT,
            FOREIGN KEY (engine_id) REFERENCES engines(engine_id)
        )
    """,
    "anomaly_results": """
        CREATE TABLE IF NOT EXISTS anomaly_results (
            result_id     TEXT PRIMARY KEY,
            engine_id     TEXT NOT NULL,
            model_name    TEXT NOT NULL,
            anomaly_score REAL NOT NULL,
            is_anomaly    INTEGER NOT NULL,
            threshold     REAL NOT NULL,
            run_date      TEXT,
            FOREIGN KEY (engine_id) REFERENCES engines(engine_id)
        )
    """,
    "model_registry": """
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id            TEXT PRIMARY KEY,
            model_name          TEXT NOT NULL,
            version             TEXT,
            algorithm           TEXT,
            dataset_fingerprint TEXT,
            features_json       TEXT,
            params_json         TEXT,
            metrics_json        TEXT,
            random_seed         INTEGER,
            artifact_path       TEXT,
            training_date       TEXT,
            notes               TEXT
        )
    """,
    "experiments": """
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            model_name    TEXT NOT NULL,
            run_date      TEXT,
            params_json   TEXT,
            metrics_json  TEXT,
            notes         TEXT
        )
    """,
}
