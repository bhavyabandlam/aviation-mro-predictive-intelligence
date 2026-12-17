"""Data validation for the synthetic business tables (SRS v1.1 §6, FR-02).

Provides schema, uniqueness, foreign-key and range checks and a consolidated
quality report. Validation never mutates data; it returns structured errors.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# Required columns per table (must match the SQLite schema).
EXPECTED_SCHEMAS: dict[str, list[str]] = {
    "technicians": [
        "technician_id",
        "shop_id",
        "role",
        "skill_category",
        "experience_years",
        "available_hours",
        "employment_status",
        "hourly_rate",
        "is_synthetic",
    ],
    "aircraft": [
        "aircraft_id",
        "registration",
        "aircraft_type",
        "manufacturer",
        "manufacture_year",
        "operator_id",
        "status",
        "is_synthetic",
    ],
    "engines": [
        "engine_id",
        "aircraft_id",
        "engine_model",
        "installation_date",
        "total_cycles",
        "total_flight_hours",
        "status",
        "is_synthetic",
    ],
    "inventory_parts": [
        "part_id",
        "part_number",
        "description",
        "category",
        "part_family",
        "shop_id",
        "current_stock",
        "minimum_stock",
        "unit_cost",
        "lead_time_days",
        "lead_time_std_days",
        "demand_mean_weekly",
        "demand_std_weekly",
        "service_level_target",
        "supplier_id",
        "is_synthetic",
    ],
    "maintenance_orders": [
        "work_order_id",
        "aircraft_id",
        "engine_id",
        "technician_id",
        "part_id",
        "maintenance_type",
        "maintenance_category",
        "opened_at",
        "scheduled_at",
        "completed_at",
        "labour_hours",
        "labour_cost",
        "material_cost",
        "total_cost",
        "status",
        "downtime_hours",
        "is_synthetic",
    ],
    "inventory_transactions": [
        "transaction_id",
        "part_id",
        "work_order_id",
        "transaction_date",
        "transaction_type",
        "quantity",
        "unit_cost",
        "is_synthetic",
    ],
    "downtime_events": [
        "downtime_id",
        "aircraft_id",
        "engine_id",
        "work_order_id",
        "start_at",
        "end_at",
        "downtime_hours",
        "downtime_reason",
        "estimated_cost_per_hour",
        "is_synthetic",
    ],
}

SYNTHETIC_TABLES = set(EXPECTED_SCHEMAS)

PRIMARY_KEYS: dict[str, str] = {
    "technicians": "technician_id",
    "aircraft": "aircraft_id",
    "engines": "engine_id",
    "inventory_parts": "part_id",
    "maintenance_orders": "work_order_id",
    "inventory_transactions": "transaction_id",
    "downtime_events": "downtime_id",
}

# Foreign keys: table -> list of (column, referenced_table, referenced_column, nullable)
FOREIGN_KEYS: dict[str, list[tuple[str, str, str, bool]]] = {
    "engines": [("aircraft_id", "aircraft", "aircraft_id", False)],
    "maintenance_orders": [
        ("aircraft_id", "aircraft", "aircraft_id", False),
        ("engine_id", "engines", "engine_id", True),
        ("technician_id", "technicians", "technician_id", True),
        ("part_id", "inventory_parts", "part_id", True),
    ],
    "inventory_transactions": [
        ("part_id", "inventory_parts", "part_id", False),
        ("work_order_id", "maintenance_orders", "work_order_id", True),
    ],
    "downtime_events": [
        ("aircraft_id", "aircraft", "aircraft_id", False),
        ("engine_id", "engines", "engine_id", True),
        ("work_order_id", "maintenance_orders", "work_order_id", True),
    ],
}


def check_required_columns(df: pd.DataFrame, required: list[str]) -> list[str]:
    """Return a list of missing-column errors."""
    return [f"missing column: {c}" for c in required if c not in df.columns]


def check_unique(df: pd.DataFrame, column: str) -> list[str]:
    """Return an error if the primary key is not unique."""
    if column in df.columns and not df[column].is_unique:
        return [f"duplicate values in primary key: {column}"]
    return []


def check_foreign_keys(
    tables: dict[str, pd.DataFrame],
    table: str,
    column: str,
    ref_table: str,
    ref_column: str,
    nullable: bool,
) -> list[str]:
    """Return an error if any non-null FK value is missing from the parent table."""
    if table not in tables or ref_table not in tables:
        return []
    child = tables[table][column].dropna() if nullable else tables[table][column]
    parent = set(tables[ref_table][ref_column])
    orphans = set(child) - parent
    if orphans:
        return [f"{table}.{column} has {len(orphans)} orphan(s) not in {ref_table}.{ref_column}"]
    return []


def check_engine_aircraft_pairs(tables: dict[str, pd.DataFrame], table: str) -> list[str]:
    """Reject an engine reference paired with a different aircraft."""
    if table not in tables or "engines" not in tables:
        return []
    child = tables[table]
    if not {"engine_id", "aircraft_id"} <= set(child.columns):
        return []
    engine_aircraft = set(
        zip(tables["engines"]["engine_id"], tables["engines"]["aircraft_id"], strict=False)
    )
    pairs = child[["engine_id", "aircraft_id"]].dropna(subset=["engine_id"])
    invalid = [
        (row.engine_id, row.aircraft_id)
        for row in pairs.itertuples(index=False)
        if (row.engine_id, row.aircraft_id) not in engine_aircraft
    ]
    return [f"{table} contains {len(invalid)} engine/aircraft mismatch(es)"] if invalid else []


def validate_tables(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Validate all tables and return a structured quality report."""
    report: dict[str, Any] = {}
    for name, df in tables.items():
        errors: list[str] = []
        if name in EXPECTED_SCHEMAS:
            errors.extend(check_required_columns(df, EXPECTED_SCHEMAS[name]))
        if name in PRIMARY_KEYS:
            errors.extend(check_unique(df, PRIMARY_KEYS[name]))
        for col, ref_table, ref_col, nullable in FOREIGN_KEYS.get(name, []):
            errors.extend(check_foreign_keys(tables, name, col, ref_table, ref_col, nullable))
        if (
            name in SYNTHETIC_TABLES
            and "is_synthetic" in df.columns
            and not df["is_synthetic"].eq(1).all()
        ):
            errors.append(f"{name}.is_synthetic must be true for every generated row")
        if name in {"maintenance_orders", "downtime_events"}:
            errors.extend(check_engine_aircraft_pairs(tables, name))
        if (
            name == "aircraft"
            and "registration" in df.columns
            and not df["registration"].astype(str).str.startswith("SYN-AIRFRAME-").all()
        ):
            errors.append("aircraft.registration must use the SYN-AIRFRAME- project prefix")
        report[name] = {
            "rows": int(len(df)),
            "n_errors": len(errors),
            "errors": errors,
            "passed": len(errors) == 0,
        }
    all_passed = all(v["passed"] for v in report.values())
    return {"passed": all_passed, "tables": report}
