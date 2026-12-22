"""Central KPI registry (SRS v1.1 §11).

Provides a single source of truth for every KPI used by the Aviation MRO
Predictive Intelligence platform. Each KPI has:

* A plain-language definition
* An explicit formula
* A unit of measure
* A data source (NASA synthetic, BTS public, or project-generated synthetic MRO)
* Provenance metadata (who/what produced it, how it's calculated)
* Null policy (what happens when inputs are missing or zero)
* A synthetic-data disclosure

All MRO business KPIs use SYNTHETIC data — not real airline records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aviation_mro.persistence import MRODatabase

__all__ = [
    "KPIDefinition",
    "KPIRegistry",
    "calculate_kpi",
    "register_all_kpis",
    "get_kpi",
    "list_kpis",
]

# ---------------------------------------------------------------------------
# Synthetic-data disclosure
# ---------------------------------------------------------------------------

SYNTHETIC_DISCLOSURE = (
    "This KPI is computed from project-generated synthetic MRO business data "
    "(seed=42). It is an estimate for demonstration purposes, not a realised "
    "airline metric."
)

NASA_SOURCE = "NASA C-MAPSS FD001 (simulated engine degradation benchmark)"
SYNTHETIC_MRO_SOURCE = "Project-generated synthetic MRO business data (seed=42)"
SYNTHETIC_FIN_SOURCE = "Project-generated synthetic MRO financial data (seed=42)"
DateInput = date | datetime | str | None


def _as_iso_date(value: DateInput) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid KPI date value: {value!r}") from exc


def _date_filter(column: str, start: str | None, end: str | None) -> tuple[str, tuple[str, ...]]:
    clauses: list[str] = []
    params: list[str] = []
    if start is not None:
        clauses.append(f"date({column}) >= date(?)")
        params.append(start)
    if end is not None:
        clauses.append(f"date({column}) <= date(?)")
        params.append(end)
    if not clauses:
        return "", ()
    return " AND " + " AND ".join(clauses), tuple(params)


def _scalar(db: MRODatabase, sql: str, params: tuple[Any, ...] = ()) -> float:
    rows = db.query(sql, params)
    if not rows or rows[0]["value"] is None:
        return 0.0
    return float(rows[0]["value"])


def _row_date(value: str | None) -> date | None:
    if value is None:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).date()


@dataclass
class KPIDefinition:
    """Central definition of one KPI."""

    kpi_id: str
    name: str
    definition: str
    formula: str
    unit: str
    data_source: str
    provenance: str
    null_policy: str
    synthetic_disclosure: str
    time_window: str = "All available records"
    assumptions: list[str] = field(default_factory=list)
    # Kept for serialized API compatibility; this is metadata only, never a KPI input.
    example_value: Any = None


class KPIRegistry:
    """Central registry of all KPI definitions."""

    def __init__(self) -> None:
        self._kpis: dict[str, KPIDefinition] = {}
        self._register_defaults()

    # -- registration ------------------------------------------------------

    def _register_defaults(self) -> None:
        """Register all KPIs from SRS §11 plus financial KPIs."""

        # --- SRS §11 KPIs (maintenance / inventory) ----------------------

        self.register(
            KPIDefinition(
                kpi_id="total_engines",
                name="Total Engines",
                definition=("Count of distinct engine IDs in the selected data source and scope."),
                formula="COUNT(DISTINCT engine_id)",
                unit="engines",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the engines table in the SQLite metadata "
                    "store. Distinct engine_id values across all rows."
                ),
                null_policy=(
                    "Returns 0 when no engines are present. NULL engine_id "
                    "values are excluded from the count."
                ),
                synthetic_disclosure=(
                    "Engine IDs are project-generated synthetic MRO records, "
                    "not real fleet records."
                ),
                assumptions=[
                    "Each engine_id uniquely identifies one engine.",
                    "Scope is determined by dashboard filters.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="high_risk_engines",
                name="High-Risk Engines",
                definition=(
                    "Count of engines whose predicted RUL or anomaly score "
                    "exceeds the configured project risk threshold."
                ),
                formula=(
                    "COUNT(engine_id WHERE predicted_rul <= risk_threshold "
                    "OR anomaly_score <= anomaly_threshold)"
                ),
                unit="engines",
                data_source=NASA_SOURCE,
                provenance=(
                    "Computed from engine_predictions and anomaly_results "
                    "tables. Thresholds are configurable project settings, "
                    "not regulatory limits."
                ),
                null_policy=(
                    "Returns 0 when no predictions or anomalies exist. "
                    "Engines with NULL predictions are excluded."
                ),
                synthetic_disclosure=(
                    "Predictions and scores are from models trained on "
                    "simulated NASA FD001 synthetic data, not real fleet "
                    "records."
                ),
                assumptions=[
                    "Risk threshold is configurable (default: RUL ≤ 20 cycles).",
                    "Anomaly threshold from IsolationForest default (-0.06356).",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="mean_predicted_rul",
                name="Mean Predicted RUL",
                definition=(
                    "Mean of valid (non-null, non-negative) model predictions "
                    "for remaining useful life, expressed in engine cycles."
                ),
                formula="AVG(predicted_rul WHERE predicted_rul IS NOT NULL AND predicted_rul >= 0)",
                unit="cycles",
                data_source=NASA_SOURCE,
                provenance=(
                    "Computed from the engine_predictions table. Uses the "
                    "baseline_rul_model_v2 (GradientBoostingRegressor) "
                    "predictions on FD001 test engines."
                ),
                null_policy=(
                    "Returns NULL when no valid predictions exist. "
                    "Negative or NaN predictions are excluded."
                ),
                synthetic_disclosure=(
                    "RUL predictions are from a model trained on simulated "
                    "NASA FD001 synthetic data, not real fleet records."
                ),
                assumptions=[
                    "Predictions are per-engine at the final observed cycle.",
                    "RUL capped at 125 during training (modelling choice).",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="maintenance_expenditure",
                name="Maintenance Expenditure",
                definition=(
                    "Sum of total_cost for selected work orders within the selected time window."
                ),
                formula="SUM(total_cost WHERE status IN ('COMPLETED', 'OPEN'))",
                unit="USD",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the maintenance_orders table in the "
                    "SQLite store. Includes labour_cost, material_cost and "
                    "associated overhead."
                ),
                null_policy=(
                    "Returns 0 when no matching work orders exist. "
                    "NULL total_cost values are treated as 0."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Work orders are selected by opened_at within the chosen date range.",
                    "Only COMPLETED and OPEN work orders are counted.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="completion_rate",
                name="Work Order Completion Rate",
                definition=(
                    "Ratio of completed work orders to eligible work orders "
                    "(opened within the selected window)."
                ),
                formula=(
                    "COUNT(work_order_id WHERE status = 'COMPLETED' AND opened_at IS NOT NULL) / "
                    "COUNT(work_order_id WHERE opened_at IS NOT NULL)"
                ),
                unit="%",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the maintenance_orders table. "
                    "Multiplied by 100 for percentage display."
                ),
                null_policy=(
                    "Returns 0 when no eligible work orders exist. Division by zero is guarded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Eligible = work orders opened within the selected date range.",
                    "Completed = status equals 'COMPLETED'.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="downtime_hours",
                name="Downtime Hours",
                definition=(
                    "Sum of valid downtime durations (end_at − start_at) "
                    "for selected downtime events."
                ),
                formula="SUM((julianday(end_at) - julianday(start_at)) * 24)",
                unit="hours",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the downtime_events table. Durations are "
                    "derived from start_at and end_at timestamps."
                ),
                null_policy=(
                    "Returns 0 when no downtime events exist. "
                    "Events with NULL start_at or end_at are excluded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Durations are computed in seconds, then divided by 3600.",
                    "Only events with both timestamps present are counted.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="inventory_value",
                name="Inventory Value",
                definition=(
                    "Sum of current_stock × unit_cost across all inventory "
                    "parts in the selected scope."
                ),
                formula="SUM(current_stock × unit_cost)",
                unit="USD",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the inventory_parts table. Multiplies "
                    "current stock quantity by unit cost for each part."
                ),
                null_policy=(
                    "Returns 0 when no parts exist. NULL current_stock or unit_cost treated as 0."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "current_stock is the on-hand quantity at snapshot time.",
                    "unit_cost is the last known purchase price.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="stockout_risk",
                name="Stockout Risk",
                definition=(
                    "Count of parts whose projected stock (current_stock − "
                    "expected demand during lead time) breaches the configured "
                    "minimum_stock requirement."
                ),
                formula=(
                    "COUNT(part_id WHERE current_stock - demand_during_lead_time <= minimum_stock)"
                ),
                unit="parts",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from inventory_parts and demand forecasts. "
                    "Uses the same safety-stock logic as FR-09 reorder point "
                    "calculations."
                ),
                null_policy=(
                    "Returns 0 when no parts exist. Parts with NULL current_stock are excluded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Projected stock = current_stock − demand_mean_weekly × lead_time_days / 7.",
                    "minimum_stock is the configured per-part requirement.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="technician_utilisation",
                name="Technician Utilisation",
                definition=(
                    "Ratio of assigned labour hours to available technician capacity hours."
                ),
                formula=(
                    "SUM(maintenance_orders.labour_hours) / "
                    "SUM(technicians.available_hours prorated to selected days) × 100"
                ),
                unit="%",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from the technicians table and maintenance order labour assignments."
                ),
                null_policy=(
                    "Returns 0 when no technicians exist or capacity is 0. "
                    "Division by zero is guarded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Available hours include regular + overtime capacity.",
                    "Assigned hours are all work orders opened in the selected date range.",
                    "available_hours is annual capacity and is prorated by selected calendar days.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="inventory_turnover",
                name="Inventory Turnover",
                definition=(
                    "Ratio of annual parts consumption value to average "
                    "inventory value, over a defined period."
                ),
                formula=(
                    "Consumption transaction value / average opening and closing inventory value"
                ),
                unit="times/year",
                data_source=SYNTHETIC_MRO_SOURCE,
                provenance=(
                    "Computed from inventory_transactions (annual parts "
                    "cost) and inventory_parts (average inventory value). "
                    "Matches financial.kpis.calculate_inventory_turnover."
                ),
                null_policy=(
                    "Returns 0 when average inventory value is 0. Division by zero is guarded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Period is the complete recorded transaction ledger.",
                    (
                        "Opening stock is reconstructed from closing current_stock "
                        "and net transactions."
                    ),
                ],
            )
        )

        # --- Financial KPIs (from src/aviation_mro/analytics/financial/kpis.py) ----

        self.register(
            KPIDefinition(
                kpi_id="cost_per_flight_hour",
                name="Cost per Flight Hour",
                definition=("Total annual maintenance cost divided by total annual flight hours."),
                formula="Total Annual Maintenance Cost / Total Annual Flight Hours",
                unit="USD/flight_hour",
                data_source=SYNTHETIC_FIN_SOURCE,
                provenance=(
                    "Computed from financial.kpis.FinancialKPICalculator. "
                    "Aggregates labour, parts, downtime, holding and "
                    "stockout costs."
                ),
                null_policy=(
                    "Returns 0 when total flight hours is 0. Division by zero is guarded."
                ),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Flight hours from synthetic fleet data.",
                    "Maintenance cost includes all five cost categories.",
                ],
            )
        )

        self.register(
            KPIDefinition(
                kpi_id="maintenance_cost_pct_revenue",
                name="Maintenance Cost % Revenue",
                definition=(
                    "Total annual maintenance cost as a percentage of total annual revenue."
                ),
                formula="(Total Annual Maintenance Cost / Total Annual Revenue) × 100",
                unit="%",
                data_source=SYNTHETIC_FIN_SOURCE,
                provenance=(
                    "Computed from financial.kpis.FinancialKPICalculator. "
                    "Revenue from synthetic fleet revenue potential."
                ),
                null_policy=("Returns 0 when total revenue is 0. Division by zero is guarded."),
                synthetic_disclosure=SYNTHETIC_DISCLOSURE,
                assumptions=[
                    "Revenue based on fleet flight hours × revenue per hour.",
                    "Maintenance cost includes all cost categories.",
                ],
            )
        )

        time_windows = {
            "total_engines": "All registered synthetic MRO engines (not time-bound).",
            "high_risk_engines": (
                "Selected prediction_date and run_date range; all history if omitted."
            ),
            "mean_predicted_rul": "Selected prediction_date range; all history if omitted.",
            "maintenance_expenditure": (
                "Selected work-order opened_at date range; all history if omitted."
            ),
            "completion_rate": "Eligible work orders opened in the selected date range.",
            "downtime_hours": "Downtime events whose start_at date is in the selected range.",
            "inventory_value": "Current inventory snapshot (not time-bound).",
            "stockout_risk": "Current inventory snapshot and stored weekly demand assumptions.",
            "technician_utilisation": (
                "Work orders opened in the selected range; annual capacity "
                "prorated to observed days."
            ),
            "inventory_turnover": (
                "All recorded inventory transactions; current_stock is the closing balance."
            ),
            "cost_per_flight_hour": "Financial report's annual period.",
            "maintenance_cost_pct_revenue": "Financial report's annual period.",
        }
        for kpi_id, time_window in time_windows.items():
            definition = self._kpis[kpi_id]
            definition.time_window = time_window
            definition.example_value = None

    # -- API --------------------------------------------------------------

    def register(self, kpi: KPIDefinition) -> None:
        """Register or replace a KPI definition."""
        self._kpis[kpi.kpi_id] = kpi

    def get(self, kpi_id: str) -> KPIDefinition | None:
        """Return the KPI definition for *kpi_id*, or None if not registered."""
        return self._kpis.get(kpi_id)

    def list(self) -> list[KPIDefinition]:
        """Return all registered KPI definitions."""
        return list(self._kpis.values())

    def calculate(
        self,
        kpi_id: str,
        db: MRODatabase,
        start_date: DateInput = None,
        end_date: DateInput = None,
        risk_threshold: float = 20.0,
        anomaly_threshold: float = -0.06356,
    ) -> float | None:
        """Calculate an SRS KPI from the SQLite business or prediction tables."""
        if kpi_id not in self._kpis:
            raise KeyError(f"Unknown KPI: {kpi_id}")

        start = _as_iso_date(start_date)
        end = _as_iso_date(end_date)
        if start is not None and end is not None and start > end:
            raise ValueError("start_date must be on or before end_date")

        if kpi_id == "total_engines":
            return _scalar(
                db,
                "SELECT COUNT(DISTINCT engine_id) AS value FROM engines WHERE is_synthetic = 1",
            )

        if kpi_id == "high_risk_engines":
            prediction_filter, prediction_params = _date_filter("p.prediction_date", start, end)
            anomaly_filter, anomaly_params = _date_filter("a.run_date", start, end)
            return _scalar(
                db,
                "SELECT COUNT(*) AS value FROM ("
                "SELECT p.engine_id FROM engine_predictions p "
                "JOIN engines e ON e.engine_id = p.engine_id "
                "WHERE e.is_synthetic = 1 AND p.predicted_rul <= ?"
                f"{prediction_filter} UNION "
                "SELECT a.engine_id FROM anomaly_results a "
                "JOIN engines e ON e.engine_id = a.engine_id "
                "WHERE e.is_synthetic = 1 AND a.is_anomaly = 1 AND a.anomaly_score <= ?"
                f"{anomaly_filter})",
                (risk_threshold, *prediction_params, anomaly_threshold, *anomaly_params),
            )

        if kpi_id == "mean_predicted_rul":
            date_filter, date_params = _date_filter("p.prediction_date", start, end)
            rows = db.query(
                "SELECT AVG(p.predicted_rul) AS value FROM engine_predictions p "
                "JOIN engines e ON e.engine_id = p.engine_id "
                "WHERE e.is_synthetic = 1 AND p.predicted_rul >= 0"
                f"{date_filter}",
                date_params,
            )
            return None if not rows or rows[0]["value"] is None else float(rows[0]["value"])

        if kpi_id in ("maintenance_expenditure", "completion_rate"):
            date_filter, date_params = _date_filter("opened_at", start, end)
            if kpi_id == "maintenance_expenditure":
                return _scalar(
                    db,
                    "SELECT COALESCE(SUM(total_cost), 0) AS value FROM maintenance_orders "
                    "WHERE is_synthetic = 1 AND status IN ('COMPLETED', 'OPEN')"
                    f"{date_filter}",
                    date_params,
                )
            rows = db.query(
                "SELECT COUNT(*) AS eligible, "
                "SUM(CASE WHEN status = 'COMPLETED' THEN 1 ELSE 0 END) AS completed "
                "FROM maintenance_orders WHERE is_synthetic = 1"
                f"{date_filter}",
                date_params,
            )
            if not rows or not rows[0]["eligible"]:
                return 0.0
            return float(rows[0]["completed"] or 0) / float(rows[0]["eligible"]) * 100

        if kpi_id == "downtime_hours":
            date_filter, date_params = _date_filter("start_at", start, end)
            return _scalar(
                db,
                "SELECT COALESCE(SUM((julianday(end_at) - julianday(start_at)) * 24), 0) "
                "AS value FROM downtime_events WHERE is_synthetic = 1 "
                "AND start_at IS NOT NULL AND end_at IS NOT NULL AND end_at > start_at"
                f"{date_filter}",
                date_params,
            )

        if kpi_id == "inventory_value":
            return _scalar(
                db,
                "SELECT COALESCE(SUM(current_stock * unit_cost), 0) AS value "
                "FROM inventory_parts WHERE is_synthetic = 1",
            )

        if kpi_id == "stockout_risk":
            return _scalar(
                db,
                "SELECT COUNT(*) AS value FROM inventory_parts "
                "WHERE is_synthetic = 1 AND current_stock IS NOT NULL "
                "AND current_stock - demand_mean_weekly * lead_time_days / 7 <= minimum_stock",
            )

        if kpi_id == "technician_utilisation":
            date_filter, date_params = _date_filter("opened_at", start, end)
            orders = db.query(
                "SELECT COALESCE(SUM(labour_hours), 0) AS assigned, "
                "MIN(opened_at) AS first_opened, MAX(opened_at) AS last_opened "
                "FROM maintenance_orders WHERE is_synthetic = 1 "
                "AND technician_id IS NOT NULL"
                f"{date_filter}",
                date_params,
            )
            if not orders:
                return 0.0
            first_observed = _row_date(orders[0]["first_opened"])
            last_observed = _row_date(orders[0]["last_opened"])
            period_start = _row_date(start) if start is not None else first_observed
            period_end = _row_date(end) if end is not None else last_observed
            if period_start is None or period_end is None:
                return 0.0
            period_days = (period_end - period_start).days + 1
            if period_days <= 0:
                return 0.0
            technicians = db.query(
                "SELECT COALESCE(SUM(t.available_hours), 0) AS value FROM technicians t "
                "WHERE t.is_synthetic = 1 AND t.technician_id IN ("
                "SELECT DISTINCT technician_id FROM maintenance_orders "
                "WHERE is_synthetic = 1 AND technician_id IS NOT NULL"
                f"{date_filter})",
                date_params,
            )
            available = float(technicians[0]["value"] or 0) if technicians else 0.0
            prorated_capacity = available * period_days / 365.25
            if prorated_capacity <= 0:
                return 0.0
            return float(orders[0]["assigned"] or 0) / prorated_capacity * 100

        if kpi_id == "inventory_turnover":
            if start is not None or end is not None:
                raise ValueError(
                    "inventory_turnover uses the complete transaction ledger; "
                    "date bounds are unsupported"
                )
            rows = db.query(
                "SELECT p.part_id, p.current_stock, p.unit_cost, "
                "COALESCE(SUM(t.quantity), 0) AS net_quantity, "
                "COALESCE(SUM(CASE WHEN UPPER(t.transaction_type) = 'CONSUMPTION' "
                "THEN ABS(t.quantity) * t.unit_cost ELSE 0 END), 0) AS consumption_value "
                "FROM inventory_parts p LEFT JOIN inventory_transactions t "
                "ON t.part_id = p.part_id AND t.is_synthetic = 1 "
                "WHERE p.is_synthetic = 1 GROUP BY p.part_id"
            )
            closing_value = sum(
                float(row["current_stock"]) * float(row["unit_cost"]) for row in rows
            )
            opening_value = sum(
                (float(row["current_stock"]) - float(row["net_quantity"])) * float(row["unit_cost"])
                for row in rows
            )
            average_inventory = (opening_value + closing_value) / 2
            consumption = sum(float(row["consumption_value"]) for row in rows)
            if average_inventory <= 0:
                return 0.0
            return consumption / average_inventory

        raise ValueError(f"KPI {kpi_id!r} does not have a SQLite calculation")

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return all KPI definitions as dictionaries (for export/reporting)."""
        return {
            kpi_id: {
                "name": kpi.name,
                "definition": kpi.definition,
                "formula": kpi.formula,
                "unit": kpi.unit,
                "time_window": kpi.time_window,
                "data_source": kpi.data_source,
                "provenance": kpi.provenance,
                "null_policy": kpi.null_policy,
                "synthetic_disclosure": kpi.synthetic_disclosure,
                "assumptions": kpi.assumptions,
                "example_value": kpi.example_value,
            }
            for kpi_id, kpi in self._kpis.items()
        }


# Module-level singleton registry.
_registry: KPIRegistry | None = None


def get_registry() -> KPIRegistry:
    """Return the module-level KPI registry singleton."""
    global _registry
    if _registry is None:
        _registry = KPIRegistry()
    return _registry


def get_kpi(kpi_id: str) -> KPIDefinition | None:
    """Convenience: return a KPI definition by ID."""
    return get_registry().get(kpi_id)


def calculate_kpi(
    kpi_id: str,
    db: MRODatabase,
    start_date: DateInput = None,
    end_date: DateInput = None,
    risk_threshold: float = 20.0,
    anomaly_threshold: float = -0.06356,
) -> float | None:
    """Convenience: calculate an SRS KPI against an open SQLite database."""
    return get_registry().calculate(
        kpi_id,
        db,
        start_date=start_date,
        end_date=end_date,
        risk_threshold=risk_threshold,
        anomaly_threshold=anomaly_threshold,
    )


def list_kpis() -> list[KPIDefinition]:
    """Convenience: return all registered KPI definitions."""
    return get_registry().list()


def register_all_kpis() -> KPIRegistry:
    """Convenience: ensure all default KPIs are registered and return registry."""
    return get_registry()
