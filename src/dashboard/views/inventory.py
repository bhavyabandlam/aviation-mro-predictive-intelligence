"""Inventory Intelligence page (synthetic MRO inventory).

Renders inventory analysis: validation status, ABC-style demand patterns,
reorder points, safety stock, stockout risk, slow-moving inventory,
inventory valuation/turnover, scenario comparison, and replenishment recommendations.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl


def _render_overview(inv: dict[str, Any]) -> None:
    ui.section("Inventory Overview")
    meta = inv.get("metadata", {}) or {}
    validation = inv.get("validation", {}) or {}
    patterns = (inv.get("demand_analysis", {}) or {}).get("pattern_distribution", []) or []
    ui.kpi_row(
        [
            {"label": "Parts (count)", "value": meta.get("n_parts", "n/a")},
            {"label": "Families (count)", "value": len(meta.get("part_families", []) or [])},
            {"label": "Shops (count)", "value": len(meta.get("shops", []) or [])},
            {
                "label": "Valid",
                "value": "Yes" if validation.get("is_valid") else "No",
                "helper": f"{len(validation.get('errors', []) or [])} errors",
            },
        ]
    )
    if validation.get("warnings"):
        with st.expander("Validation warnings", expanded=False):
            for w in validation["warnings"]:
                st.markdown(f"- {w}")
    if patterns:
        ui.section("Demand pattern profile")
        ui.data_table(patterns)


def _render_slow_moving(inv: dict[str, Any]) -> None:
    ui.section("Slow-Moving & Non-Moving Inventory")
    summary = inv.get("slow_moving_summary", {}) or {}
    if not summary:
        st.info("No slow-moving analysis available.")
        return
    ui.kpi_row(
        [
            {
                "label": "Non-Moving (count)",
                "value": summary.get("non_moving_count", 0),
                "helper": "Zero demand parts",
            },
            {
                "label": "Slow-Moving (count)",
                "value": summary.get("slow_moving_count", 0),
                "helper": "Below demand threshold",
            },
            {
                "label": "Critical Slow-Moving",
                "value": summary.get("critical_slow_moving_count", 0),
                "helper": "Criticality A or B",
            },
            {
                "label": "Slow-Moving Value",
                "value": f"${summary.get('slow_moving_inventory_value', 0.0):,.0f}",
                "helper": "Inventory value tied up",
            },
        ]
    )
    with st.expander("Non-moving and critical slow-moving part records", expanded=False):
        if summary.get("non_moving_parts"):
            ui.section("Non-Moving Parts")
            ui.data_table(summary["non_moving_parts"][:20])
        if summary.get("critical_slow_moving_parts"):
            ui.section("Critical Slow-Moving Parts")
            ui.data_table(summary["critical_slow_moving_parts"][:20])
        if summary.get("by_family"):
            st.write("**By Part Family:**")
            ui.data_table(summary["by_family"])


def _render_valuation(inv: dict[str, Any]) -> None:
    ui.section("Inventory Valuation & Turnover")
    summary = inv.get("valuation_summary", {}) or {}
    if not summary:
        st.info("No valuation data available.")
        return
    ui.kpi_row(
        [
            {
                "label": "Total Inventory Value",
                "value": f"${summary.get('total_inventory_value', 0.0):,.0f}",
                "helper": "Current stock × unit cost",
            },
            {
                "label": "ROP Value",
                "value": f"${summary.get('total_rop_value', 0.0):,.0f}",
                "helper": "Reorder point × unit cost",
            },
            {
                "label": "Safety Stock Value",
                "value": f"${summary.get('total_safety_stock_value', 0.0):,.0f}",
                "helper": "Safety stock × unit cost",
            },
            {
                "label": "Inventory Turnover",
                "value": f"{summary.get('overall_turnover', 0.0):.2f}×/yr",
                "helper": "Annual demand cost / avg inventory value",
            },
            {
                "label": "Days of Inventory",
                "value": f"{summary.get('overall_days_of_inventory', 0.0):.0f}",
                "helper": "365 / turnover",
            },
        ]
    )
    if summary.get("by_family"):
        ui.section("Valuation by family")
        ui.data_table(summary["by_family"])
    if summary.get("by_shop"):
        ui.section("Valuation by shop")
        ui.data_table(summary["by_shop"])


def _render_scenarios(inv: dict[str, Any]) -> None:
    ui.section("Inventory Scenarios (Stockout Risk vs Holding Cost)")
    summary = inv.get("scenario_summary", {}) or {}
    if not summary:
        st.info("No scenario data available.")
        return
    st.info(
        "Scenario outputs are ESTIMATES based on synthetic data — not realized savings or costs."
    )
    scenarios = summary.get("scenarios", [])
    if scenarios:
        ui.data_table(scenarios)
    scenario_cards = []
    if summary.get("best_total_cost_scenario"):
        best = summary["best_total_cost_scenario"]
        scenario_cards.append(
            {
                "label": "Lowest total cost",
                "value": best["scenario"],
                "helper": f"${best['total_annual_cost']:,.0f} / year",
            }
        )
    if summary.get("lowest_stockout_scenario"):
        lowest_stockout = summary["lowest_stockout_scenario"]
        scenario_cards.append(
            {
                "label": "Lowest stockout risk",
                "value": lowest_stockout["scenario"],
                "helper": f"{lowest_stockout['avg_stockout_probability']:.2%} average probability",
            }
        )
    if summary.get("lowest_holding_cost_scenario"):
        lowest_holding = summary["lowest_holding_cost_scenario"]
        scenario_cards.append(
            {
                "label": "Lowest holding cost",
                "value": lowest_holding["scenario"],
                "helper": f"${lowest_holding['annual_holding_cost']:,.0f} / year",
            }
        )
    ui.kpi_row(scenario_cards)


def _render_value_and_risk_charts(inv: dict[str, Any]) -> None:
    value_rows = (inv.get("valuation_summary", {}) or {}).get("by_family", []) or []
    ui.section("Inventory value by part family")
    if not value_rows:
        ui.AeroEmptyState("Inventory value by family is not available.")
        return
    import pandas as pd

    df = pd.DataFrame(value_rows)
    families = df["part_family"].astype(str).tolist()
    measures = {
        "Inventory value": ("inventory_value", "Value (USD)", True),
        "Annual demand cost": ("annual_demand_cost", "Annual demand cost (USD)", True),
        "Average turnover": ("avg_turnover", "Average turns / year", False),
        "Group turnover": ("group_turnover", "Group turns / year", False),
    }
    available_measures = {
        label: details
        for label, details in measures.items()
        if details[0] in df.columns
    }
    if not available_measures:
        ui.AeroEmptyState("No supported valuation or turnover measures are available.")
        return
    selected_families = st.multiselect(
        "Explore part families",
        options=families,
        default=families,
        key="inventory_value_families",
    )
    visible = df[df["part_family"].isin(selected_families)]
    if visible.empty:
        ui.AeroEmptyState("Select at least one family to display its saved inventory metrics.")
        return
    measure = st.selectbox(
        "Compare by",
        list(available_measures),
        key="inventory_value_measure",
    )
    measure_key, axis_title, is_currency = available_measures[measure]
    visible = visible.sort_values(measure_key, ascending=False)
    ui.AeroChartPanel(
        title=f"{measure} by part family",
        description="Select a saved valuation or turnover measure for the selected families.",
        render_fn=lambda data: charts.render(
            charts.bar_chart(
                f"{measure} by family",
                data["part_family"].astype(str).tolist(),
                [float(value) for value in data[measure_key].tolist()],
                x_title=axis_title,
                y_title="Part family",
                horizontal=True,
                color=charts.SKY,
                height=320,
            )
        ),
        df=visible[["part_family", "n_parts", measure_key]],
        caption=(
            f"{measure} comes from the saved synthetic inventory valuation report."
            + (" USD." if is_currency else " No turnover values are recomputed.")
        ),
        show_table=False,
    )
    with st.expander("Selected family values", expanded=False):
        st.dataframe(
            visible[["part_family", "n_parts", measure_key]],
            width="stretch",
            hide_index=True,
        )
    ui.csv_export_button(
        visible[["part_family", "n_parts", measure_key]],
        f"inventory_{measure_key}_by_family.csv",
    )


def _render_stockout(inv: dict[str, Any]) -> None:
    ui.section("Stockout Risk")
    risk = inv.get("stockout_risk", []) or []
    if not risk:
        st.info("No stockout risk records.")
        return
    categories: dict[str, int] = {}
    for r in risk:
        cat = r.get("risk_category", "Unknown")
        categories[cat] = categories.get(cat, 0) + 1
    category_names = list(categories)
    ui.AeroChartPanel(
        title="Stockout risk profile",
        description="Saved part counts by synthetic risk category.",
        render_fn=lambda: charts.render(
            charts.bar_chart(
                "Stockout risk profile",
                category_names,
                [float(categories[name]) for name in category_names],
                x_title="Parts",
                y_title="Risk category",
                color=charts.AMBER,
                height=300,
            )
        ),
        caption="Categories are estimated from synthetic inventory data.",
        show_table=False,
    )
    ranked = sorted(risk, key=lambda r: r.get("stockout_probability", 0.0), reverse=True)
    ui.section("Highest stockout-probability parts")
    top_parts = [
            {
                "Part": r.get("part_number"),
                "Family": r.get("part_family"),
                "Shop": r.get("shop_id"),
                "Stockout Prob.": round(r.get("stockout_probability", 0.0), 4),
                "Fill Rate": round(r.get("fill_rate", 0.0), 4),
                "Risk": r.get("risk_category"),
            }
            for r in ranked[:15]
        ]
    ui.data_table(top_parts)
    with st.expander("All stockout-risk records", expanded=False):
        ui.data_table(
            [
                {
                    "Part": r.get("part_number"),
                    "Family": r.get("part_family"),
                    "Shop": r.get("shop_id"),
                    "Stockout Prob.": round(r.get("stockout_probability", 0.0), 4),
                    "Fill Rate": round(r.get("fill_rate", 0.0), 4),
                    "Risk": r.get("risk_category"),
                }
                for r in ranked
            ],
            max_rows=200,
        )


def _render_reorder(inv: dict[str, Any]) -> None:
    ui.section("Reorder Points & Safety Stock")
    rop = inv.get("reorder_points", []) or []
    if not rop:
        st.info("No reorder point records.")
        return
    table_rows = [
            {
                "Part": r.get("part_number"),
                "Family": r.get("part_family"),
                "Shop": r.get("shop_id"),
                "Lead Time (wk)": round(r.get("lead_time_weeks", 0.0), 2),
                "Service Level": r.get("service_level"),
                "ROP": round(r.get("reorder_point", 0.0), 1),
                "Safety Stock": round(r.get("safety_stock", 0.0), 1),
            }
            for r in rop[:20]
        ]
    ui.data_table(table_rows)
    with st.expander("Full reorder-point records", expanded=False):
        ui.data_table(
            [
                {
                    "Part": r.get("part_number"),
                    "Family": r.get("part_family"),
                    "Shop": r.get("shop_id"),
                    "Lead Time (wk)": round(r.get("lead_time_weeks", 0.0), 2),
                    "Service Level": r.get("service_level"),
                    "ROP": round(r.get("reorder_point", 0.0), 1),
                    "Safety Stock": round(r.get("safety_stock", 0.0), 1),
                }
                for r in rop[:200]
            ],
            max_rows=200,
        )
    if rop:
        import pandas as pd

        df = pd.DataFrame(rop[:200])
        ui.csv_export_button(df, "reorder_points.csv")
        ui.export_section(
            {"reorder_points": df},
            "inventory_reorder_points",
            source_lineage="Synthetic MRO inventory (seed=42)",
            synthetic=True,
            label="Export reorder points (CSV + HTML)",
        )


def _render_recommendations(inv: dict[str, Any]) -> None:
    ui.section("Replenishment Recommendations")
    recs = inv.get("recommendations", []) or []
    if not recs:
        st.info("No recommendations generated.")
        return

    shops = sorted({r.get("shop_id") for r in recs if r.get("shop_id")})
    families = sorted({r.get("part_family") for r in recs if r.get("part_family")})
    priorities = sorted({r.get("priority") for r in recs if r.get("priority")})

    c1, c2, c3 = st.columns(3)
    with c1:
        f_shop = st.multiselect("Shop", shops, default=[], key="inv_shop")
    with c2:
        f_fam = st.multiselect("Family", families, default=[], key="inv_fam")
    with c3:
        f_pri = st.multiselect("Priority", priorities, default=[], key="inv_pri")

    def _match(r: dict[str, Any]) -> bool:
        if f_shop and r.get("shop_id") not in f_shop:
            return False
        if f_fam and r.get("part_family") not in f_fam:
            return False
        return not (f_pri and r.get("priority") not in f_pri)

    filtered = [r for r in recs if _match(r)]
    st.write(f"Showing {len(filtered)} of {len(recs)} recommendations.")
    recommendation_rows = [
            {
                "Part": r.get("part_number"),
                "Shop": r.get("shop_id"),
                "Type": r.get("recommendation_type"),
                "Priority": r.get("priority"),
                "Current": round(r.get("current_value", 0.0), 1),
                "Recommended": round(r.get("recommended_value", 0.0), 1),
                "Change %": round(r.get("change_pct", 0.0), 1),
            }
            for r in filtered[:15]
        ]
    ui.data_table(recommendation_rows, max_rows=15)
    with st.expander("All matching recommendations", expanded=False):
        ui.data_table(
            [
                {
                    "Part": r.get("part_number"),
                    "Shop": r.get("shop_id"),
                    "Type": r.get("recommendation_type"),
                    "Priority": r.get("priority"),
                    "Current": round(r.get("current_value", 0.0), 1),
                    "Recommended": round(r.get("recommended_value", 0.0), 1),
                    "Change %": round(r.get("change_pct", 0.0), 1),
                }
                for r in filtered[:200]
            ],
            max_rows=200,
        )
    if filtered:
        selected_key = st.selectbox(
            "Inspect recommendation rationale",
            options=list(range(len(filtered))),
            format_func=lambda index: (
                f"{filtered[index].get('part_number')} · "
                f"{filtered[index].get('shop_id')} · "
                f"{filtered[index].get('recommendation_type')}"
            ),
            key="inv_recommendation_detail",
        )
        rationale = filtered[selected_key].get("rationale")
        if rationale:
            st.info(str(rationale))
    if filtered:
        import pandas as pd

        df = pd.DataFrame(filtered[:200])
        ui.csv_export_button(df, "replenishment_recommendations.csv")
        ui.export_section(
            {"replenishment_recommendations": df},
            "inventory_replenishment_recommendations",
            source_lineage="Synthetic MRO inventory (seed=42)",
            synthetic=True,
            label="Export replenishment recommendations (CSV + HTML)",
        )


def render() -> None:
    """Render the Inventory Analytics page."""
    ui.AeroCommandHeader(
        title="Inventory Intelligence",
        subtitle="Reorder points, safety stock, stockout risk, slow-moving, "
        "valuation and scenarios",
        source_kinds=["synthetic_mro"],
        status="Dataset status: Synthetic MRO (seed=42)",
    )
    inv = dl.load_inventory_analysis()
    if inv is None:
        ui.missing_artifact("inventory analysis", "reports/inventory/inventory_analysis.json")
        return

    valuation = inv.get("valuation_summary", {}) or {}
    metadata = inv.get("metadata", {}) or {}
    ui.kpi_row(
        [
            {
                "label": "Inventory value",
                "value": ui.fmt_money(valuation.get("total_inventory_value", 0.0)),
                "helper": "Synthetic current-stock estimate",
            },
            {
                "label": "Parts in scope",
                "value": ui.fmt_num(metadata.get("n_parts", 0), 0),
                "helper": "Saved inventory analysis",
            },
            {
                "label": "Stock-risk assessments",
                "value": ui.fmt_num(len(inv.get("stockout_risk", []) or []), 0),
                "helper": "Synthetic part-level estimates",
            },
        ]
    )
    composition_tab, stock_tab, slow_tab, evidence_tab = st.tabs(
        ["Part-family value", "Stock & reorder", "Slow-moving inventory", "Evidence & assumptions"]
    )
    with composition_tab:
        _render_value_and_risk_charts(inv)
    with stock_tab:
        _render_stockout(inv)
        _render_reorder(inv)
        _render_recommendations(inv)
    with slow_tab:
        _render_slow_moving(inv)
    with evidence_tab:
        _render_overview(inv)
        _render_valuation(inv)
        _render_scenarios(inv)
        with st.expander("Inventory report freshness", expanded=False):
            ui.freshness_badge(
                dl.REPORTS_DIR / "inventory" / "inventory_analysis.json",
                "Inventory analysis freshness",
            )
