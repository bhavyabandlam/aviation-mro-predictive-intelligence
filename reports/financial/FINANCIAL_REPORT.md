# Financial Analytics Report

**SYNTHETIC DATA — Not Real Airline Records**

**Generated:** 2026-11-16 21:54:13
**Financial Data Source:** synthetic_financial_v1
**Inventory Data Source:** synthetic_inventory_v1

## Executive Summary

- **Baseline Annual Maintenance Cost:** $897,875,875
- **Best Scenario (Combined Optimization):** $710,419,033 ($187,456,842 savings)
- **Worst Scenario (Fleet Growth):** $1,032,557,256 ($134,681,381 increase)

## Cost Breakdown

| Category | Cost | % of Total |
|----------|------|------------|
| Labor Cost | $23,586,680 | 2.6% |
| Parts Cost | $127,360,963 | 14.2% |
| Downtime Cost | $742,846,000 | 82.7% |
| Holding Cost | $926,526 | 0.1% |
| Stockout Cost | $3,155,706 | 0.4% |
| **Total** | **$897,875,875** | **100.0%** |

## Financial KPIs

| KPI | Value | Unit |
|-----|-------|------|
| Cost per Flight Hour | 3,790.20 | USD/flight_hour |
| Maintenance Cost % Revenue | 40.68 | % |
| Inventory Turnover | 27.49 | times/year |
| Stockout Rate | 0.33 | % |
| Labor Utilization | 37.42 | % |
| Predictive Maintenance Avoidance | 148,569,200.00 | USD/year |
| Predictive Maintenance ROI (Year 1) | 29,693.84 | % |

## Scenario Analysis

| Scenario | Total Cost | vs Baseline | Change |
|----------|------------|-------------|--------|
| Baseline | $897,875,875 | — | — |
| Predictive Maintenance | $751,380,538 | $-146,495,337 (-16.3%) | Predictive maintenance with 20% downtime reduction |
| Inventory Optimization | $900,768,798 | $+2,892,924 (+0.3%) | Optimized inventory with 15% holding and 25% stockout reduction |
| Fleet Growth | $1,032,557,256 | $+134,681,381 (+15.0%) | Fleet size increases by 15%, proportional cost increase |
| Labor Efficiency | $873,231,827 | $-24,644,048 (-2.7%) | Labor efficiency improvement of 10% |
| Supplier Cost Change | $911,020,194 | $+13,144,319 (+1.5%) | Supplier parts cost increase by 10% |
| Supplier Cost Change | $891,303,715 | $-6,572,160 (-0.7%) | Supplier parts cost decrease by 5% |
| Combined Optimization | $710,419,033 | $-187,456,842 (-20.9%) | Predictive maintenance + inventory optimization + labor efficiency |

## Labor Costs by Shop

| Shop | Technicians | Base Rate | Total Cost | Hours | Utilization | Overtime Cost |
|------|-------------|-----------|------------|-------|-------------|---------------|
| SHOP_01 | 45 | $153.73 | $4,851,600 | 32,344 | 29.0% | $0 |
| SHOP_02 | 38 | $139.03 | $2,839,200 | 20,280 | 21.5% | $0 |
| SHOP_03 | 32 | $139.37 | $7,342,920 | 54,392 | 68.5% | $0 |
| SHOP_04 | 28 | $139.90 | $4,813,120 | 37,024 | 53.3% | $0 |
| SHOP_05 | 40 | $143.30 | $3,739,840 | 25,792 | 26.0% | $0 |

## Parts Costs by Family

| Family | Parts | Annual Demand | Avg Unit Cost | Annual Parts Cost | Inventory Cost |
|--------|-------|---------------|---------------|-------------------|----------------|
| ENGINE | 50 | 20,800 | $4,956.98 | $102,886,377 | $387,856 |
| AVIONICS | 50 | 10,400 | $2,129.68 | $22,209,346 | $177,674 |
| AIRFRAME | 50 | 5,200 | $432.66 | $2,265,240 | $56,468 |

## Downtime Costs by Fleet Type

| Fleet Type | Part Family | Aircraft | Downtime/Event (hrs) | Cost/Hour | Cost/Event | Annual Events | Annual Cost |
|------------|-------------|----------|---------------------|-----------|------------|---------------|-------------|
| NARROW_BODY | ENGINE | 46 | 67.5 | $12,000 | $810,000 | 312 | $252,720,000 |
| NARROW_BODY | AVIONICS | 46 | 24.8 | $12,000 | $297,600 | 312 | $92,851,200 |
| NARROW_BODY | AIRFRAME | 46 | 13.2 | $12,000 | $158,400 | 312 | $49,420,800 |
| WIDE_BODY | ENGINE | 17 | 61.8 | $28,000 | $1,730,400 | 130 | $224,952,000 |
| WIDE_BODY | AVIONICS | 17 | 15.8 | $28,000 | $442,400 | 130 | $57,512,000 |
| WIDE_BODY | AIRFRAME | 17 | 6.2 | $28,000 | $173,600 | 130 | $22,568,000 |
| REGIONAL | ENGINE | 23 | 74.7 | $5,000 | $373,500 | 78 | $29,133,000 |
| REGIONAL | AVIONICS | 23 | 17.8 | $5,000 | $89,000 | 78 | $6,942,000 |
| REGIONAL | AIRFRAME | 23 | 17.3 | $5,000 | $86,500 | 78 | $6,747,000 |

## Scenario Assumptions

### Predictive Maintenance

- Downtime reduced by 20%
- Parts cost increases 2% (proactive replacements)
- Stockout cost reduced 15% (better planning)
- Labor cost unchanged
- No implementation cost included

### Inventory Optimization

- Holding cost reduced by 15% (better EOQ, safety stock)
- Stockout cost reduced by 25% (improved availability)
- Parts cost increases 3% (more frequent orders)
- Labor and downtime unchanged

### Fleet Growth

- All variable costs scale with fleet size (+15%)
- No economies of scale assumed
- Labor, parts, downtime, holding, stockout all scale equally

### Labor Efficiency

- Labor cost reduced by 10% (training, tools, processes)
- Downtime reduced by 3% (faster turnaround)
- Parts, holding, stockout costs unchanged

### Supplier Cost Change

- Parts unit cost changes by 10%
- Holding cost scales with unit cost
- Stockout cost scales with unit cost
- Labor and downtime unchanged

### Supplier Cost Change

- Parts unit cost changes by -5%
- Holding cost scales with unit cost
- Stockout cost scales with unit cost
- Labor and downtime unchanged

### Combined Optimization

- Labor efficiency: -8%
- Parts cost: +1% net (predictive +2%, inventory +3% offset)
- Downtime: -25% (predictive 20% + labor efficiency synergy)
- Holding cost: -20% (inventory optimization)
- Stockout cost: -30% (predictive + inventory synergy)
- Synergies assumed between initiatives

## Key Assumptions & Limitations

1. **All data is SYNTHETIC** — generated for development/testing only
2. **Labor rates** vary by shop (base + overtime), no regional differences
3. **Downtime costs** include lost revenue, passenger handling, recovery costs
4. **Holding cost rate** fixed at 20% annually across all parts
5. **Stockout cost multiplier** fixed at 10x unit cost (expediting, AOG, penalties)
6. **Fleet mix** assumed constant (60% narrow-body, 25% wide-body, 15% regional)
7. **Demand forecast** from synthetic maintenance demand (Section 9.4)
8. **Inventory parameters** from synthetic inventory (Section 9.5)
9. **No supplier constraints** — unlimited capacity, no MOQs, no lead time cost
10. **No inflation/escalation** — all costs in constant 2026 USD
11. **Predictive maintenance** assumes 20% downtime reduction, no implementation cost
12. **Scenarios** are independent; combined effects may differ from sum of parts

---

*End of Report*