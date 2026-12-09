# Inventory Analytics Report

**SYNTHETIC DATA — Not Real Airline Records**

**Generated:** 2026-11-22 19:56:56
**Source:** synthetic_inventory_v1
**Parts Analyzed:** 150
**Part Families:** AIRFRAME, AVIONICS, ENGINE
**Shops:** SHOP_01, SHOP_02, SHOP_03, SHOP_04, SHOP_05

## 1. Data Validation

- **Rows:** 150
- **Unique Parts:** 150
- **Valid:** ✅ PASS

## 2. Demand Analysis

- **Total Parts:** 150
- **Families:** 3
- **Shops:** 5

### Demand Pattern Distribution

- AIRFRAME: Smooth=0, Erratic=0, Intermittent=0, Lumpy=50
- AVIONICS: Smooth=0, Erratic=50, Intermittent=0, Lumpy=0
- ENGINE: Smooth=50, Erratic=0, Intermittent=0, Lumpy=0

## 3. Reorder Points

- **Average ROP:** 17.6
- **Average Safety Stock:** 6.1
- **Average Lead Time Demand:** 11.5

## 4. Stockout Risk

| Risk Category | Count |
|---------------|-------|
| Low | 0 |
| Medium | 39 |
| High | 67 |
| Critical | 44 |

## 5. Slow-Moving Inventory

- **Total Parts:** 150
- **Non-Moving:** 0
- **Slow-Moving:** 0
- **Critical Slow-Moving:** 0
- **Non-Moving Inventory Value:** $0.00
- **Slow-Moving Inventory Value:** $0.00

## 6. Inventory Valuation & Turnover

- **Total Inventory Value:** $10,217,840.81
- **Total ROP Value:** $9,898,521.97
- **Total Safety Stock Value:** $3,077,634.95
- **Total Annual Demand Cost:** $127,360,962.98
- **Overall Inventory Turnover:** 12.46 times/year
- **Overall Days of Inventory:** 24.1 days

### By Family

- AIRFRAME: 50 parts, $111,843.90 value, 20.25 turns/year
- AVIONICS: 50 parts, $1,441,912.61 value, 15.40 turns/year
- ENGINE: 50 parts, $8,664,084.30 value, 11.88 turns/year

## 7. Scenario Comparison

| Scenario | Service Level | Safety Stock Value | Holding Cost | Stockout Cost | Total Cost |
|----------|---------------|--------------------|--------------|---------------|------------|
| Baseline (current service levels) | 95% | $3,077,634.95 | $615,526.99 | $3,155,706.17 | $3,771,233.16 |
| High Service (99%) | 99% | $3,077,634.95 | $615,526.99 | $3,155,706.17 | $3,771,233.16 |
| Low Service (90%) | 90% | $3,077,634.95 | $615,526.99 | $3,155,706.17 | $3,771,233.16 |

- **Best Total Cost:** Baseline (current service levels) ($3,771,233.16)
- **Lowest Stockout:** Baseline (current service levels) (6.18%)

## 8. Recommendations

- **Total:** 421
- **Estimated Annual Cost Impact:** $3,019,798.99

### By Priority

- Critical: 48
- High: 155
- Medium: 68
- Low: 150

### By Type

- adjust_rop: 92
- review: 111
- adjust_ss: 68
- adjust_qty: 150

## 9. Key Assumptions & Limitations

1. **All data is SYNTHETIC** — generated for development/testing only
2. **Demand distribution:** Assumed normal (i.i.d. weekly)
3. **Lead time:** Constant or normal distribution (specified per part)
4. **Service level:** Target-based (95% default), z-score from normal
5. **Safety stock:** Normal approximation (Z × σ_LTD)
6. **Stockout probability:** P(LTD > ROP) under normal assumption
7. **Fill rate:** 1 - E[shortage] / order quantity
8. **EOQ:** Standard formula √(2DS/H) with assumed order cost
9. **No supplier constraints:** Unlimited capacity, no MOQs
10. **No perishability/obsolescence:** All parts have infinite shelf life
11. **Scenario outputs are ESTIMATES** — not realized savings or costs
12. **Holding cost rate:** 20% of unit cost per year (assumption)
13. **Stockout cost:** 10x unit cost per stockout (assumption)

---

*End of Report*