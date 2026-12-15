# FD002 Phase 3 CP3 — Anomaly Detection (IsolationForest)

Algorithm: **IsolationForest**, contamination=0.05, seed=42.

## Split integrity (engine-disjoint, seed 42)

- Train engines: 208 (43083 rows)
- Validation engines: 52 (10676 rows)
- Disjoint: True

## Anomaly statistics (candidates, not confirmed faults)

| Split | Rows | Engines | Candidates | Anomaly rate | Threshold |
|---|---|---|---|---|---|
| Train | 43083 | 208 | 2155 | 0.0500 | 0.0000 |
| Validation | 10676 | 52 | 479 | 0.0449 | 0.0000 |

## Sensor context (descriptive, among flagged validation rows)

| Rank | Sensor | Times in top-|z| among flagged |
|---|---|---|
| 1 | sensor_16_lag1 | 101 |
| 2 | sensor_16_diff1 | 98 |
| 3 | sensor_10_diff1 | 72 |
| 4 | sensor_16_rollmean5 | 52 |
| 5 | sensor_16 | 49 |
| 6 | sensor_10_lag1 | 49 |
| 7 | sensor_10 | 48 |
| 8 | sensor_10_slope5 | 46 |
| 9 | sensor_10_rollmean5 | 42 |
| 10 | sensor_13_diff1 | 40 |

## Limitations

- No official FD002 anomaly/fault labels exist; outputs are unsupervised anomaly candidates, not confirmed faults.
- No precision/recall is claimed (SRS FR-07).
- contamination=0.05 is a documented baseline assumption, not tuned.

Frozen artifact: `models/fd002_anomaly_v1.pkl`. Card: `reports/model_card_fd002_anomaly.json`.
