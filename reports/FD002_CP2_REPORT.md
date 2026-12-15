# FD002 Phase 3 CP2 — Candidate Regressors and Model Selection

Selected model (primary metric: validation row-level RMSE): **HistGradientBoosting** (macro-RMSE winner: HistGradientBoosting).

## Validation comparison (engine-disjoint split, seed 42, cap 125)

| Model | MAE | RMSE | R² | Macro-eng RMSE | Eng-MAE med |
|---|---|---|---|---|---|
| DummyMean | 36.936 | 41.690 | -0.0001 | 41.853 | 36.87 |
| DummyMedian | 35.818 | 44.783 | -0.1539 | 45.452 | 36.62 |
| LinearRegression | 15.817 | 19.821 | 0.7740 | 19.452 | 14.86 |
| Ridge | 15.817 | 19.821 | 0.7740 | 19.452 | 14.86 |
| RandomForest | 13.282 | 18.498 | 0.8031 | 17.772 | 12.30 |
| GradientBoosting | 12.971 | 18.143 | 0.8106 | 17.380 | 12.17 |
| HistGradientBoosting | 12.839 | 18.053 | 0.8125 | 17.288 | 12.10 |

## Residual analysis (selected model, validation)

- Residual mean 2.376, std 17.896, range [-63.8, 74.1].
- By true-RUL bucket (MAE / bias): 0-25: 5.47/+3.64 (n=1352); 26-50: 18.58/+15.14 (n=1300); 51-75: 24.71/+20.22 (n=1300); 76-100: 18.18/+11.74 (n=1300); 101-125: 9.18/-7.52 (n=5424).

Frozen artifact: `models/fd002_rul_cp2_selected_v1.pkl`. Official test evaluation (exactly once, after freezing) is recorded in `reports/fd002_official_test_evaluation_v1.json` when enabled.

## Official FD002 test evaluation (final-cycle, exactly once)

- Selected model: HistGradientBoosting
- n engines: 259
- MAE 19.517, RMSE 28.544, R² 0.7183, bias -7.089.
