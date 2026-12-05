| Model | Type | Eval MAPE | Eval Median APE | Eval R² (log) | Eval within 20% | Future MAPE | Future R² (log) | Train s |
|---|---|---|---|---|---|---|---|---|
| lightgbm | ensemble | 0.265 | 0.172 | 0.834 | 55.8% | 0.356 | 0.764 | 6.5 |
| xgboost | ensemble | 0.267 | 0.164 | 0.828 | 57.5% | 0.481 | 0.638 | 16.3 |
| catboost | ensemble | 0.268 | 0.180 | 0.836 | 54.3% | 0.344 | 0.778 | 86.5 |
| decision_tree | baseline | 0.334 | 0.213 | 0.755 | 47.6% | 0.408 | 0.685 | 0.4 |
| linear_regression | baseline | 0.363 | 0.235 | 0.732 | 44.0% | 0.390 | 0.715 | 0.5 |
