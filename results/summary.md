# Results

## Cross-validation (5-fold, 400,000 crashes up to 2024, 23.5% serious)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| majority baseline | 0.500 ± 0.000 | 0.235 ± 0.000 |
| logistic regression | 0.756 ± 0.001 | 0.539 ± 0.003 |
| random forest | 0.793 ± 0.000 | 0.606 ± 0.003 |
| xgboost | 0.791 ± 0.001 | 0.606 ± 0.003 |
| lightgbm | 0.799 ± 0.001 | 0.617 ± 0.003 |

## Time-based test (train: 2,147,231 crashes up to 2024; test: 162,283 crashes in 2025-2026, 44.2% serious)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| majority baseline | 0.500 | 0.442 |
| logistic regression | 0.729 | 0.689 |
| random forest | 0.729 | 0.711 |
| xgboost | 0.742 | 0.719 |
| lightgbm | 0.747 | 0.726 |

LightGBM at different decision thresholds (chosen on cross-validation, not on the test):

| Threshold | Value | Precision | Recall | F1 |
|---|---|---|---|---|
| best_f1 | 0.555 | 0.614 | 0.660 | 0.636 |
| recall_75 | 0.435 | 0.553 | 0.825 | 0.662 |
| default_0.5 | 0.500 | 0.583 | 0.741 | 0.653 |

## Ablation (LightGBM, 3-fold PR-AUC)

| Removed | PR-AUC | Change |
|---|---|---|
| nothing | 0.6154 | |
| number of vehicles | 0.5906 | -0.0247 |
| bike involved | 0.5687 | -0.0466 |
| late night | 0.6155 | +0.0001 |
| street risk score | 0.6065 | -0.0088 |
| coordinates | 0.6106 | -0.0048 |
| borough | 0.6148 | -0.0006 |
| contributing factors | 0.5506 | -0.0648 |
| vehicle type | 0.5972 | -0.0182 |
| time of day / week / year | 0.6126 | -0.0028 |
