| Model | k | day 8 | day 9 | day 10 |
|---|---|---|---|---|
| Logistic regression | 1 | 0.397 | 0.400 | 0.412 |
| Logistic regression | 2 | 0.439 | 0.440 | 0.445 |
| Logistic regression | 3 | 0.436 | 0.434 | 0.435 |
| Logistic regression | 5 | 0.436 | 0.434 | 0.426 |
| Logistic regression | 10 | 0.437 | 0.425 | 0.409 |
| XGBoost | 1 | 0.542 ± 0.000 | 0.545 ± 0.002 | 0.528 ± 0.002 |
| XGBoost | 2 | 0.658 ± 0.000 | 0.653 ± 0.000 | 0.645 ± 0.001 |
| XGBoost | 3 | 0.613 ± 0.001 | 0.613 ± 0.000 | 0.595 ± 0.000 |
| XGBoost | 5 | 0.566 ± 0.000 | 0.570 ± 0.001 | 0.545 ± 0.002 |
| XGBoost | 10 | 0.510 ± 0.000 | 0.500 ± 0.002 | 0.498 ± 0.002 |
| LightGBM | 1 | 0.535 ± 0.001 | 0.538 ± 0.001 | 0.510 ± 0.001 |
| LightGBM | 2 | 0.649 ± 0.001 | 0.645 ± 0.001 | 0.623 ± 0.001 |
| LightGBM | 3 | 0.603 ± 0.000 | 0.605 ± 0.002 | 0.570 ± 0.002 |
| LightGBM | 5 | 0.553 ± 0.001 | 0.552 ± 0.002 | 0.526 ± 0.002 |
| LightGBM | 10 | 0.487 ± 0.001 | 0.474 ± 0.002 | 0.486 ± 0.003 |

Macro F1 on each test day separately (day 8, 9, 10 = one test file each), mean ± sample SD over seeds.

Data: FI-2010, no auction, fold 7, z-scored with the statistics of training days 1-7 (days 9 and 10: our own normalisation; see docs/REPRODUCIBILITY.md).
