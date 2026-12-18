| Model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| Logistic regression | 0.402 (n=1) | 0.441 (n=1) | 0.435 (n=1) | 0.433 (n=1) | 0.427 (n=1) |
| XGBoost | 0.540 ± 0.000 (n=3) | 0.653 ± 0.000 (n=3) | 0.611 ± 0.001 (n=3) | 0.564 ± 0.000 (n=3) | 0.503 ± 0.001 (n=3) |
| LightGBM | 0.531 ± 0.001 (n=3) | 0.642 ± 0.000 (n=3) | 0.596 ± 0.000 (n=3) | 0.546 ± 0.001 (n=3) | 0.479 ± 0.002 (n=3) |

Macro F1 on the test days (8-10), mean ± sample SD over seeds; n = number of seeds (n=1: deterministic model, one run). Horizon k in events. Machines: Apple M4.
