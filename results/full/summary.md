| Model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| Logistic regression | 0.402 (n=1) | 0.441 (n=1) | 0.435 (n=1) | 0.433 (n=1) | 0.427 (n=1) |
| XGBoost | 0.540 ± 0.001 (n=3) | 0.653 ± 0.000 (n=3) | 0.609 ± 0.000 (n=3) | 0.563 ± 0.001 (n=3) | 0.504 ± 0.000 (n=3) |
| LightGBM | 0.531 ± 0.001 (n=3) | 0.642 ± 0.000 (n=3) | 0.597 ± 0.001 (n=3) | 0.547 ± 0.001 (n=3) | 0.483 ± 0.002 (n=3) |

Macro F1 on the test days (8-10), mean ± sample SD over seeds; n = number of seeds (n=1: deterministic model, one run). Horizon k in events. Machines: Apple M4.

Data: FI-2010, no auction, fold 7, z-scored with the statistics of training days 1-7 (days 9 and 10: our own normalisation; see docs/REPRODUCIBILITY.md).
