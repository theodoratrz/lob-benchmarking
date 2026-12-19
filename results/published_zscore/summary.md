| Model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| Logistic regression | 0.401 (n=1) | 0.441 (n=1) | 0.435 (n=1) | 0.433 (n=1) | 0.428 (n=1) |
| XGBoost | 0.375 ± 0.002 (n=3) | 0.447 ± 0.001 (n=3) | 0.453 ± 0.001 (n=3) | 0.450 ± 0.001 (n=3) | 0.451 ± 0.001 (n=3) |
| LightGBM | 0.368 ± 0.002 (n=3) | 0.447 ± 0.001 (n=3) | 0.446 ± 0.001 (n=3) | 0.440 ± 0.001 (n=3) | 0.419 ± 0.001 (n=3) |

Macro F1 on the test days (8-10), mean ± sample SD over seeds; n = number of seeds (n=1: deterministic model, one run). Horizon k in events. Machines: Apple M4.

Data: the published FI-2010 z-score files (no auction, fold 7), rolling-normalised: test days 9 and 10 use the statistics of days 1-8 and 1-9, not of the training days. Secondary table.
