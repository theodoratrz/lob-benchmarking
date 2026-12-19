| Model | k | day 8 | day 9 | day 10 |
|---|---|---|---|---|
| Logistic regression | 1 | 0.397 | 0.398 | 0.410 |
| Logistic regression | 2 | 0.439 | 0.438 | 0.447 |
| Logistic regression | 3 | 0.436 | 0.432 | 0.437 |
| Logistic regression | 5 | 0.436 | 0.432 | 0.428 |
| Logistic regression | 10 | 0.437 | 0.427 | 0.413 |
| XGBoost | 1 | 0.542 ± 0.001 | 0.207 ± 0.000 | 0.223 ± 0.012 |
| XGBoost | 2 | 0.657 ± 0.001 | 0.242 ± 0.002 | 0.254 ± 0.001 |
| XGBoost | 3 | 0.614 ± 0.001 | 0.271 ± 0.001 | 0.277 ± 0.002 |
| XGBoost | 5 | 0.566 ± 0.000 | 0.302 ± 0.000 | 0.298 ± 0.002 |
| XGBoost | 10 | 0.510 ± 0.000 | 0.362 ± 0.004 | 0.402 ± 0.002 |
| LightGBM | 1 | 0.537 ± 0.002 | 0.203 ± 0.001 | 0.208 ± 0.003 |
| LightGBM | 2 | 0.649 ± 0.000 | 0.248 ± 0.002 | 0.260 ± 0.000 |
| LightGBM | 3 | 0.603 ± 0.001 | 0.273 ± 0.001 | 0.279 ± 0.002 |
| LightGBM | 5 | 0.552 ± 0.000 | 0.306 ± 0.001 | 0.298 ± 0.003 |
| LightGBM | 10 | 0.486 ± 0.001 | 0.339 ± 0.002 | 0.332 ± 0.001 |

Macro F1 on each test day separately (day 8, 9, 10 = one test file each), mean ± sample SD over seeds.

Data: the published FI-2010 z-score files (no auction, fold 7), rolling-normalised: test days 9 and 10 use the statistics of days 1-8 and 1-9, not of the training days. Secondary table.
