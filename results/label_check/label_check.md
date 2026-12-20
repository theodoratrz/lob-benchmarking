# Shipped FI-2010 labels vs the published labelling rules

Written by `scripts/check_labels.py` (see its docstring for the rules and columns). Four DecPre fold-7 NoAuction files, all stocks pooled. Shipped labels read with "1 = up".

| rule | k (events) | shipped move share | rule move share (alpha 0.002) | agreement (alpha 0.002) | agreement (matched alpha) | sign agreement |
|---|---|---|---|---|---|---|
| next_mean | 1 | 0.359 | 0.0004 | 0.641 | 0.574 | 0.539 |
| next_mean | 2 | 0.461 | 0.0005 | 0.539 | 0.641 | 0.667 |
| next_mean | 3 | 0.531 | 0.0006 | 0.469 | 0.562 | 0.609 |
| next_mean | 5 | 0.628 | 0.0009 | 0.372 | 0.514 | 0.583 |
| next_mean | 10 | 0.753 | 0.0020 | 0.248 | 0.507 | 0.580 |
| prev_next | 1 | 0.359 | 0.0004 | 0.641 | 0.649 | 0.600 |
| prev_next | 2 | 0.461 | 0.0005 | 0.539 | 0.811 | 0.891 |
| prev_next | 3 | 0.531 | 0.0008 | 0.469 | 0.737 | 0.835 |
| prev_next | 5 | 0.628 | 0.0016 | 0.373 | 0.681 | 0.788 |
| prev_next | 10 | 0.753 | 0.0052 | 0.250 | 0.655 | 0.750 |
