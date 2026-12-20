"""
Do the published labelling rules reproduce the shipped FI-2010 labels?

    uv run python scripts/check_labels.py            # writes results/label_check/

Reads the four DecPre fold-7 NoAuction files (fetched and checked by
fetch_data.sh), whose mid-prices keep their relative changes. For every stock
and horizon h in events (1, 2, 3, 5, 10), with p_t the mid-price:

  next_mean   l_t = (m+(t) - p_t) / p_t, m+(t) the mean of p_{t+1..t+h}:
              the dataset paper's rule (Ntakaris et al., arXiv:1705.03233,
              Eq. 8) and the DeepLOB paper's Eq. 3, which it says FI-2010 uses.
  prev_next   l_t = (m+(t) - m-(t)) / m-(t), m-(t) the mean of p_{t-h+1..t}:
              the DeepLOB paper's Eq. 4 (its LSE labels). Its Eq. 2 sums k+1
              past prices and divides by k; h prices are used here.

A row is up if l_t > alpha, down if l_t < -alpha, else stationary. Two
thresholds: alpha = 0.002 (the dataset paper's), and the alpha that marks the
same share of rows as moves as the shipped labels do. Shipped labels are read
with the dataset record's "1 = up". Rows whose h-step window would leave the
stock are skipped. Results are pooled over the four files and five stocks.

Columns of label_check.csv:
  shipped_move_share   share of rows the shipped labels mark up or down
  rule_move_share      share marked up or down by the rule at alpha 0.002
  agreement_alpha_0.002, agreement_matched_alpha   exact 3-class agreement
  matched_alpha        the alpha giving the shipped move share
  sign_agreement       among rows shipped as up/down with l_t != 0, share where
                       the sign of l_t matches ("1 = up")
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fi2010  # noqa: E402

FILES = ["Train_Dst_NoAuction_DecPre_CF_7.txt", "Test_Dst_NoAuction_DecPre_CF_7.txt",
         "Test_Dst_NoAuction_DecPre_CF_8.txt", "Test_Dst_NoAuction_DecPre_CF_9.txt"]
ALPHA = 0.002


def stock_series(raw_dir: str):
    """(mid-prices, shipped class labels per horizon) for every stock of every file."""
    for name in FILES:
        raw = fi2010.read_raw(os.path.join(raw_dir, name))
        df = fi2010.to_frame(raw, fi2010.parse_filename(name))
        mid = fi2010.mid_price(raw)
        for _, g in df.groupby("stock"):
            idx = g.index.to_numpy()
            yield mid[idx], {h: g[fi2010.label_col(h)].to_numpy() for h in fi2010.HORIZONS}


def rule_values(p: np.ndarray, h: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """l_t for each rule, and the row indices t it is defined for."""
    cs = np.concatenate([[0.0], np.cumsum(p)])
    t = np.arange(h - 1, len(p) - h)                     # both windows inside the stock
    m_next = (cs[t + 1 + h] - cs[t + 1]) / h
    m_prev = (cs[t + 1] - cs[t + 1 - h]) / h
    return {"next_mean": ((m_next - p[t]) / p[t], t),
            "prev_next": ((m_next - m_prev) / m_prev, t)}


def classify(l: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(l > alpha, 2, np.where(l < -alpha, 0, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out", default="results/label_check")
    args = parser.parse_args()

    pooled = {}                                          # (rule, h) -> (l, shipped)
    for p, labels in stock_series(args.raw_dir):
        for h in fi2010.HORIZONS:
            for rule, (l, t) in rule_values(p, h).items():
                pooled.setdefault((rule, h), ([], []))
                pooled[(rule, h)][0].append(l)
                pooled[(rule, h)][1].append(labels[h][t])

    rows = []
    for (rule, h), (ls, ys) in sorted(pooled.items()):
        l, y = np.concatenate(ls), np.concatenate(ys)
        shipped_moves = float(np.mean(y != 1))
        matched = float(np.quantile(np.abs(l), 1.0 - shipped_moves))
        moved = (y != 1) & (l != 0)
        rows.append({
            "rule": rule, "horizon_events": h, "n_rows": int(len(y)),
            "shipped_move_share": shipped_moves,
            "rule_move_share": float(np.mean(classify(l, ALPHA) != 1)),
            "agreement_alpha_0.002": float(np.mean(classify(l, ALPHA) == y)),
            "matched_alpha": matched,
            "agreement_matched_alpha": float(np.mean(classify(l, matched) == y)),
            "sign_agreement": float(np.mean((l[moved] > 0) == (y[moved] == 2))),
        })
    table = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "label_check.csv"), index=False)

    lines = ["# Shipped FI-2010 labels vs the published labelling rules", "",
             "Written by `scripts/check_labels.py` (see its docstring for the rules and columns). "
             "Four DecPre fold-7 NoAuction files, all stocks pooled. Shipped labels read with \"1 = up\".", "",
             "| rule | k (events) | shipped move share | rule move share (alpha 0.002) | agreement (alpha 0.002) "
             "| agreement (matched alpha) | sign agreement |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['rule']} | {r['horizon_events']} | {r['shipped_move_share']:.3f} | "
                     f"{r['rule_move_share']:.4f} | {r['agreement_alpha_0.002']:.3f} | "
                     f"{r['agreement_matched_alpha']:.3f} | {r['sign_agreement']:.3f} |")
    with open(os.path.join(args.out, "label_check.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
