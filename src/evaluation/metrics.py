"""
Loads pre-computed F1 results for all models and horizons, produces:
  1. A formatted console table
  2. A CSV saved to results/metrics.csv
  3. A heatmap saved to results/plots/metrics_heatmap.png

All results are passed in as a nested dict — no model is re-run here.

Input contract:
    results = {
        "Logistic":  {1: {0: f1, 1: f1, 2: f1}, 3: {...}, 5: {...}, 10: {...}},
        "XGBoost":   {1: {0: f1, 1: f1, 2: f1}, ...},
        "LightGBM":  {1: {0: f1, 1: f1, 2: f1}, ...},
        "DeepLOB":   {1: {0: f1, 1: f1, 2: f1}, ...},
    }

Output contract:
    - Prints formatted table to stdout
    - Saves results/metrics.csv
    - Saves results/plots/metrics_heatmap.png
"""
from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


CLASS_NAMES = {0: "Down", 1: "Stat", 2: "Up"}
HORIZONS    = [1, 3, 5, 10]
MODELS      = ["Logistic", "XGBoost", "LightGBM", "DeepLOB"]


def build_dataframe(results: dict) -> pd.DataFrame:
    """
    Flatten nested results dict into a tidy DataFrame.

    Columns: Model | Horizon | Down | Stat | Up | Macro_F1
    """
    rows = []
    for model, horizon_results in results.items():
        for k, class_f1 in horizon_results.items():
            rows.append({
                "Model":     model,
                "Horizon":   k,
                "Down":      class_f1[0],
                "Stat":      class_f1[1],
                "Up":        class_f1[2],
                "Macro_F1":  round((class_f1[0] + class_f1[1] + class_f1[2]) / 3, 4),
            })
    return pd.DataFrame(rows)


def print_table(df: pd.DataFrame) -> None:
    """Print a readable per-horizon comparison table."""
    for k in HORIZONS:
        print(f"\n── k={k} ──────────────────────────────")
        sub = df[df["Horizon"] == k][["Model", "Down", "Stat", "Up", "Macro_F1"]]
        sub = sub.set_index("Model").reindex(MODELS)
        print(sub.to_string(float_format=lambda x: f"{x:.4f}"))


def save_csv(df: pd.DataFrame, path: str = "results/metrics.csv") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\nSaved metrics to {path}")


def plot_heatmap(df: pd.DataFrame, path: str = "results/plots/metrics_heatmap.png") -> None:
    """
    4-panel heatmap: one panel per horizon k.
    Rows = models, columns = Down / Stat / Up / Macro_F1.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(20, 4.5))
    gs  = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.05], wspace=0.15)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    cax  = fig.add_subplot(gs[0, 4])
    fig.suptitle("F1 Score Heatmap — All Models × Horizons", fontsize=14, fontweight="bold")

    cols = ["Down", "Stat", "Up", "Macro_F1"]
    vmin, vmax = 0.0, 1.0

    for i, (ax, k) in enumerate(zip(axes, HORIZONS)):
        sub = df[df["Horizon"] == k].set_index("Model").reindex(MODELS)[cols]
        data = sub.values.astype(float)

        im = ax.imshow(data, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
        if i == 0:
            ax.set_yticks(range(len(MODELS)))
            ax.set_yticklabels(MODELS, fontsize=9)
        else:
            ax.set_yticks([])
        ax.set_title(f"k={k}", fontsize=11)

        for r in range(len(MODELS)):
            for c in range(len(cols)):
                val = data[r, c]
                color = "black" if 0.35 < val < 0.75 else "white"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    fig.colorbar(im, cax=cax, label="F1 Score")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap to {path}")


def plot_macro_f1(df: pd.DataFrame, path: str = "results/plots/macro_f1_by_horizon.png") -> None:
    """Line chart of macro-averaged F1 per model across horizons."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]
    for model, marker in zip(MODELS, markers):
        sub = df[df["Model"] == model].sort_values("Horizon")
        ax.plot(sub["Horizon"], sub["Macro_F1"], marker=marker, label=model, linewidth=2)

    ax.set_xlabel("Prediction Horizon (k)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Macro F1 by Horizon — All Models")
    ax.set_xticks(HORIZONS)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved macro F1 plot to {path}")


if __name__ == "__main__":
    # Plug in all results here — no models are re-run
    results = {
        "Logistic": {
            1:  {0: 0.278, 1: 0.648, 2: 0.293},
            3:  {0: 0.308, 1: 0.679, 2: 0.345},
            5:  {0: 0.330, 1: 0.625, 2: 0.365},
            10: {0: 0.357, 1: 0.559, 2: 0.396},
        },
        "XGBoost": {
            1:  {0: 0.428, 1: 0.790, 2: 0.425},
            3:  {0: 0.559, 1: 0.846, 2: 0.556},
            5:  {0: 0.525, 1: 0.794, 2: 0.522},
            10: {0: 0.506, 1: 0.701, 2: 0.501},
        },
        "LightGBM": {
            1:  {0: 0.424, 1: 0.764, 2: 0.421},
            3:  {0: 0.557, 1: 0.826, 2: 0.550},
            5:  {0: 0.528, 1: 0.764, 2: 0.521},
            10: {0: 0.510, 1: 0.652, 2: 0.503},
        },
        "DeepLOB": {
            1:  {0: 0.6120, 1: 0.8834, 2: 0.6339},
            3:  {0: 0.5158, 1: 0.7672, 2: 0.5003},
            5:  {0: 0.6361, 1: 0.7975, 2: 0.6365},
            10: {0: 0.6922, 1: 0.7954, 2: 0.7097},
        },
    }

    df = build_dataframe(results)
    print_table(df)
    save_csv(df)
    plot_heatmap(df)
    plot_macro_f1(df)