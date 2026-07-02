"""
Loads pre-computed F1 results for all models and horizons, produces:
  1. A formatted console table
  2. A CSV saved to results/metrics.csv
  3. A heatmap saved to results/plots/metrics_heatmap.png
  4. A line chart saved to results/plots/macro_f1_by_horizon.png

All results are passed in as a nested dict — no model is re-run here.

Input contract:
    results = {
        "Logistic":  {1: {0: f1, 1: f1, 2: f1}, 3: {...}, 5: {...}, 10: {...}},
        "XGBoost":   {1: {0: f1, 1: f1, 2: f1}, ...},
        "LightGBM":  {1: {0: f1, 1: f1, 2: f1}, ...},
        "CNN-LSTM":  {1: {0: f1, 1: f1, 2: f1}, ...},
        "DeepLOB":   {1: {0: f1, 1: f1, 2: f1}, ...},
    }

Output contract:
    - Prints formatted table to stdout
    - Saves results/metrics.csv
    - Saves results/plots/metrics_heatmap.png
    - Saves results/plots/macro_f1_by_horizon.png
"""
from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = {0: "Down", 1: "Stat", 2: "Up"}
HORIZONS    = [1, 3, 5, 10]
MODELS      = ["Logistic", "XGBoost", "LightGBM", "CNN-LSTM", "DeepLOB"]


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
    print("\n" + "="*70)
    print("BENCHMARK RESULTS: F1 SCORES BY HORIZON")
    print("="*70)
    for k in HORIZONS:
        print(f"\n── Prediction Horizon k={k} ──────────────────────────────")
        sub = df[df["Horizon"] == k][["Model", "Down", "Stat", "Up", "Macro_F1"]]
        sub = sub.set_index("Model").reindex(MODELS)
        print(sub.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n" + "="*70 + "\n")


def save_csv(df: pd.DataFrame, path: str = "results/metrics.csv") -> None:
    """Save metrics to CSV."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✓ Saved metrics to {path}")


def plot_heatmap(df: pd.DataFrame, path: str = "results/plots/metrics_heatmap.png") -> None:
    """
    4-panel heatmap: one panel per horizon k.
    Rows = models, columns = Down / Stat / Up / Macro_F1.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig = plt.figure(figsize=(20, 5))
    gs  = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.05], wspace=0.15)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    cax  = fig.add_subplot(gs[0, 4])
    
    fig.suptitle("F1 Score Heatmap — All Models × Horizons", 
                 fontsize=16, fontweight="bold", y=1.00)

    cols = ["Down", "Stat", "Up", "Macro_F1"]
    vmin, vmax = 0.0, 1.0

    for i, (ax, k) in enumerate(zip(axes, HORIZONS)):
        sub = df[df["Horizon"] == k].set_index("Model").reindex(MODELS)[cols]
        data = sub.values.astype(float)

        im = ax.imshow(data, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=10)
        if i == 0:
            ax.set_yticks(range(len(MODELS)))
            ax.set_yticklabels(MODELS, fontsize=10)
        else:
            ax.set_yticks([])
        ax.set_title(f"k={k}", fontsize=12, fontweight="bold")

        for r in range(len(MODELS)):
            for c in range(len(cols)):
                val = data[r, c]
                color = "black" if 0.35 < val < 0.75 else "white"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center",
                        fontsize=9, color=color, fontweight="bold")

    cbar = fig.colorbar(im, cax=cax, label="F1 Score")
    cbar.ax.tick_params(labelsize=9)
    
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved heatmap to {path}")


def plot_macro_f1(df: pd.DataFrame, path: str = "results/plots/macro_f1_by_horizon.png") -> None:
    """Line chart of macro-averaged F1 per model across horizons."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    markers = ["o", "s", "^", "D", "v"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    
    for model, marker, color in zip(MODELS, markers, colors):
        sub = df[df["Model"] == model].sort_values("Horizon")
        ax.plot(sub["Horizon"], sub["Macro_F1"], 
                marker=marker, label=model, 
                linewidth=2.5, markersize=9, color=color, alpha=0.85)

    ax.set_xlabel("Prediction Horizon (k)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Macro F1 Score", fontsize=12, fontweight="bold")
    ax.set_title("Macro F1 by Prediction Horizon — All Models", 
                 fontsize=14, fontweight="bold", pad=15)
    
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels([f"k={k}" for k in HORIZONS])
    ax.legend(fontsize=11, loc="best", framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_ylim([0.35, 0.80])
    
    # Add subtle background
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")
    
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved macro F1 line chart to {path}")


def main(results: dict) -> pd.DataFrame:
    """
    Main entry point: build DataFrame, print table, save CSV and plots.
    
    Usage:
        from src.evaluation.metrics import main
        results = {...}  # nested dict
        df = main(results)
    """
    df = build_dataframe(results)
    print_table(df)
    save_csv(df)
    plot_heatmap(df)
    plot_macro_f1(df)
    return df


if __name__ == "__main__":
    # ──────────────────────────────────────────────────────────────────
    # Complete benchmark results: all models × all horizons
    # ──────────────────────────────────────────────────────────────────
    results = {
        "Logistic": {
            1:  {0: 0.2780, 1: 0.6480, 2: 0.2930},
            3:  {0: 0.3080, 1: 0.6790, 2: 0.3450},
            5:  {0: 0.3300, 1: 0.6250, 2: 0.3650},
            10: {0: 0.3570, 1: 0.5590, 2: 0.3960},
        },
        "XGBoost": {
            1:  {0: 0.4280, 1: 0.7900, 2: 0.4250},
            3:  {0: 0.5590, 1: 0.8460, 2: 0.5560},
            5:  {0: 0.5250, 1: 0.7940, 2: 0.5220},
            10: {0: 0.5060, 1: 0.7010, 2: 0.5010},
        },
        "LightGBM": {
            1:  {0: 0.4240, 1: 0.7640, 2: 0.4210},
            3:  {0: 0.5570, 1: 0.8260, 2: 0.5500},
            5:  {0: 0.5280, 1: 0.7640, 2: 0.5210},
            10: {0: 0.5100, 1: 0.6520, 2: 0.5030},
        },
        "CNN-LSTM": {
            1:  {0: 0.2899, 1: 0.7838, 2: 0.3408},
            3:  {0: 0.2975, 1: 0.7627, 2: 0.3398},
            5:  {0: 0.3507, 1: 0.7549, 2: 0.3522},
            10: {0: 0.5014, 1: 0.8206, 2: 0.5397},
        },
        "DeepLOB": {
            1:  {0: 0.6112, 1: 0.8834, 2: 0.6339},
            3:  {0: 0.5158, 1: 0.7672, 2: 0.5003},
            5:  {0: 0.6361, 1: 0.7975, 2: 0.6365},
            10: {0: 0.6922, 1: 0.7954, 2: 0.7097},
        },
    }

    df = main(results)