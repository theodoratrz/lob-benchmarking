"""
Build the results tables and plots from raw run outputs. No numbers are
typed in: everything comes from results/<name>/runs/*/h*/seed*/.

    python -m src.report --config configs/full.yaml

For every run, F1 is recomputed from predictions.parquet and must match
metrics.json, and the run must have been made on the current data store
(same manifest sha256); either mismatch stops the report. Writes to results/<name>/:
    runs.csv                 one row per run
    summary.csv              per model and horizon: n seeds, mean and SD
    summary.md               macro F1 table (mean ± SD, n) for the README
    summary_by_day.csv/.md   macro F1 on each test day (8, 9, 10) separately
    plots/macro_f1_by_horizon.png
    plots/f1_by_class.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.fi2010 import CLASS_NAMES, HORIZONS, parse_filename  # noqa: E402

# Fixed display order and colours: colour follows the model, never its rank.
# Categorical slots 1-6 of the reference palette (validated: CVD dE >= 11.8).
MODELS = {
    "logistic": ("Logistic regression", "#257de0", "o"),
    "xgboost": ("XGBoost", "#f47230", "s"),
    "lightgbm": ("LightGBM", "#00b894", "^"),
    "cnn_lstm": ("CNN-LSTM", "#f2a600", "D"),
    "deeplob": ("DeepLOB", "#008a17", "P"),
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load_runs(results_dir: str, manifest_sha256: str | None = None) -> pd.DataFrame:
    """
    Every run under results_dir/runs, with F1 recomputed from its predictions.
    With manifest_sha256, every run must have been made on that data store
    (its metrics.json records the store manifest's sha256); any other run
    stops the report.
    """
    rows, stale = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, "runs", "*", "h*", "seed*", "metrics.json"))):
        with open(path) as f:
            m = json.load(f)
        pred = pd.read_parquet(os.path.join(os.path.dirname(path), "predictions.parquet"))
        f1 = f1_score(pred["y_true"], pred["y_pred"], labels=[0, 1, 2], average=None, zero_division=0)
        stored = np.array([m["f1"][c] for c in CLASS_NAMES])
        if not np.allclose(f1, stored, rtol=0, atol=1e-12) or len(pred) != m["n_test"]:
            raise ValueError(f"{path}: metrics.json does not match predictions.parquet")
        if manifest_sha256 is not None and m.get("data_manifest_sha256") != manifest_sha256:
            stale.append(os.path.dirname(path))
        # Macro F1 on each test day separately (one test file per day).
        day = pred["file"].map(lambda f: parse_filename(f)["day"])
        by_day = {f"macro_f1_day{d}": float(f1_score(g["y_true"], g["y_pred"], labels=[0, 1, 2],
                                                    average="macro", zero_division=0))
                  for d, g in pred.groupby(day)}
        env = m["environment"]
        rows.append({
            "model": m["model"], "horizon": m["horizon_events"], "seed": m["seed"],
            "macro_f1": float(f1.mean()), **{f"f1_{c}": float(v) for c, v in zip(CLASS_NAMES, f1)},
            "accuracy": m["accuracy"], "n_test": m["n_test"],
            "machine": env.get("gpu") or env.get("processor"), "device": m["info"].get("device", "cpu"),
            "git_commit": env.get("git_commit"), "git_dirty": env.get("git_dirty"),
            "run_dir": os.path.dirname(path),
            **by_day,
        })
    if stale:
        raise ValueError(
            f"{len(stale)} run(s) were made on different data than the current store "
            f"(sha256 {manifest_sha256}); delete them and rerun, or rebuild the store they were made on:\n  "
            + "\n  ".join(stale))
    if not rows:
        raise FileNotFoundError(f"no runs under {results_dir}/runs")
    df = pd.DataFrame(rows)
    df["order"] = df["model"].map(list(MODELS).index)
    return df.sort_values(["order", "horizon", "seed"]).drop(columns="order").reset_index(drop=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = ["macro_f1"] + [f"f1_{c}" for c in CLASS_NAMES] + ["accuracy"]
    g = runs.groupby(["model", "horizon"], sort=False)
    out = g.agg(n_seeds=("seed", "nunique"), seeds=("seed", lambda s: " ".join(map(str, sorted(s)))),
                machine=("machine", lambda s: "; ".join(sorted(set(s)))))
    for m in metrics:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)        # NaN when n = 1
    return out.reset_index()


def summarise_by_day(runs: pd.DataFrame) -> pd.DataFrame:
    """Macro F1 per test day: mean and sample SD over seeds, per model and horizon."""
    days = sorted(c for c in runs.columns if c.startswith("macro_f1_day"))
    g = runs.groupby(["model", "horizon"], sort=False)
    out = g.agg(n_seeds=("seed", "nunique"))
    for c in days:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_sd"] = g[c].std(ddof=1)
    return out.reset_index()


def markdown_by_day(by_day: pd.DataFrame) -> str:
    days = sorted({c[len("macro_f1_day"):-len("_mean")] for c in by_day.columns if c.endswith("_mean")}, key=int)
    lines = ["| Model | k | " + " | ".join(f"day {d}" for d in days) + " |",
             "|---|---" + "|---" * len(days) + "|"]
    for model in [m for m in MODELS if m in set(by_day["model"])]:
        for _, r in by_day[by_day["model"] == model].sort_values("horizon").iterrows():
            cells = []
            for d in days:
                sd = r[f"macro_f1_day{d}_sd"]
                cells.append(f"{r[f'macro_f1_day{d}_mean']:.3f}" + ("" if np.isnan(sd) else f" ± {sd:.3f}"))
            lines.append(f"| {MODELS[model][0]} | {r['horizon']} | " + " | ".join(cells) + " |")
    lines += ["", "Macro F1 on each test day separately (day 8, 9, 10 = one test file each), "
                  "mean ± sample SD over seeds."]
    return "\n".join(lines) + "\n"


def markdown_table(summary: pd.DataFrame) -> str:
    horizons = sorted(summary["horizon"].unique())
    head = "| Model | " + " | ".join(f"k = {h}" for h in horizons) + " |"
    lines = [head, "|---" * (len(horizons) + 1) + "|"]
    for model in [m for m in MODELS if m in set(summary["model"])]:
        cells = []
        for h in horizons:
            r = summary[(summary["model"] == model) & (summary["horizon"] == h)]
            if r.empty:
                cells.append("–")
                continue
            r = r.iloc[0]
            sd = "" if np.isnan(r["macro_f1_sd"]) else f" ± {r['macro_f1_sd']:.3f}"
            cells.append(f"{r['macro_f1_mean']:.3f}{sd} (n={r['n_seeds']})")
        lines.append(f"| {MODELS[model][0]} | " + " | ".join(cells) + " |")
    machines = "; ".join(sorted(set("; ".join(summary["machine"]).split("; "))))
    lines.append("")
    lines.append("Macro F1 on the test days (8-10), mean ± sample SD over seeds; n = number of seeds "
                 "(n=1: deterministic model, one run). Horizon k in events. Machines: " + machines + ".")
    return "\n".join(lines) + "\n"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_macro_f1(summary: pd.DataFrame, path: str, subtitle: str | None = None) -> None:
    horizons = sorted(summary["horizon"].unique())
    x = {h: i for i, h in enumerate(horizons)}
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    _style(ax)
    ends = []
    for model, (label, color, marker) in MODELS.items():
        s = summary[summary["model"] == model].sort_values("horizon")
        if s.empty:
            continue
        xs = [x[h] for h in s["horizon"]]
        ax.errorbar(xs, s["macro_f1_mean"], yerr=s["macro_f1_sd"].fillna(0), color=color, marker=marker,
                    markersize=7, linewidth=2, capsize=3, elinewidth=1.2, label=label,
                    markeredgecolor="white", markeredgewidth=1)
        ends.append([xs[-1], float(s["macro_f1_mean"].iloc[-1]), label])
    # Direct labels at line ends, in text ink, nudged apart to avoid overlap.
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.018)
    for xe, ye, label in ends:
        ax.annotate(label, (xe, ye), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
    ax.set_xlim(-0.3, len(horizons) - 1 + 0.9)
    ax.set_xlabel("Prediction horizon k (events)", color=INK2, fontsize=9.5)
    ax.set_ylabel("Macro F1 (test days 8–10)", color=INK2, fontsize=9.5)
    ax.set_title("Macro F1 by horizon: mean ± 1 SD over seeds" + (f"\n{subtitle}" if subtitle else ""),
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.45, -0.16),
              ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_by_class(summary: pd.DataFrame, path: str, subtitle: str | None = None) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    models = [m for m in MODELS if m in set(summary["model"])]
    horizons = sorted(summary["horizon"].unique())
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.55 * len(models) + 1.6), dpi=150, sharey=True)
    for ax, cls in zip(axes, CLASS_NAMES):
        grid = np.full((len(models), len(horizons)), np.nan)
        for i, m in enumerate(models):
            for j, h in enumerate(horizons):
                r = summary[(summary["model"] == m) & (summary["horizon"] == h)]
                if not r.empty:
                    grid[i, j] = r.iloc[0][f"f1_{cls}_mean"]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(models)):
            for j in range(len(horizons)):
                v = grid[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if v > 0.55 else INK)
        ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
        ax.set_yticks(range(len(models)), [MODELS[m][0] for m in models])
        ax.set_xticks(np.arange(len(horizons) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(models) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=2)
        ax.tick_params(which="both", length=0, colors=INK2, labelsize=8.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"F1, class '{cls}'", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Horizon k (events)", color=INK2, fontsize=9)
    fig.suptitle("Per-class F1 on the test days, mean over seeds (scale 0–1)" + (f". {subtitle}" if subtitle else ""),
                 color=INK, fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build(results_dir: str, manifest_sha256: str | None = None, note: str | None = None,
          subtitle: str | None = None) -> pd.DataFrame:
    runs = load_runs(results_dir, manifest_sha256)
    summary = summarise(runs)
    runs.to_csv(os.path.join(results_dir, "runs.csv"), index=False, float_format="%.6f")
    summary.to_csv(os.path.join(results_dir, "summary.csv"), index=False, float_format="%.6f")
    with open(os.path.join(results_dir, "summary.md"), "w") as f:
        f.write(markdown_table(summary) + (f"\n{note.strip()}\n" if note else ""))
    by_day = summarise_by_day(runs)
    by_day.to_csv(os.path.join(results_dir, "summary_by_day.csv"), index=False, float_format="%.6f")
    with open(os.path.join(results_dir, "summary_by_day.md"), "w") as f:
        f.write(markdown_by_day(by_day) + (f"\n{note.strip()}\n" if note else ""))
    os.makedirs(os.path.join(results_dir, "plots"), exist_ok=True)
    plot_macro_f1(summary, os.path.join(results_dir, "plots", "macro_f1_by_horizon.png"), subtitle)
    plot_by_class(summary, os.path.join(results_dir, "plots", "f1_by_class.png"), subtitle)
    print(f"{len(runs)} runs -> {results_dir}/runs.csv, summary.csv, summary.md, plots/")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build results tables and plots from run outputs.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    from src.repro import file_sha256

    manifest = os.path.join(cfg["data"]["processed_dir"], "fi2010_manifest.json")
    if not os.path.exists(manifest):
        raise FileNotFoundError(f"{manifest} not found: the report checks every run against the current "
                                f"data store; build it with snakemake ingest --configfile {args.config}")
    build(cfg["results_dir"], manifest_sha256=file_sha256(manifest), note=cfg.get("report_note"),
          subtitle=cfg.get("report_label"))


if __name__ == "__main__":
    main()
