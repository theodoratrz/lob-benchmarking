"""
GPU preflight for the deep models, run once on Colab before the full runs.

    python scripts/colab_preflight.py --config configs/full.yaml --out results/colab_preflight

1. Determinism: for each deep model, two runs with seed 0 (horizon 1) on a
   small evenly spaced subset of windows. The two runs must give identical
   predictions, identical per-epoch training history and bit-identical
   checkpoint weights.
2. Timing: one epoch of each deep model on the full data (horizon 1, seed 0),
   to project the cost of the full runs. Its scores are not results.

Every run is an ordinary `python -m src.run` run (predictions, metrics.json,
run.log); the derived configs are written next to them. A summary goes to
<out>/preflight.json. Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys

import pandas as pd
import yaml

DEEP = ["deeplob", "cnn_lstm"]
SUBSET = {"train": 20_000, "val": 5_000, "test": 5_000}
SUBSET_EPOCHS = 2


def write_config(cfg: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def run(config: str, model: str, out: str) -> dict:
    # Every preflight run starts from scratch: an existing folder would be
    # resumed from its saved state (src/deep/train.py), not retrained.
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: remove the preflight folder to run the preflight again")
    cmd = [sys.executable, "-m", "src.run", "--config", config, "--model", model,
           "--horizon", "1", "--seed", "0", "--out", out]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    with open(os.path.join(out, "metrics.json")) as f:
        return json.load(f)


def history_without_times(metrics: dict) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "seconds"} for row in metrics["info"]["history"]]


def same_checkpoint(a: str, b: str) -> bool:
    import torch

    sa = torch.load(os.path.join(a, "checkpoint.pt"), map_location="cpu")
    sb = torch.load(os.path.join(b, "checkpoint.pt"), map_location="cpu")
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    # Refuse before writing anything: the preflight folder is committed, and
    # rewriting its config.yaml first would leave the checkout modified (every
    # later run would then record git_dirty true).
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists: the preflight has been run; remove the folder "
                              f"to run it again")
    with open(args.config) as f:
        base = yaml.safe_load(f)

    summary = {"base_config": args.config, "subset_windows": SUBSET, "subset_epochs": SUBSET_EPOCHS,
               "determinism": {}, "timing": {}}

    sub_cfg = copy.deepcopy(base)
    sub_cfg["max_windows"] = SUBSET
    for m in DEEP:
        # Fixed epoch count: no early stop, so both runs do the same work.
        sub_cfg["models"][m]["params"].update(epochs=SUBSET_EPOCHS, patience=SUBSET_EPOCHS + 1)
    sub_path = write_config(sub_cfg, os.path.join(args.out, "determinism", "config.yaml"))
    for m in DEEP:
        a, b = (os.path.join(args.out, "determinism", m, r) for r in ("run_a", "run_b"))
        ma, mb = run(sub_path, m, a), run(sub_path, m, b)
        pa = pd.read_parquet(os.path.join(a, "predictions.parquet"))
        pb = pd.read_parquet(os.path.join(b, "predictions.parquet"))
        checks = {
            "identical_predictions": bool(pa.equals(pb)),
            "identical_history": history_without_times(ma) == history_without_times(mb),
            "identical_checkpoint": same_checkpoint(a, b),
            "identical_macro_f1": ma["macro_f1"] == mb["macro_f1"],
        }
        checks["all_identical"] = all(checks.values())
        checks["device"] = ma["info"]["device"]
        checks["gpu"] = ma["environment"].get("gpu")
        summary["determinism"][m] = checks
        print(m, checks, flush=True)

    time_cfg = copy.deepcopy(base)
    for m in DEEP:
        time_cfg["models"][m]["params"].update(epochs=1)
    time_path = write_config(time_cfg, os.path.join(args.out, "timing", "config.yaml"))
    for m in DEEP:
        met = run(time_path, m, os.path.join(args.out, "timing", m))
        epoch = met["info"]["history"][0]
        summary["timing"][m] = {
            "epoch_seconds_train_and_val": epoch["seconds"],
            "run_seconds_including_data_loading_and_test": met["train_seconds"],
            "n_train_windows": met["info"]["n_train_windows"],
            "batch_size": met["params"]["batch_size"],
            "device": met["info"]["device"],
        }
        print(m, summary["timing"][m], flush=True)

    with open(os.path.join(args.out, "preflight.json"), "w") as f:
        json.dump(summary, f, indent=2)
    ok = all(v["all_identical"] for v in summary["determinism"].values())
    print("DETERMINISM:", "identical" if ok else "NOT identical", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
