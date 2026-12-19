"""
Train and evaluate one model for one horizon and seed, in this process.

    python -m src.run --config configs/full.yaml --model lightgbm --horizon 1 --seed 0 \
        --out results/full/runs/lightgbm/h1/seed0

Writes to --out:
    predictions.parquet  file, stock, row, y_true, y_pred for every test sample
    metrics.json         F1 per class, macro F1, accuracy, confusion matrix,
                         params, run info, environment (hardware, versions, git)
    run.log              everything printed during the run
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np
import yaml

from src import fi2010
from src.repro import environment, file_sha256, set_seed

MODELS = {
    "logistic": ("src.classical.logistic", None),
    "xgboost": ("src.classical.xgb", None),
    "lightgbm": ("src.classical.lgbm", None),
    "cnn_lstm": ("src.deep.cnn_lstm", "CNNLSTM"),
    "deeplob": ("src.deep.deeplob", "DeepLOB"),
}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def store_manifest(cfg: dict) -> str:
    """Path of the data store's manifest, written by src.pipeline.ingest."""
    return os.path.join(cfg["data"]["processed_dir"], "fi2010_manifest.json")


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    per_class = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": float(per_class.mean()),
        "f1": {name: float(v) for name, v in zip(fi2010.CLASS_NAMES, per_class)},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "confusion_matrix_axes": "rows=true, cols=predicted, order=" + ",".join(fi2010.CLASS_NAMES),
        "n_test": int(len(y_true)),
    }


def run(config_path: str, model: str, horizon: int, seed: int, out: str) -> dict:
    with open(config_path, "rb") as f:
        config_bytes = f.read()
    cfg = yaml.safe_load(config_bytes)
    params = cfg["models"][model]["params"]
    os.makedirs(out, exist_ok=True)
    manifest_path = store_manifest(cfg)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"{manifest_path} not found: build the data store first with\n"
            f"  uv run snakemake ingest --cores {cfg['runtime']['threads']} --configfile {config_path}")
    data_manifest_sha256 = file_sha256(manifest_path)      # the data this run is trained and tested on

    module_name, cls_name = MODELS[model]
    set_seed(seed, threads=cfg["runtime"]["threads"], use_torch=cls_name is not None)
    module = importlib.import_module(module_name)
    t0 = time.time()
    if cls_name is None:
        result = module.fit_predict(cfg, params, horizon, seed, out)
    else:
        from src.deep.train import fit_predict
        result = fit_predict(getattr(module, cls_name), module.INPUT_LAYOUT, cfg, params, horizon, seed, out)
    elapsed = time.time() - t0

    y_true = np.asarray(result["y_true"], dtype=np.int64)
    y_pred = np.asarray(result["y_pred"], dtype=np.int64)
    pred = result["keys"].reset_index(drop=True).copy()
    pred["y_true"] = y_true.astype(np.int8)
    pred["y_pred"] = y_pred.astype(np.int8)
    pred.to_parquet(os.path.join(out, "predictions.parquet"), index=False, compression="zstd")

    if file_sha256(manifest_path) != data_manifest_sha256:
        raise RuntimeError(f"{manifest_path} changed during the run; the run is not valid")
    metrics = {
        "model": model, "horizon_events": horizon, "seed": seed,
        **scores(y_true, y_pred),
        "train_seconds": elapsed,
        "params": params,
        "info": result["info"],
        "config_file": config_path,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "data_manifest_sha256": data_manifest_sha256,
        "environment": environment(),
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"{model} h={horizon} seed={seed}: macro F1 {metrics['macro_f1']:.4f} "
          f"({metrics['n_test']} test samples, {elapsed:.0f}s)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate one model run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--horizon", required=True, type=int, choices=list(fi2010.HORIZONS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run.log"), "w") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        sys.stderr = Tee(sys.__stderr__, log)
        try:
            run(args.config, args.model, args.horizon, args.seed, args.out)
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


if __name__ == "__main__":
    main()
