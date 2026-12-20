"""
Train and evaluate one model for one horizon and seed, in this process.

    python -m src.run --config configs/full.yaml --model lightgbm --horizon 1 --seed 0 \
        --out results/full/runs/lightgbm/h1/seed0

Writes to --out:
    predictions.parquet  file, stock, row, y_true, y_pred for every test sample
    metrics.json         F1 per class, macro F1, accuracy, confusion matrix,
                         params, run info, environment (hardware, versions, git)
    run.log              everything printed during the run
Deep models also write epochs.jsonl and resume_state.pt after every epoch, and
continue from resume_state.pt if it exists (see src/deep/train.py).

--abort-if-single-class-after N (deep models): stop the run if every
validation prediction is one class at the end of epoch N; writes aborted.json,
no predictions or metrics, and exits with code 3.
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
from src.repro import _git, environment, file_sha256, set_seed

EXIT_ABORTED = 3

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


def run(config_path: str, model: str, horizon: int, seed: int, out: str,
        abort_single_class_after: int | None = None, _interrupt_after_epoch: int | None = None) -> dict:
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
        import torch

        from src.deep.train import fit_predict
        run_key = {"git_commit": _git("rev-parse", "HEAD"), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                   "data_manifest_sha256": data_manifest_sha256, "model": model, "horizon": horizon,
                   "seed": seed, "torch": torch.__version__,
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        result = fit_predict(getattr(module, cls_name), module.INPUT_LAYOUT, cfg, params, horizon, seed, out,
                             run_key=run_key, abort_single_class_after=abort_single_class_after,
                             _interrupt_after_epoch=_interrupt_after_epoch)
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
    parser.add_argument("--abort-if-single-class-after", type=int, default=None, metavar="EPOCH")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.abort_if_single_class_after is not None and MODELS[args.model][1] is None:
        parser.error("--abort-if-single-class-after applies to deep models only")
    resuming = os.path.exists(os.path.join(args.out, "resume_state.pt"))
    with open(os.path.join(args.out, "run.log"), "a" if resuming else "w") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        sys.stderr = Tee(sys.__stderr__, log)
        try:
            run(args.config, args.model, args.horizon, args.seed, args.out,
                abort_single_class_after=args.abort_if_single_class_after)
        except Exception as e:
            if type(e).__name__ != "RunAborted":
                raise
            print(str(e))
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            sys.exit(EXIT_ABORTED)
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


if __name__ == "__main__":
    main()
