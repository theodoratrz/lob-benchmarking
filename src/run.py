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

Before anything is written, an existing --out folder is checked against this
run's git commit and config checksum (check_run_folder):
    finished (metrics.json) at this commit and config   skipped, exit 0
    aborted (aborted.json) at this commit and config    not rerun, exit 0
    started (run_start.json) at this commit and config  resumed or restarted
    any other commit or config, or no record of one     refused, exit 4;
                                                        nothing is overwritten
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
EXIT_FOLDER_MISMATCH = 4
RUN_START = "run_start.json"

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


class RunFolderMismatch(RuntimeError):
    """The run folder holds a run made at another commit or config, or one of unknown origin."""


def check_run_folder(out: str, git_commit: str | None, config_sha256: str) -> str:
    """
    State of an existing run folder for a run at git_commit with this config:
    "new" (absent or empty), "finished", "aborted" or "started". Raises
    RunFolderMismatch, naming the folder, if the folder's record names another
    commit or config, or if the folder has files but no record of either.
    """
    if not os.path.isdir(out) or not os.listdir(out):
        return "new"

    def check(record_file: str, commit, config) -> None:
        if commit != git_commit or config != config_sha256:
            raise RunFolderMismatch(
                f"{out} holds a run made at another commit or config ({record_file}: commit "
                f"{commit}, config sha256 {config}; this run: commit {git_commit}, config sha256 "
                f"{config_sha256}). Not skipped and not overwritten: move the folder away, then rerun.")

    def load(name: str) -> dict:
        with open(os.path.join(out, name)) as f:
            return json.load(f)

    if os.path.exists(os.path.join(out, "metrics.json")):
        m = load("metrics.json")
        check("metrics.json", m.get("environment", {}).get("git_commit"), m.get("config_sha256"))
        return "finished"
    if os.path.exists(os.path.join(out, "aborted.json")):
        key = load("aborted.json").get("run_key", {})
        check("aborted.json", key.get("git_commit"), key.get("config_sha256"))
        return "aborted"
    if os.path.exists(os.path.join(out, RUN_START)):
        rs = load(RUN_START)
        check(RUN_START, rs.get("git_commit"), rs.get("config_sha256"))
        return "started"
    raise RunFolderMismatch(
        f"{out} has files ({', '.join(sorted(os.listdir(out)))}) but no record of the commit and "
        f"config they were made with. Not skipped and not overwritten: move the folder away, then rerun.")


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
    start_path = os.path.join(out, RUN_START)
    if not os.path.exists(start_path):       # written once, before training; kept on resume
        with open(start_path, "w") as f:
            json.dump({"model": model, "horizon_events": horizon, "seed": seed,
                       "git_commit": _git("rev-parse", "HEAD"),
                       "config_file": config_path, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                       "data_manifest_sha256": data_manifest_sha256, "environment": environment()},
                      f, indent=2)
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
    if args.abort_if_single_class_after is not None and MODELS[args.model][1] is None:
        parser.error("--abort-if-single-class-after applies to deep models only")
    with open(args.config, "rb") as f:
        config_sha256 = hashlib.sha256(f.read()).hexdigest()
    try:
        state = check_run_folder(args.out, _git("rev-parse", "HEAD"), config_sha256)
    except RunFolderMismatch as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(EXIT_FOLDER_MISMATCH)
    if state == "finished":
        print(f"{args.out}: finished earlier at this commit and config; skipped")
        return
    if state == "aborted":
        print(f"{args.out}: stopped earlier by the abort rule at this commit and config; "
              f"an outcome, not rerun")
        return
    os.makedirs(args.out, exist_ok=True)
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
