"""
Training loop shared by the deep models.

- Mixed precision is off (fp32 throughout), for determinism.
- The training setup comes from each model's params in the config. The
  defaults are the repo's original setup (used for CNN-LSTM): class-weighted
  cross-entropy with label smoothing 0.1, Adam (eps 1e-8) and ReduceLROnPlateau
  on validation loss, with early stopping on validation loss.
  DeepLOB's config gives the DeepLOB paper's setup instead (Sec. V-A):
  unweighted cross-entropy, Adam with lr 0.01 and eps 1, batch 32, no
  schedule, stop when validation accuracy has not improved for 20 epochs.
  As the paper used Keras, DeepLOB's config also asks for Keras's form of
  the Adam update (adam_form: keras, src/deep/optim.py) and keeps the last
  partial batch of each epoch (drop_last: false), as Keras's fit does.
- Early stopping and the checkpoint choice use the validation split only (the
  monitored metric); the test split is evaluated once, with that checkpoint.
- After every epoch the run folder gets:
    epochs.jsonl       one line per epoch: losses, accuracy, validation macro F1,
                       validation predicted-class counts, epoch time
    resume_state.pt    everything needed to continue: weights, optimiser and
                       scheduler state, epoch counter, early-stopping state, best
                       weights so far, history and RNG states
  If resume_state.pt exists when a run starts, the run continues after its last
  epoch. The training order depends only on (seed, epoch) (EpochShuffleSampler),
  so on the same GPU type a resumed run gives the same result as an
  uninterrupted one (tested on CPU). A state saved by a different commit,
  config, data store, run or device is refused.
- Optional abort rule (abort_single_class_after = N): at the end of epoch N, if
  every validation prediction is the same class, the run stops without touching
  the test split, writes aborted.json and raises RunAborted. It never changes
  a setting.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.deep.dataset import make_loaders
from src.repro import environment

STATE_FILE = "resume_state.pt"
EPOCH_LOG = "epochs.jsonl"
ABORT_FILE = "aborted.json"


# Defaults: the repo's original training setup.
SETUP_DEFAULTS = {"class_weighted": True, "label_smoothing": 0.1, "adam_eps": 1e-8,
                  "adam_form": "pytorch", "lr_schedule": "plateau", "monitor": "val_loss"}


def training_setup(params: dict) -> dict:
    setup = {k: params.get(k, v) for k, v in SETUP_DEFAULTS.items()}
    if setup["lr_schedule"] not in ("plateau", "none"):
        raise ValueError(f"lr_schedule must be plateau or none, got {setup['lr_schedule']!r}")
    if setup["adam_form"] not in ("pytorch", "keras"):
        raise ValueError(f"adam_form must be pytorch or keras, got {setup['adam_form']!r}")
    if setup["monitor"] not in ("val_loss", "val_accuracy"):
        raise ValueError(f"monitor must be val_loss or val_accuracy, got {setup['monitor']!r}")
    return setup


def make_optimiser(model, lr: float, setup: dict) -> torch.optim.Optimizer:
    if setup["adam_form"] == "keras":
        from src.deep.optim import KerasAdam
        return KerasAdam(model.parameters(), lr=lr, eps=setup["adam_eps"])
    return torch.optim.Adam(model.parameters(), lr=lr, eps=setup["adam_eps"])


def window_class_weights(dataset, num_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(dataset.window_labels(), minlength=num_classes).astype(np.float64)
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)


def train_epoch(model, loader, optimiser, criterion, device) -> tuple[float, float]:
    model.train()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total / n, correct / n


@torch.no_grad()
def predict(model, loader, criterion, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total, preds, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item() * len(y)
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(y.cpu().numpy())
    y_true, y_pred = np.concatenate(labels), np.concatenate(preds)
    return total / len(y_true), y_true, y_pred


class RunAborted(RuntimeError):
    """The abort rule stopped the run; see aborted.json in the run folder."""


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _save_atomic(obj, path: str) -> None:
    # Write then rename, so a session that dies mid-write leaves the previous state.
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_epoch_log(history: list[dict], out_dir: str) -> None:
    tmp = os.path.join(out_dir, EPOCH_LOG + ".tmp")
    with open(tmp, "w") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, os.path.join(out_dir, EPOCH_LOG))


def fit_predict(model_cls, layout: str, cfg: dict, params: dict, horizon: int, seed: int,
                out_dir: str, run_key: dict | None = None, abort_single_class_after: int | None = None,
                _interrupt_after_epoch: int | None = None) -> dict:
    """
    run_key: identifies the run (commit, config, data store, model, horizon,
    seed, device); a saved state is resumed only if its key is equal.
    _interrupt_after_epoch: for tests only, stops after saving that epoch's
    state, as a lost session would.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} horizon={horizon} seed={seed}")
    train_loader, val_loader, test_loader = make_loaders(cfg, params, horizon, layout, seed)
    print(f"windows: train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
          f"test={len(test_loader.dataset)}")

    setup = training_setup(params)
    print("training setup:", setup)
    model = model_cls(T=params["T"]).to(device)
    weights = window_class_weights(train_loader.dataset) if setup["class_weighted"] else None
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device),
                                    label_smoothing=setup["label_smoothing"])
    optimiser = make_optimiser(model, params["lr"], setup)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)
                 if setup["lr_schedule"] == "plateau" else None)
    # Higher is better for accuracy, lower for loss.
    sign = -1.0 if setup["monitor"] == "val_accuracy" else 1.0
    key = {**(run_key or {}), "abort_single_class_after": abort_single_class_after}

    best_score, best_state, best_epoch, waited = float("inf"), None, 0, 0
    history, stopped, first_epoch = [], False, 1
    state_path = os.path.join(out_dir, STATE_FILE)
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["key"] != key:
            diff = {k: (state["key"].get(k), key.get(k)) for k in set(state["key"]) | set(key)
                    if state["key"].get(k) != key.get(k)}
            raise RuntimeError(f"{state_path} was saved by a different run (saved, now): {diff}. "
                               f"Not resuming; move it away to start this run afresh.")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        best_score, best_state, best_epoch, waited = (state["best_score"], state["best_state"],
                                                      state["best_epoch"], state["waited"])
        history, stopped = state["history"], state["stopped"]
        _set_rng_state(state["rng"])
        first_epoch = state["epoch"] + 1
        print(f"resuming from {state_path}: {state['epoch']} epoch(s) done"
              + (", training had already stopped" if stopped else ""), flush=True)

    for epoch in range(first_epoch, params["epochs"] + 1):
        if stopped:
            break
        t0 = time.time()
        train_loader.sampler.set_epoch(epoch)
        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, device)
        val_loss, yv, pv = predict(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_loss)
        val_acc = float((yv == pv).mean())
        val_f1 = float(f1_score(yv, pv, average="macro", labels=[0, 1, 2], zero_division=0))
        counts = np.bincount(pv, minlength=3).tolist()
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss,
               "val_accuracy": val_acc, "val_macro_f1": val_f1, "val_pred_counts": counts,
               "lr": optimiser.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        score = sign * row[setup["monitor"]]
        if score < best_score:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= params["patience"]:
                print(f"early stopping at epoch {epoch}")
                stopped = True
        aborted = (abort_single_class_after is not None and epoch == abort_single_class_after
                   and sum(c > 0 for c in counts) == 1)
        _write_epoch_log(history, out_dir)
        _save_atomic({"key": key, "epoch": epoch, "model": model.state_dict(),
                      "optimiser": optimiser.state_dict(),
                      "scheduler": None if scheduler is None else scheduler.state_dict(),
                      "best_score": best_score, "best_state": best_state, "best_epoch": best_epoch,
                      "waited": waited, "history": history, "stopped": stopped or aborted,
                      "rng": _rng_state()}, state_path)
        if aborted:
            info = {"rule": f"validation predictions all one class at the end of epoch {epoch}",
                    "epoch": epoch, "val_pred_counts": counts, "history": history,
                    "test_split_used": False, "run_key": key, "environment": environment()}
            with open(os.path.join(out_dir, ABORT_FILE), "w") as f:
                json.dump(info, f, indent=2)
            raise RunAborted(f"abort rule: every validation prediction after epoch {epoch} is class "
                             f"{int(np.argmax(counts))} ({counts}); run stopped, test split not used")
        if _interrupt_after_epoch == epoch:
            raise KeyboardInterrupt(f"test interruption after epoch {epoch}")

    torch.save(best_state, f"{out_dir}/checkpoint.pt")
    model.load_state_dict(best_state)
    _, y_true, y_pred = predict(model, test_loader, criterion, device)     # test: used once
    return {"keys": test_loader.dataset.window_keys(), "y_true": y_true, "y_pred": y_pred,
            "info": {"training_setup": setup,
                     "class_weights": None if weights is None else weights.tolist(),
                     "best_epoch": best_epoch, "monitor": setup["monitor"],
                     "best_monitor_value": history[best_epoch - 1][setup["monitor"]],
                     "epochs_run": len(history), "history": history,
                     "resumed": first_epoch > 1, "abort_single_class_after": abort_single_class_after,
                     "device": str(device), "mixed_precision": False,
                     "n_parameters": sum(p.numel() for p in model.parameters()),
                     "n_train_windows": len(train_loader.dataset)}}
