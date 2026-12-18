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
- Early stopping and the checkpoint choice use the validation split only (the
  monitored metric); the test split is evaluated once, with that checkpoint.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.deep.dataset import make_loaders


# Defaults: the repo's original training setup.
SETUP_DEFAULTS = {"class_weighted": True, "label_smoothing": 0.1, "adam_eps": 1e-8,
                  "lr_schedule": "plateau", "monitor": "val_loss"}


def training_setup(params: dict) -> dict:
    setup = {k: params.get(k, v) for k, v in SETUP_DEFAULTS.items()}
    if setup["lr_schedule"] not in ("plateau", "none"):
        raise ValueError(f"lr_schedule must be plateau or none, got {setup['lr_schedule']!r}")
    if setup["monitor"] not in ("val_loss", "val_accuracy"):
        raise ValueError(f"monitor must be val_loss or val_accuracy, got {setup['monitor']!r}")
    return setup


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


def fit_predict(model_cls, layout: str, cfg: dict, params: dict, horizon: int, seed: int,
                out_dir: str) -> dict:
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
    optimiser = torch.optim.Adam(model.parameters(), lr=params["lr"], eps=setup["adam_eps"])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)
                 if setup["lr_schedule"] == "plateau" else None)
    # Higher is better for accuracy, lower for loss.
    sign = -1.0 if setup["monitor"] == "val_accuracy" else 1.0

    best_score, best_state, best_epoch, waited = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, params["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, device)
        val_loss, yv, pv = predict(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_loss)
        val_acc = float((yv == pv).mean())
        val_f1 = float(f1_score(yv, pv, average="macro", labels=[0, 1, 2]))
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss,
               "val_accuracy": val_acc, "val_macro_f1": val_f1, "lr": optimiser.param_groups[0]["lr"],
               "seconds": time.time() - t0}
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
                break

    torch.save(best_state, f"{out_dir}/checkpoint.pt")
    model.load_state_dict(best_state)
    _, y_true, y_pred = predict(model, test_loader, criterion, device)     # test: used once
    return {"keys": test_loader.dataset.window_keys(), "y_true": y_true, "y_pred": y_pred,
            "info": {"training_setup": setup,
                     "class_weights": None if weights is None else weights.tolist(),
                     "best_epoch": best_epoch, "monitor": setup["monitor"],
                     "best_monitor_value": history[best_epoch - 1][setup["monitor"]],
                     "epochs_run": len(history), "history": history,
                     "device": str(device), "mixed_precision": False,
                     "n_parameters": sum(p.numel() for p in model.parameters()),
                     "n_train_windows": len(train_loader.dataset)}}
