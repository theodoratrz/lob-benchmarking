"""
Training loop shared by the deep models.

- Mixed precision is off (fp32 throughout), for determinism.
- Class-weighted cross-entropy with label smoothing 0.1, Adam, and
  ReduceLROnPlateau on validation loss (the repo's original training setup).
- Early stopping and checkpoint choice use validation loss only; the test
  split is evaluated once, with the chosen checkpoint.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.deep.dataset import make_loaders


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

    model = model_cls(T=params["T"]).to(device)
    weights = window_class_weights(train_loader.dataset)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)
    optimiser = torch.optim.Adam(model.parameters(), lr=params["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)

    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, params["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, device)
        val_loss, yv, pv = predict(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        val_f1 = float(f1_score(yv, pv, average="macro", labels=[0, 1, 2]))
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss,
               "val_macro_f1": val_f1, "lr": optimiser.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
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
            "info": {"class_weights": weights.tolist(), "best_epoch": best_epoch,
                     "best_val_loss": best_loss, "epochs_run": len(history), "history": history,
                     "device": str(device), "mixed_precision": False,
                     "n_parameters": sum(p.numel() for p in model.parameters()),
                     "n_train_windows": len(train_loader.dataset)}}
