"""
deep/deeplob.py — DeepLOB model, training loop, and evaluation.
Owner: Dora

Architecture follows Zhang et al. (2019) "DeepLOB: Deep Learning for Limit Order Books".
Input  : (B, 1, 40, T) float32 tensor
Output : (B, 3) logit tensor — classes {0=down, 1=stationary, 2=up}

Usage:
    python3 -m src.deep.deeplob --horizon 1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from sklearn.metrics import f1_score
import numpy as np

sys.path.append(".")
from src.utils import load_config
from src.deep.dataset import make_loaders
from src.evaluation.plots import plot_f1_by_horizon


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DeepLOB(nn.Module):
    """
    DeepLOB: convolutional feature extractor + Inception module + LSTM.

    Conv block   : 3 × (Conv2d → LeakyReLU → Conv2d → LeakyReLU → MaxPool)
                   progressively compresses the 40-feature axis
    Inception    : parallel 1×1, 3×1, 5×1 convolutions concatenated
    LSTM         : 2-layer, hidden=64, captures temporal dependencies
    Classifier   : Linear(64 → 3)
    """

    def __init__(self, T: int = 10, num_classes: int = 3):
        super().__init__()

        # --- Conv block 1 (no stride on time axis — preserve T=10) ---
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 2 ---
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 64, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 3 ---
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.01),
        )

        # --- Inception module ---
        self.inception_1x1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=(1, 1)), nn.LeakyReLU(0.01)
        )
        self.inception_3x1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 64, kernel_size=(3, 1), padding=(1, 0)),
            nn.LeakyReLU(0.01),
        )
        self.inception_5x1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 64, kernel_size=(5, 1), padding=(2, 0)),
            nn.LeakyReLU(0.01),
        )

        # --- LSTM ---
        self.lstm = nn.LSTM(
            input_size=192,   # 64 * 3 inception branches
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )

        # --- Classifier ---
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 40, T)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        # Inception
        i1 = self.inception_1x1(x)
        i3 = self.inception_3x1(x)
        i5 = self.inception_5x1(x)
        x  = torch.cat([i1, i3, i5], dim=1)   # (B, 192, H, W)

        # Flatten spatial → sequence for LSTM: (B, H*W, 192)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)

        x, _ = self.lstm(x)
        x = x[:, -1, :]               # last timestep: (B, 64)
        return self.classifier(x)      # (B, 3)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def compute_class_weights(dataset, num_classes: int = 3, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Inverse-frequency class weights computed directly from label array."""
    labels  = dataset.labels
    counts  = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * counts)
    print(f"  Class counts: {counts.astype(int).tolist()}  weights: {np.round(weights,3).tolist()}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


def train_epoch(model, loader, optimiser, criterion, scaler, device, amp_device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimiser.zero_grad()
        with autocast(amp_device):
            logits = model(x)
            loss   = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        n          += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(amp_device):
            logits = model(x)
            loss   = criterion(logits, y)
        total_loss  += loss.item() * len(y)
        all_preds   += logits.argmax(1).cpu().tolist()
        all_labels  += y.cpu().tolist()
    n      = len(all_labels)
    f1s    = f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2])
    return total_loss / n, f1s


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(horizon: int, cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  horizon k={horizon}")
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    train_loader, test_loader = make_loaders(cfg, horizon=horizon)

    model = DeepLOB(T=cfg.get("model", {}).get("T", 10)).to(device)

    class_weights = compute_class_weights(train_loader.dataset, device=device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimiser     = torch.optim.Adam(model.parameters(), lr=cfg["deep"]["lr"])
    scheduler     = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)
    scaler        = GradScaler("cpu" if device.type == "cpu" else "cuda")

    best_val_loss = float("inf")
    patience_ctr  = 0
    patience      = cfg["deep"].get("early_stopping_patience", 10)
    epochs        = cfg["deep"].get("epochs", 50)
    ckpt_dir      = Path(cfg["deep"].get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path     = ckpt_dir / f"deeplob_k{horizon}.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, scaler, device, amp_device)
        val_loss, f1s   = evaluate(model, test_loader, criterion, device, amp_device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val_loss={val_loss:.4f} | "
            f"F1 down={f1s[0]:.3f} stat={f1s[1]:.3f} up={f1s[2]:.3f} | "
            f"{elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Final eval with best checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    _, f1s = evaluate(model, test_loader, criterion, device, amp_device)
    print(f"\nBest checkpoint F1 — down={f1s[0]:.4f}  stat={f1s[1]:.4f}  up={f1s[2]:.4f}")
    return {0: round(f1s[0], 4), 1: round(f1s[1], 4), 2: round(f1s[2], 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 3, 5, 10])
    parser.add_argument("--all",     action="store_true", help="Run all 4 horizons")
    args = parser.parse_args()

    cfg = load_config("configs/pipeline.yaml")

    if args.all:
        all_results = {}
        for k in [1, 3, 5, 10]:
            all_results[k] = run(k, cfg)
        plot_f1_by_horizon(all_results, "DeepLOB_F1_by_Horizon")
    else:
        run(args.horizon, cfg)