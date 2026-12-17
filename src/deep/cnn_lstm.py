"""

Simpler architecture than DeepLOB — a lean CNN feature extractor followed
directly by an LSTM, no Inception module. Serves as an ablation study:
if CNN-LSTM matches DeepLOB, the Inception block adds no value; if DeepLOB
wins, it justifies the extra complexity.

Input  : (B, 1, 40, T) float32 tensor
Output : (B, 3) logit tensor — classes {0=down, 1=stationary, 2=up}

Reuses the training utilities from deeplob.py (compute_class_weights,
train_epoch, evaluate) — only the model class is different.

Usage:
    python3 -m src.deep.cnn_lstm --horizon 1
    python3 -m src.deep.cnn_lstm --all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler
from sklearn.metrics import f1_score
import numpy as np

sys.path.append(".")
from src.utils import load_config
from src.fi2010 import HORIZONS
from src.deep.dataset import make_loaders
from src.deep.deeplob import compute_class_weights, train_epoch, evaluate
from src.evaluation.plots import plot_f1_by_horizon


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CNNLSTM(nn.Module):
    """
    CNN-LSTM: lean convolutional feature extractor + LSTM.

    Conv block 1  : Conv2d(1→16,  time-preserving) + BN + LeakyReLU
    Conv block 2  : Conv2d(16→32, time-preserving) + BN + LeakyReLU
    Conv block 3  : Conv2d(32→64, feature-reducing)  + BN + LeakyReLU
    LSTM          : 2-layer, hidden=64
    Classifier    : Linear(64 → 3)

    No Inception module — that's the key difference from DeepLOB. The
    inputs to the LSTM come from a single conv branch rather than 3 parallel
    branches concatenated, so the LSTM sees 64-dim rather than 192-dim
    feature vectors.
    """

    def __init__(self, T: int = 10, num_classes: int = 3):
        super().__init__()

        # --- Conv block 1: pair up bid/ask (kernel (1,2)) ---
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 2: mix across time (kernel (4,1)) ---
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 3: reduce the 40-feature axis ---
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01),
        )

        # --- LSTM ---
        self.lstm = nn.LSTM(
            input_size=64,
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
        x = self.conv3(x)   # (B, 64, H, W)

        # Flatten spatial → sequence for LSTM: (B, H*W, 64)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)

        x, _ = self.lstm(x)
        x = x[:, -1, :]                # last timestep: (B, 64)
        return self.classifier(x)       # (B, 3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(horizon: int, cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  horizon k={horizon}")
    amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    train_loader, val_loader, test_loader = make_loaders(cfg, horizon=horizon)

    model = CNNLSTM(T=cfg.get("model", {}).get("T", 10)).to(device)

    class_weights = compute_class_weights(train_loader.dataset, device=device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimiser     = torch.optim.Adam(model.parameters(), lr=cfg["deep"]["lr"])
    scheduler     = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=3, factor=0.5)
    scaler        = GradScaler("cpu" if device.type == "cpu" else "cuda")

    best_val_loss = float("inf")
    patience_ctr  = 0
    patience      = cfg["deep"].get("early_stopping_patience", 15)
    epochs        = cfg["deep"].get("epochs", 50)
    ckpt_dir      = Path(cfg["deep"].get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path     = ckpt_dir / f"cnn_lstm_k{horizon}.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, scaler, device, amp_device)
        val_loss, f1s   = evaluate(model, val_loader, criterion, device, amp_device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val_loss={val_loss:.4f} | "
            f"val F1 down={f1s[0]:.3f} stat={f1s[1]:.3f} up={f1s[2]:.3f} | "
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

    # Test set: used once, with the checkpoint chosen on validation loss.
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    _, f1s = evaluate(model, test_loader, criterion, device, amp_device)
    print(f"\nTest F1 (checkpoint chosen on val) — down={f1s[0]:.4f}  stat={f1s[1]:.4f}  up={f1s[2]:.4f}")
    return {0: round(f1s[0], 4), 1: round(f1s[1], 4), 2: round(f1s[2], 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=1, choices=list(HORIZONS))
    parser.add_argument("--all",     action="store_true", help="Run all 5 horizons")
    args = parser.parse_args()

    cfg = load_config("configs/pipeline.yaml")

    if args.all:
        all_results = {}
        for k in HORIZONS:
            all_results[k] = run(k, cfg)
        plot_f1_by_horizon(all_results, "CNN_LSTM_F1_by_Horizon")
    else:
        run(args.horizon, cfg)