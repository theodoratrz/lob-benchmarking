"""
CNN-LSTM baseline: three small conv blocks followed by a 2-layer LSTM, no
Inception module. Input layout (B, 1, 40, T), as for the DeepLOB-inspired
model, with the same axis caveats.
"""
from __future__ import annotations

import torch
import torch.nn as nn

INPUT_LAYOUT = "features_first"   # (B, 1, 40, T)


class CNNLSTM(nn.Module):
    """
    CNN-LSTM: lean convolutional feature extractor + LSTM.

    Conv block 1  : Conv2d(1->16, kernel (1,2)) + BN + LeakyReLU
    Conv block 2  : Conv2d(16->32, kernel (4,1)) + BN + LeakyReLU
    Conv block 3  : Conv2d(32->64, kernel (4,1)) + BN + LeakyReLU
    LSTM          : 2-layer, hidden=64, over the flattened H*W positions
    Classifier    : Linear(64 -> 3)

    No Inception module, unlike the DeepLOB-inspired model: the LSTM sees
    64-dim rather than 192-dim vectors.
    """

    def __init__(self, T: int = 10, num_classes: int = 3):
        super().__init__()

        # --- Conv block 1: kernel (1,2) spans 2 time steps of one feature ---
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 2: kernel (4,1) spans 4 adjacent features at one time step ---
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(4, 1), padding=(2, 0)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),
        )
        # --- Conv block 3: kernel (4,1) over features again (padding keeps the size) ---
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
        x = x[:, -1, :]                # last position of the flattened sequence: (B, 64)
        return self.classifier(x)       # (B, 3)
