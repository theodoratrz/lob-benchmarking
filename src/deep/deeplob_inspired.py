"""DeepLOB-inspired model (kept as a baseline; see class docstring for how it differs from the paper)."""
from __future__ import annotations

import torch
import torch.nn as nn

INPUT_LAYOUT = "features_first"   # (B, 1, 40, T)


class DeepLOBInspired(nn.Module):
    """
    DeepLOB-inspired network (this repo's original model; NOT the published
    DeepLOB architecture). Input is (B, 1, 40, T): features on the height
    axis, time on the width axis, so (1, 2) kernels span two time steps and
    (k, 1) kernels span k features, and the LSTM runs over the flattened
    feature x time positions rather than over time. Adds BatchNorm and has
    no stride-2 pooling over the feature axis.

    Conv blocks  : Conv(1,2)+BN+LeakyReLU, Conv(4,1)+BN+LeakyReLU (x2, 32 then
                   64 channels), then Conv(4,1)+BN+LeakyReLU to 128 channels.
                   Padding grows both axes slightly; there is no pooling.
    Inception    : parallel 1x1, 3x1, 5x1 branches (64 channels each), concatenated
    LSTM         : 2-layer, hidden=64, over the flattened H*W positions
    Classifier   : Linear(64 -> 3)
    """

    def __init__(self, T: int = 10, num_classes: int = 3):
        super().__init__()

        # --- Conv block 1: (1,2) kernels span time steps, (4,1) kernels span features ---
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
        x = x[:, -1, :]               # last position of the flattened sequence: (B, 64)
        return self.classifier(x)      # (B, 3)
