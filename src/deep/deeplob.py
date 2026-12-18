"""
DeepLOB, as published: Zhang, Zohren and Roberts, "DeepLOB: Deep Convolutional
Neural Networks for Limit Order Books", arXiv:1808.03668 v6 (IEEE Trans.
Signal Processing 67(11), 2019). Section IV-B, Figures 3 and 4.

Input (1, T, 40): T = 100 most recent snapshots (Sec. III-C) x 40 LOB
features ordered per level as ask price, ask volume, bid price, bid volume
(Eq. 6), which is the column order of src.fi2010.lob_cols().

Layers (Fig. 3; "1x2@16" = 16 filters of size 1 x 2, first dimension time):
    1x2@16 stride 1x2, 4x1@16, 4x1@16      -> (16, T, 20)  price/volume per level
    1x2@16 stride 1x2, 4x1@16, 4x1@16      -> (16, T, 10)  "micro-price" per level
    1x10@16,           4x1@16, 4x1@16      -> (16, T, 1)   all levels together
    Inception@32 (Fig. 4), branches concatenated:
        1x1@32 -> 3x1@32
        1x1@32 -> 5x1@32
        max-pool 3x1 stride 1 -> 1x1@32    -> (96, T, 1)
    LSTM, 64 units, over the T time steps    -> 64
    Dense 3, softmax                         -> class probabilities
That is 60,691 parameters as Keras counts them; the paper says "about
60,000". PyTorch reports 60,947 because its LSTM keeps two bias vectors
(4 x 64 = 256 redundant parameters).

Stated in the paper and followed here: zero padding so that the time length
never changes; Leaky-ReLU with slope 0.01 after every convolution; no pooling
except inside the Inception module; no batch normalisation or dropout is
mentioned and none is used.

Where the paper is silent, the choices made here:
  * Padding of the even-sized 4x1 kernels: one row before, two after, as
    Keras "same" padding does (the paper used Keras).
  * Leaky-ReLU is also applied after the Inception convolutions (the paper
    says it is used after every convolutional layer).
  * Max-pool padding uses -inf, so padded rows never win (Keras "same"
    pooling behaves the same way; the paper says "zero padding").
  * One LSTM layer; the class is read from its output at the last time
    step, whose label is the window's label. The paper says the output gives
    "the probability of each price movement class at each time step".
  * The model returns logits; softmax is part of the cross-entropy loss.
  * PyTorch's default weight initialisation (the paper gives none).
"""
from __future__ import annotations

import torch
import torch.nn as nn

INPUT_LAYOUT = "time_first"
LEAKY_SLOPE = 0.01


def _conv(in_ch: int, out_ch: int, kernel: tuple[int, int], stride: tuple[int, int] = (1, 1)) -> nn.Sequential:
    # Kernels along time (k x 1) keep the time length with zero padding,
    # (k-1)//2 rows before and the rest after (Keras "same"); kernels along
    # levels (1 x k) need no padding.
    k = kernel[0]
    layers = [nn.ZeroPad2d((0, 0, (k - 1) // 2, k - 1 - (k - 1) // 2))] if k > 1 else []
    return nn.Sequential(*layers, nn.Conv2d(in_ch, out_ch, kernel, stride=stride),
                         nn.LeakyReLU(LEAKY_SLOPE))


class DeepLOB(nn.Module):
    def __init__(self, T: int = 100, filters: int = 16, inception: int = 32, lstm_units: int = 64,
                 num_classes: int = 3):
        super().__init__()
        f = filters
        self.conv = nn.Sequential(
            _conv(1, f, (1, 2), stride=(1, 2)), _conv(f, f, (4, 1)), _conv(f, f, (4, 1)),
            _conv(f, f, (1, 2), stride=(1, 2)), _conv(f, f, (4, 1)), _conv(f, f, (4, 1)),
            _conv(f, f, (1, 10)), _conv(f, f, (4, 1)), _conv(f, f, (4, 1)),
        )
        self.branch3 = nn.Sequential(_conv(f, inception, (1, 1)), _conv(inception, inception, (3, 1)))
        self.branch5 = nn.Sequential(_conv(f, inception, (1, 1)), _conv(inception, inception, (5, 1)))
        self.branch_pool = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                         _conv(f, inception, (1, 1)))
        self.lstm = nn.LSTM(input_size=3 * inception, hidden_size=lstm_units, batch_first=True)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: (B, 1, T, 40)
        x = self.conv(x)                                          # (B, 16, T, 1)
        x = torch.cat([self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1)  # (B, 96, T, 1)
        x = x.squeeze(-1).transpose(1, 2)                         # (B, T, 96)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])                                # logits, (B, 3)
