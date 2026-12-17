"""
Sliding-window PyTorch dataset over the FI-2010 Parquet store.

Each sample is a window of T consecutive snapshots of one stock, shaped
(1, T, 40) (time x features, as in the DeepLOB paper) or (1, 40, T) if
`layout="features_first"`. The label is the class at the last snapshot.

Windows never cross a boundary between files (days 8, 9, 10 of the test
set), stocks, or splits, and never skip rows. Inside the training file the
seven training days of a stock are stored back to back and cannot be told
apart from the data, so a training window may span a day boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src import fi2010

META = ["file", "stock", "row", "split"]


def load_split(parquet_dir: str, split: str, columns: list[str]) -> pd.DataFrame:
    """Read one split from the store, sorted by file, stock and row."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train, val or test, got {split!r}")
    df = pd.read_parquet(parquet_dir, columns=columns + ["file", "stock", "row"],
                         filters=[("split", "==", split)])
    return df.sort_values(["file", "stock", "row"], kind="stable").reset_index(drop=True)


class LOBDataset(Dataset):
    def __init__(self, parquet_dir: str, split: str, horizon: int = 1, T: int = 10,
                 layout: str = "time_first"):
        if layout not in ("time_first", "features_first"):
            raise ValueError(f"unknown layout {layout!r}")
        self.T = T
        self.layout = layout
        self.label_col = fi2010.label_col(horizon)

        df = load_split(parquet_dir, split, fi2010.lob_cols() + [self.label_col])
        self.features = df[fi2010.lob_cols()].to_numpy(np.float32)       # (N, 40)
        self.labels = df[self.label_col].to_numpy(np.int64)               # (N,)
        keys = (df["file"].astype(str) + "/" + df["stock"].astype(str)).to_numpy()
        self.starts = fi2010.window_starts(keys, df["row"].to_numpy(), T)

    def __len__(self) -> int:
        return len(self.starts)

    def window_labels(self) -> np.ndarray:
        """Labels of every window (the label at each window's last row)."""
        return self.labels[self.starts + self.T - 1]

    def __getitem__(self, idx: int):
        start = self.starts[idx]
        window = self.features[start: start + self.T]                       # (T, 40)
        x = torch.from_numpy(np.array(window if self.layout == "time_first" else window.T, copy=True))
        return x.unsqueeze(0), torch.tensor(self.labels[start + self.T - 1])


def make_loaders(cfg: dict, horizon: int, layout: str = "features_first"):
    from torch.utils.data import DataLoader

    parquet_dir = cfg["data"]["processed_dir"] + "/fi2010"
    T = cfg.get("model", {}).get("T", 10)
    loader_cfg = cfg.get("dataloader", {})
    workers = loader_cfg.get("num_workers", 4)
    common = dict(batch_size=loader_cfg.get("batch_size", 256), num_workers=workers,
                  pin_memory=loader_cfg.get("pin_memory", True), persistent_workers=workers > 0)

    train_ds = LOBDataset(parquet_dir, "train", horizon=horizon, T=T, layout=layout)
    val_ds = LOBDataset(parquet_dir, "val", horizon=horizon, T=T, layout=layout)
    test_ds = LOBDataset(parquet_dir, "test", horizon=horizon, T=T, layout=layout)
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **common),
            DataLoader(val_ds, shuffle=False, **common),
            DataLoader(test_ds, shuffle=False, **common))
