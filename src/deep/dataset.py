"""
deep/dataset.py — PyTorch Dataset for LOB sequence tensors.
Owner: Dora

Reads the deep Parquet store (partitioned by stock_id / split) and serves
(x, y) pairs where:
    x : FloatTensor of shape (1, 40, T)  — 1 channel, 40 LOB features, T timesteps
    y : LongTensor scalar                 — class label {0=down, 1=stationary, 2=up}

The (1, 40, T) layout matches DeepLOB's expected input exactly.
T is configurable (default 10, as per config).

Interface contract:
    dataset = LOBDataset(parquet_dir, split="train", horizon=1, T=10)
    x, y = dataset[0]   # x.shape == (1, 40, 10)
    loader = DataLoader(dataset, batch_size=64, pin_memory=True,
                        num_workers=4, persistent_workers=True)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LOB_COLS = [
    f"{side}_{feat}_{level}"
    for level in range(1, 11)
    for side in ("bid", "ask")
    for feat in ("price", "vol")
]  # 40 columns, ordered by level then side then feature


class LOBDataset(Dataset):
    """
    Sliding-window Dataset over LOB snapshots.

    Each sample is a window of T consecutive snapshots for a single stock,
    reshaped into a (1, 40, T) tensor. The label is taken from the last
    timestep in the window (i.e. the prediction target at that point).

    Args:
        parquet_dir : path to data/processed/deep (Spark partition root)
        split       : "train" or "test"
        horizon     : prediction horizon k in {1, 3, 5, 10}
        T           : sequence length (number of LOB snapshots per sample)
        stock_ids   : optional list of stock_ids to include; None = all
    """

    def __init__(
        self,
        parquet_dir: str,
        split: str,
        horizon: int = 1,
        T: int = 10,
        stock_ids: list[int] | None = None,
    ):
        assert split in ("train", "test"), f"split must be 'train' or 'test', got {split!r}"
        assert horizon in (1, 3, 5, 10), f"horizon must be in {{1,3,5,10}}, got {horizon}"

        self.T       = T
        self.label_col = f"label_k{horizon}"

        df = pd.read_parquet(parquet_dir, engine="pyarrow")
        df = df[df["split"] == split]
        if stock_ids is not None:
            df = df[df["stock_id"].isin(stock_ids)]

        # Sort by stock then timestep so windows don't cross stock boundaries
        df = df.sort_values(["stock_id", "timestep"]).reset_index(drop=True)

        self.features = df[LOB_COLS].values.astype(np.float32)   # (N, 40)
        self.labels   = df[self.label_col].values.astype(np.int64) # (N,)
        self.stock_ids = df["stock_id"].values                     # (N,) for boundary guard

        # Build valid window start indices — exclude windows that cross stocks
        starts = []
        for i in range(len(df) - T):
            if self.stock_ids[i] == self.stock_ids[i + T - 1]:
                starts.append(i)
        self.starts = np.array(starts, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        start = self.starts[idx]
        window = self.features[start : start + self.T]      # (T, 40)
        x = torch.from_numpy(window.T)                      # (40, T)
        x = x.unsqueeze(0)                                  # (1, 40, T)
        y = torch.tensor(self.labels[start + self.T - 1])   # scalar
        return x, y


def make_loaders(cfg: dict, horizon: int = 1):
    """
    Convenience factory — returns (train_loader, test_loader) ready for GPU training.

    Uses pinned memory and persistent workers as configured in config.yaml.
    """
    from torch.utils.data import DataLoader

    data_cfg   = cfg["data"]
    loader_cfg = cfg.get("dataloader", {})
    parquet_dir = data_cfg["processed_dir"] + "/deep"
    T           = cfg.get("model", {}).get("T", 10)

    train_ds = LOBDataset(parquet_dir, split="train", horizon=horizon, T=T)
    test_ds  = LOBDataset(parquet_dir, split="test",  horizon=horizon, T=T)

    train_loader = DataLoader(
        train_ds,
        batch_size=loader_cfg.get("batch_size", 256),
        shuffle=True,
        num_workers=loader_cfg.get("num_workers", 4),
        pin_memory=loader_cfg.get("pin_memory", True),
        persistent_workers=loader_cfg.get("num_workers", 4) > 0,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=loader_cfg.get("batch_size", 256),
        shuffle=False,
        num_workers=loader_cfg.get("num_workers", 4),
        pin_memory=loader_cfg.get("pin_memory", True),
        persistent_workers=loader_cfg.get("num_workers", 4) > 0,
    )
    return train_loader, test_loader


if __name__ == "__main__":
    # Smoke test — run from project root: python3 -m src.deep.dataset
    import sys
    sys.path.append(".")
    from src.utils import load_config

    cfg = load_config("configs/pipeline.yaml")
    parquet_dir = cfg["data"]["processed_dir"] + "/deep"

    ds = LOBDataset(parquet_dir, split="train", horizon=1, T=10)
    print(f"Dataset size : {len(ds):,}")
    x, y = ds[0]
    print(f"x.shape      : {x.shape}")   # expect (1, 40, 10)
    print(f"x.dtype      : {x.dtype}")   # expect torch.float32
    print(f"y            : {y}")          # expect tensor(0|1|2)

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=64, num_workers=0)
    xb, yb = next(iter(loader))
    print(f"batch x      : {xb.shape}")  # expect (64, 1, 40, 10)
    print(f"batch y      : {yb.shape}")  # expect (64,)
    print("Smoke test passed.")