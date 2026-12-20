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
                 layout: str = "time_first", max_windows: int | None = None):
        if layout not in ("time_first", "features_first"):
            raise ValueError(f"unknown layout {layout!r}")
        self.T = T
        self.layout = layout
        self.label_col = fi2010.label_col(horizon)

        df = load_split(parquet_dir, split, fi2010.lob_cols() + [self.label_col])
        self.features = df[fi2010.lob_cols()].to_numpy(np.float32)       # (N, 40)
        self.labels = df[self.label_col].to_numpy(np.int64)               # (N,)
        self.keys = df[["file", "stock", "row"]]
        segment = (df["file"].astype(str) + "/" + df["stock"].astype(str)).to_numpy()
        self.starts = fi2010.window_starts(segment, df["row"].to_numpy(), T)
        if max_windows is not None and max_windows < len(self.starts):
            # Evenly spaced windows over the whole split (all stocks and days),
            # for quick checks only; full runs use every window.
            keep = np.linspace(0, len(self.starts) - 1, max_windows).round().astype(np.int64)
            self.starts = self.starts[np.unique(keep)]

    def __len__(self) -> int:
        return len(self.starts)

    def window_labels(self) -> np.ndarray:
        """Labels of every window (the label at each window's last row)."""
        return self.labels[self.starts + self.T - 1]

    def window_keys(self) -> pd.DataFrame:
        """file, stock, row of each window's last (labelled) snapshot."""
        return self.keys.iloc[self.starts + self.T - 1].reset_index(drop=True)

    def __getitem__(self, idx: int):
        start = self.starts[idx]
        window = self.features[start: start + self.T]                       # (T, 40)
        x = torch.from_numpy(np.array(window if self.layout == "time_first" else window.T, copy=True))
        return x.unsqueeze(0), torch.tensor(self.labels[start + self.T - 1])


class EpochShuffleSampler(torch.utils.data.Sampler):
    """
    A fresh random order of the training windows every epoch, fixed by
    (seed, epoch) alone. Call set_epoch(e) before each epoch. Because the order
    does not depend on how many random numbers were drawn before, a run resumed
    from a checkpoint sees exactly the batches an uninterrupted run would.
    """

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        state = np.random.SeedSequence([self.seed, self.epoch]).generate_state(2, dtype=np.uint32)
        g = torch.Generator()
        g.manual_seed(int(state[0]) << 32 | int(state[1]))
        return iter(torch.randperm(self.n, generator=g).tolist())

    def __len__(self) -> int:
        return self.n


def make_loaders(cfg: dict, params: dict, horizon: int, layout: str, seed: int):
    """Train (shuffled per epoch, see EpochShuffleSampler), val and test loaders."""
    from torch.utils.data import DataLoader

    from src.repro import seed_worker, torch_generator

    parquet_dir = cfg["data"]["processed_dir"] + "/fi2010"
    T = params["T"]
    workers = params.get("num_workers", 0)
    common = dict(batch_size=params["batch_size"], num_workers=workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                  worker_init_fn=seed_worker)
    # Optional cap on windows per split (config key "max_windows", e.g. for the
    # Colab determinism check); absent in the full benchmark config.
    cap = cfg.get("max_windows") or {}
    train_ds, val_ds, test_ds = (
        LOBDataset(parquet_dir, split, horizon=horizon, T=T, layout=layout, max_windows=cap.get(split))
        for split in ("train", "val", "test"))
    # The generator only seeds the DataLoader workers (the datasets use no
    # randomness); shuffling comes from the sampler.
    # drop_last (default true) skips the last partial training batch each epoch;
    # DeepLOB's config sets it false, as Keras's fit keeps that batch.
    return (DataLoader(train_ds, sampler=EpochShuffleSampler(len(train_ds), seed),
                       drop_last=params.get("drop_last", True),
                       generator=torch_generator(seed), **common),
            DataLoader(val_ds, shuffle=False, **common),
            DataLoader(test_ds, shuffle=False, **common))
