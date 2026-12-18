"""Tests for the PyTorch window dataset over the Parquet store."""
import numpy as np
import pandas as pd
import pytest

from src import fi2010
from tests.conftest import make_raw

TRAIN_META = {"file": "Train_Dst_NoAuction_DecPre_CF_7.txt", "kind": "train", "fold": 7, "day": None}
TEST_META = {"file": "Test_Dst_NoAuction_DecPre_CF_7.txt", "kind": "test", "fold": 7, "day": 8}


def test_dataset_windows_stay_inside_stock_and_split(tmp_path):
    torch = pytest.importorskip("torch")
    from src.deep.dataset import LOBDataset

    frames = []
    for meta in (TRAIN_META, TEST_META):
        df = fi2010.to_frame(make_raw(seg_sizes=(300, 400, 500, 600, 700)), meta)
        df["split"] = fi2010.assign_splits(df, val_frac=0.2, gap=fi2010.split_gap(10))
        frames.append(df)
    pd.concat(frames).to_parquet(tmp_path / "store", partition_cols=["split"])

    T = 10
    for split in ("train", "val", "test"):
        ds = LOBDataset(str(tmp_path / "store"), split, horizon=5, T=T, layout="time_first")
        df = pd.concat(frames)
        df = df[df["split"] == split].sort_values(["file", "stock", "row"]).reset_index(drop=True)
        # Every window: one file, one stock, consecutive rows.
        for s in ds.starts:
            w = df.iloc[s:s + T]
            assert w["file"].nunique() == 1 and w["stock"].nunique() == 1
            assert (np.diff(w["row"].to_numpy()) == 1).all()
        # Windows per (file, stock) = rows - T + 1.
        expected = sum(max(0, n - T + 1) for n in df.groupby(["file", "stock"]).size())
        assert len(ds) == expected
        x, y = ds[0]
        assert tuple(x.shape) == (1, T, 40) and x.dtype == torch.float32
        assert int(y) == df["label_h5"].iloc[ds.starts[0] + T - 1]
        x2, _ = LOBDataset(str(tmp_path / "store"), split, horizon=5, T=T, layout="features_first")[0]
        assert tuple(x2.shape) == (1, 40, T)


def test_max_windows_takes_evenly_spaced_windows_from_every_stock(tmp_path):
    pytest.importorskip("torch")
    from src.deep.dataset import LOBDataset

    df = fi2010.to_frame(make_raw(seg_sizes=(300, 400, 500, 600, 700)), TEST_META)
    df["split"] = "test"
    df.to_parquet(tmp_path / "store", partition_cols=["split"])
    full = LOBDataset(str(tmp_path / "store"), "test", horizon=5, T=10)
    small = LOBDataset(str(tmp_path / "store"), "test", horizon=5, T=10, max_windows=50)
    assert len(small) == 50
    assert np.isin(small.starts, full.starts).all() and (np.diff(small.starts) > 0).all()
    assert small.starts[0] == full.starts[0] and small.starts[-1] == full.starts[-1]
    assert set(small.window_keys()["stock"]) == set(full.window_keys()["stock"])
    # A cap at or above the number of windows changes nothing.
    big = LOBDataset(str(tmp_path / "store"), "test", horizon=5, T=10, max_windows=10**9)
    assert np.array_equal(big.starts, full.starts)
