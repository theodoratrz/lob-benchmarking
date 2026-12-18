"""Unit tests for file format, label mapping, stock boundaries, splits and windows."""
import numpy as np
import pandas as pd
import pytest

from src import fi2010
from tests.conftest import make_raw, real_file

TRAIN_META = {"file": "Train_Dst_NoAuction_DecPre_CF_7.txt", "kind": "train", "fold": 7, "day": None}
TEST_META = {"file": "Test_Dst_NoAuction_DecPre_CF_7.txt", "kind": "test", "fold": 7, "day": 8}


# --- labels -----------------------------------------------------------------

def test_label_mapping_is_pinned_to_dataset_record():
    # Fairdata record: '1' up, '2' stationary, '3' down.
    assert fi2010.CLASS_NAMES == ("down", "stationary", "up")
    assert {k: fi2010.CLASS_NAMES[v] for k, v in fi2010.RAW_LABEL_TO_CLASS.items()} == \
        {1: "up", 2: "stationary", 3: "down"}


def test_horizons_follow_dataset_paper():
    assert fi2010.HORIZONS == (1, 2, 3, 5, 10)
    assert fi2010.label_cols() == ["label_h1", "label_h2", "label_h3", "label_h5", "label_h10"]
    with pytest.raises(ValueError):
        fi2010.label_col(4)


def test_to_frame_maps_each_label_row_to_its_horizon(raw):
    df = fi2010.to_frame(raw, TRAIN_META)
    lut = {1: 2, 2: 1, 3: 0}
    for i, h in enumerate(fi2010.HORIZONS):
        expected = np.vectorize(lut.get)(raw[144 + i].astype(int))
        np.testing.assert_array_equal(df[f"label_h{h}"].to_numpy(), expected)


# --- columns ----------------------------------------------------------------

def test_lob_column_order_is_ask_price_ask_vol_bid_price_bid_vol():
    cols = fi2010.lob_cols()
    assert len(cols) == 40
    assert cols[:4] == ["ask_price_1", "ask_vol_1", "bid_price_1", "bid_vol_1"]
    assert cols[-4:] == ["ask_price_10", "ask_vol_10", "bid_price_10", "bid_vol_10"]
    assert len(fi2010.feature_cols()) == 144


def test_named_ask_price_is_above_bid_price(raw):
    df = fi2010.to_frame(raw, TRAIN_META)
    assert (df["ask_price_1"] > df["bid_price_1"]).all()
    np.testing.assert_array_equal(df["ask_price_1"].to_numpy(), raw[0])
    np.testing.assert_array_equal(df["bid_vol_10"].to_numpy(), raw[39])
    np.testing.assert_array_equal(df["feat_103"].to_numpy(), raw[143])


def test_parse_filename():
    assert fi2010.parse_filename("x/Train_Dst_NoAuction_DecPre_CF_7.txt")["kind"] == "train"
    assert fi2010.parse_filename("Test_Dst_NoAuction_DecPre_CF_9.txt")["day"] == 10
    with pytest.raises(ValueError):
        fi2010.parse_filename("data.txt")


# --- stock boundaries -------------------------------------------------------

def test_stock_boundaries_found_from_price_jumps(raw):
    starts = fi2010.stock_boundaries(fi2010.mid_price(raw))
    np.testing.assert_array_equal(starts, [0, 30, 70, 120, 180])
    df = fi2010.to_frame(raw, TRAIN_META)
    assert df.groupby("stock").size().tolist() == [30, 40, 50, 60, 70]
    assert (df.groupby("stock")["row_in_stock"].min() == 0).all()


def test_stock_boundaries_reject_wrong_segment_count():
    raw = make_raw(seg_sizes=(30, 40, 50, 60), levels=(0.26, 0.13, 0.17, 0.35))
    with pytest.raises(ValueError, match="expected 5"):
        fi2010.stock_boundaries(fi2010.mid_price(raw))


# --- splits -------------------------------------------------------------------

@pytest.mark.parametrize("max_T", [10, 100])
def test_val_is_last_20pct_of_each_stock_with_gap(max_T):
    sizes = (300, 400, 500, 600, 700)
    df = fi2010.to_frame(make_raw(seg_sizes=sizes), TRAIN_META)
    gap = fi2010.split_gap(max_T)
    assert gap == max_T - 1 + 10
    df["split"] = fi2010.assign_splits(df, val_frac=0.2, gap=gap)
    for stock, n in enumerate(sizes):
        g = df[df["stock"] == stock]
        val, tr, gp = (g[g["split"] == s]["row_in_stock"] for s in ("val", "train", "gap"))
        assert len(val) == int(np.floor(n * 0.2))
        assert val.max() == n - 1 and val.min() == n - len(val)          # val is the tail
        assert len(gp) == gap and gp.min() == tr.max() + 1                # gap sits between
        # No train label horizon and no val window history can reach across.
        assert val.min() - tr.max() - 1 >= (max_T - 1) + max(fi2010.HORIZONS)


def test_test_files_are_all_test(raw):
    df = fi2010.to_frame(raw, TEST_META)
    assert (fi2010.assign_splits(df, val_frac=0.2, gap=19) == "test").all()


# --- windows ------------------------------------------------------------------

def naive_window_starts(keys, rows, T):
    return np.array([i for i in range(len(rows) - T + 1)
                     if len(set(keys[i:i + T])) == 1 and all(np.diff(rows[i:i + T]) == 1)],
                    dtype=np.int64)


@pytest.mark.parametrize("T", [1, 2, 5, 10])
def test_window_starts_never_cross_segments_or_gaps(T):
    keys = np.array(["a"] * 12 + ["b"] * 3 + ["c"] * 20)
    rows = np.concatenate([np.arange(12), np.arange(3), np.r_[0:8, 20:32]])  # gap inside "c"
    got = fi2010.window_starts(keys, rows, T)
    np.testing.assert_array_equal(got, naive_window_starts(keys, rows, T))
    for s in got:
        assert len(set(keys[s:s + T])) == 1
        assert (np.diff(rows[s:s + T]) == 1).all()


# --- real data (skipped when data/raw is absent) -----------------------------

REAL_FILES = {
    "Train_Dst_NoAuction_DecPre_CF_7.txt": [23336, 44874, 38549, 54675, 93316],
    "Test_Dst_NoAuction_DecPre_CF_7.txt": [2647, 8662, 8591, 13229, 22349],
    "Test_Dst_NoAuction_DecPre_CF_8.txt": [1873, 9271, 10036, 12880, 18112],
    "Test_Dst_NoAuction_DecPre_CF_9.txt": [1888, 5128, 5722, 5821, 13378],
}


@pytest.mark.parametrize("name", sorted(REAL_FILES))
def test_real_file_has_five_stocks(name):
    raw = fi2010.read_raw(real_file(name))
    df = fi2010.to_frame(raw, fi2010.parse_filename(name))
    assert df.groupby("stock").size().tolist() == REAL_FILES[name]
    assert (df["ask_price_1"] >= df["bid_price_1"]).all()


def test_real_labels_lean_towards_one_equals_up():
    """
    Weak check of the record's '1 = up': the mean future mid-price return
    over the label's horizon is higher for 'up' rows than for 'down' rows.
    This pins the direction only; the published rule does not reproduce
    the labels (see README).
    """
    raw = fi2010.read_raw(real_file("Test_Dst_NoAuction_DecPre_CF_9.txt"))
    df = fi2010.to_frame(raw, fi2010.parse_filename("Test_Dst_NoAuction_DecPre_CF_9.txt"))
    mid = fi2010.mid_price(raw)
    for h in fi2010.HORIZONS:
        rets, labels = [], []
        for _, g in df.groupby("stock"):
            m = mid[g.index.to_numpy()]
            cs = np.concatenate([[0.0], np.cumsum(m)])
            t = np.arange(len(m) - h)
            rets.append(((cs[t + 1 + h] - cs[t + 1]) / h - m[t]) / m[t])
            labels.append(g[f"label_h{h}"].to_numpy()[t])
        r, lab = np.concatenate(rets), np.concatenate(labels)
        nz = (lab != 1) & (r != 0)
        agree = np.mean((r[nz] > 0) == (lab[nz] == 2))
        assert agree > 0.5, f"h={h}: sign agreement {agree:.3f}"


@pytest.mark.parametrize("name", sorted(REAL_FILES))
def test_committed_sample_is_an_exact_copy_of_the_real_data(name):
    """tests/data/fi2010_sample holds the first rows of each stock, values unchanged."""
    import os
    from tests.conftest import ROOT
    full = fi2010.read_raw(real_file(name))
    sample = fi2010.read_raw(os.path.join(ROOT, "tests", "data", "fi2010_sample", name + ".gz"))
    starts = fi2010.stock_boundaries(fi2010.mid_price(full))
    n = sample.shape[1] // fi2010.N_STOCKS
    cols = np.concatenate([np.arange(s, s + n) for s in starts])
    np.testing.assert_array_equal(sample, full[:, cols])
