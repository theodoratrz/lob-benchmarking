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
    starts = fi2010.stock_boundaries(fi2010.mid_price(full))     # DecPre boundaries, for both versions
    for version in (name, fi2010.with_normalisation(name, "ZScore")):
        full = fi2010.read_raw(real_file(version))
        sample = fi2010.read_raw(os.path.join(ROOT, "tests", "data", "fi2010_sample", version + ".gz"))
        n = sample.shape[1] // fi2010.N_STOCKS
        cols = np.concatenate([np.arange(s, s + n) for s in starts])
        np.testing.assert_array_equal(sample, full[:, cols])


# --- z-score files: same rows as DecPre, boundaries taken from DecPre ---------

def _pair(name, source):
    """(DecPre, z-score) arrays of one file, from data/raw or the committed sample."""
    import os
    from tests.conftest import ROOT
    zname = fi2010.with_normalisation(name, "ZScore")
    if source == "sample":
        d = os.path.join(ROOT, "tests", "data", "fi2010_sample")
        return fi2010.read_raw(os.path.join(d, name + ".gz")), fi2010.read_raw(os.path.join(d, zname + ".gz"))
    return fi2010.read_raw(real_file(name)), fi2010.read_raw(real_file(zname))


def test_with_normalisation_maps_file_names():
    assert fi2010.with_normalisation("Train_Dst_NoAuction_ZScore_CF_7.txt", "DecPre") == \
        "Train_Dst_NoAuction_DecPre_CF_7.txt"
    assert fi2010.with_normalisation("Test_Dst_NoAuction_DecPre_CF_9.txt.gz", "ZScore") == \
        "Test_Dst_NoAuction_ZScore_CF_9.txt.gz"


@pytest.mark.parametrize("source", ["sample", "real"])
@pytest.mark.parametrize("name", sorted(REAL_FILES))
def test_zscore_file_has_same_rows_labels_and_stock_boundaries_as_decpre(name, source):
    dec, z = _pair(name, source)
    assert z.shape == dec.shape
    np.testing.assert_array_equal(z[fi2010.N_FEATURES:], dec[fi2010.N_FEATURES:])
    # Each LOB feature of the z-score file is one linear map of the DecPre
    # feature over the whole file (no boundaries used), so the rows are the
    # same snapshots in the same order.
    fits = {}
    for f in range(fi2010.N_LOB):
        s, c = np.polyfit(dec[f], z[f], 1)
        assert np.max(np.abs(z[f] - (s * dec[f] + c))) < 1e-5 * max(1.0, np.abs(z[f]).max()), f
        fits[f] = (s, c)
    # Boundaries found in the z-score file (prices mapped back with those fits)
    # equal the DecPre boundaries; so do the per-stock row counts.
    back = z[:fi2010.N_LOB].copy()
    for f, (s, c) in fits.items():
        back[f] = (z[f] - c) / s
    starts_dec = fi2010.stock_boundaries(fi2010.mid_price(dec))
    starts_z = fi2010.stock_boundaries(fi2010.mid_price(back))
    np.testing.assert_array_equal(starts_z, starts_dec)
    meta = fi2010.parse_filename(name)
    rows_dec = fi2010.to_frame(dec, meta).groupby("stock").size().tolist()
    rows_z = fi2010.to_frame(z, meta, starts=starts_dec).groupby("stock").size().tolist()
    assert rows_z == rows_dec
    if source == "real":
        assert rows_dec == REAL_FILES[name]


def test_zscore_statistics_come_from_the_days_before():
    """
    Pins what we found (the dataset paper does not say which data the z-score
    mean and SD come from): each z-score file is (x - mean) / SD per feature,
    with mean and SD (dividing by N) over all five stocks of every day before
    it: days 1-7 for the training file and day 8, days 1-8 for day 9, days
    1-9 for day 10. Features constant over those days are 0.
    """
    names = ["Train_Dst_NoAuction_DecPre_CF_7.txt", "Test_Dst_NoAuction_DecPre_CF_7.txt",
             "Test_Dst_NoAuction_DecPre_CF_8.txt", "Test_Dst_NoAuction_DecPre_CF_9.txt"]
    dec = {n: fi2010.read_raw(real_file(n))[:fi2010.N_FEATURES] for n in names}
    preceding = {names[0]: names[:1], names[1]: names[:1], names[2]: names[:2], names[3]: names[:3]}
    for n in names:
        z = fi2010.read_raw(real_file(fi2010.with_normalisation(n, "ZScore")))[:fi2010.N_FEATURES]
        ref = np.hstack([dec[p] for p in preceding[n]])
        mu, sd = ref.mean(axis=1, keepdims=True), ref.std(axis=1, keepdims=True)
        const = sd[:, 0] == 0
        expected = (dec[n] - mu) / np.where(sd == 0, 1.0, sd)
        assert np.abs(z[~const] - expected[~const]).max() < 5e-4, n
        assert (z[const] == 0).all(), n


def test_to_frame_rejects_invalid_stock_starts(raw):
    with pytest.raises(ValueError):
        fi2010.to_frame(raw, TRAIN_META, starts=np.array([0, 10, 5, 20, 30]))
    with pytest.raises(ValueError):
        fi2010.to_frame(raw, TRAIN_META, starts=np.array([0, 10, 20]))


# --- our z-score normalisation (configs/full.yaml) -----------------------------

def test_apply_zscore_uses_given_statistics_and_zeroes_constant_features(raw):
    raw = raw.copy()
    raw[50] = 3.0                                   # a constant feature
    mean, sd = fi2010.zscore_stats([raw])
    z = fi2010.apply_zscore(raw, mean, sd)
    keep = sd > 0
    np.testing.assert_allclose(z[:fi2010.N_FEATURES][keep].mean(axis=1), 0.0, atol=1e-9)
    np.testing.assert_allclose(z[:fi2010.N_FEATURES][keep].std(axis=1), 1.0, atol=1e-9)
    assert (z[50] == 0).all()
    np.testing.assert_array_equal(z[fi2010.N_FEATURES:], raw[fi2010.N_FEATURES:])


def test_own_zscore_reproduces_published_training_file_and_day_8_but_not_days_9_10():
    """
    configs/full.yaml z-scores every file with the training days' (1-7)
    statistics. That reproduces the published z-score training file and test
    day 8; the published days 9 and 10 use days 1-8 and 1-9, so ours differ
    there (our own normalisation for those two days).
    """
    names = ["Train_Dst_NoAuction_DecPre_CF_7.txt", "Test_Dst_NoAuction_DecPre_CF_7.txt",
             "Test_Dst_NoAuction_DecPre_CF_8.txt", "Test_Dst_NoAuction_DecPre_CF_9.txt"]
    dec = {n: fi2010.read_raw(real_file(n)) for n in names}
    mean, sd = fi2010.zscore_stats([dec[names[0]]])
    for n in names:
        ours = fi2010.apply_zscore(dec[n], mean, sd)
        published = fi2010.read_raw(real_file(fi2010.with_normalisation(n, "ZScore")))
        diff = np.abs(ours[:fi2010.N_FEATURES] - published[:fi2010.N_FEATURES]).max()
        if n in names[:2]:
            assert diff < 5e-4, (n, diff)
        else:
            assert diff > 1e-2, (n, diff)
