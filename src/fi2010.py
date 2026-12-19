"""
FI-2010 file format, label mapping, stock boundaries, splits and windows.

Everything here is plain NumPy/pandas (no Spark) so it can be unit-tested.

Sources for the format (see README, "Data"):
  * Fairdata record (urn:nbn:fi:csc-kata20170601153214969115): rows 1-144 are
    features, rows 145-149 are labels for 5 classification problems, and
    "'1' is for up-movement, '2' is for stationary condition and '3' is for
    down-movement". "Fold N" trains on days 1..N and tests on day N+1; every
    file holds all five stocks.
  * Ntakaris et al. (arXiv:1705.03233 v5): the five label rows are for the
    next 1, 2, 3, 5 and 10 events; the 40 raw LOB rows are, per level,
    ask price, ask volume, bid price, bid volume.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

N_ROWS = 149
N_LEVELS = 10
N_LOB = 4 * N_LEVELS            # rows 1-40
N_ENGINEERED = 104              # rows 41-144
N_FEATURES = N_LOB + N_ENGINEERED
N_STOCKS = 5

# Horizons in events, in the order of label rows 145-149 (Ntakaris et al.).
HORIZONS = (1, 2, 3, 5, 10)

# Class indices used everywhere in this repo.
CLASS_NAMES = ("down", "stationary", "up")
# Raw FI-2010 label value -> class index. "1 = up" follows the Fairdata record.
RAW_LABEL_TO_CLASS = {1: 2, 2: 1, 3: 0}

SPLITS = ("train", "gap", "val", "test")

# A one-step relative mid-price change above this marks a change of stock.
# Measured on the four files used: the largest step within a stock is 3.5%
# (training file, probably between trading days; <=0.5% in the test files),
# the smallest jump between stocks is 26.5%.
STOCK_JUMP_THRESHOLD = 0.05

_FILENAME_RE = re.compile(r"^(Train|Test)_Dst_(NoAuction|Auction)_(\w+?)_CF_(\d+)\.txt(\.gz)?$")


def lob_cols(n_levels: int = N_LEVELS) -> list[str]:
    """The 40 raw LOB column names, in file order (level-major)."""
    cols = []
    for level in range(1, n_levels + 1):
        cols += [f"ask_price_{level}", f"ask_vol_{level}", f"bid_price_{level}", f"bid_vol_{level}"]
    return cols


def engineered_cols(n: int = N_ENGINEERED) -> list[str]:
    """Names for the 104 pre-computed features (file rows 41-144)."""
    return [f"feat_{i:03d}" for i in range(n)]


def feature_cols() -> list[str]:
    """All 144 feature columns, in file order."""
    return lob_cols() + engineered_cols()


def label_col(horizon: int) -> str:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon}")
    return f"label_h{horizon}"


def label_cols() -> list[str]:
    return [label_col(h) for h in HORIZONS]


def parse_filename(path: str) -> dict:
    """
    Train_Dst_NoAuction_DecPre_CF_7.txt -> {"kind": "train", "fold": 7, "day": None}
    Test_Dst_NoAuction_DecPre_CF_7.txt  -> {"kind": "test",  "fold": 7, "day": 8}

    For a training file of fold N the rows cover days 1..N; a test file of
    fold N is day N+1.
    """
    name = os.path.basename(path)
    m = _FILENAME_RE.match(name)
    if not m:
        raise ValueError(f"not an FI-2010 file name: {name}")
    kind = m.group(1).lower()
    fold = int(m.group(4))
    return {"file": name, "kind": kind, "fold": fold, "day": fold + 1 if kind == "test" else None}


def with_normalisation(name: str, normalisation: str) -> str:
    """
    The same FI-2010 file in another normalisation, e.g.
    Train_Dst_NoAuction_ZScore_CF_7.txt -> Train_Dst_NoAuction_DecPre_CF_7.txt.
    """
    m = _FILENAME_RE.match(os.path.basename(name))
    if not m:
        raise ValueError(f"not an FI-2010 file name: {name}")
    return name.replace(f"_{m.group(3)}_CF_", f"_{normalisation}_CF_")


def read_raw(path: str) -> np.ndarray:
    """Read one FI-2010 .txt (or .txt.gz) file into a (149, T) float64 array."""
    if path.endswith(".gz"):
        flat = np.loadtxt(path, ndmin=2).ravel()
    else:
        flat = np.fromfile(path, sep=" ")
    if flat.size == 0 or flat.size % N_ROWS:
        raise ValueError(f"{path}: {flat.size} values is not a multiple of {N_ROWS}")
    raw = flat.reshape(N_ROWS, -1)
    labels = raw[N_FEATURES:]
    if not np.isin(labels, (1.0, 2.0, 3.0)).all():
        raise ValueError(f"{path}: label rows contain values other than 1, 2, 3")
    return raw


def mid_price(raw: np.ndarray) -> np.ndarray:
    """Mid-price from best ask (row 1) and best bid (row 3)."""
    return (raw[0] + raw[2]) / 2.0


def stock_boundaries(mid: np.ndarray, threshold: float = STOCK_JUMP_THRESHOLD) -> np.ndarray:
    """
    Start index of each stock segment, derived from mid-price jumps.

    Raises if the file does not split into exactly N_STOCKS segments.
    """
    rel = np.abs(np.diff(mid)) / mid[:-1]
    starts = np.concatenate([[0], np.where(rel > threshold)[0] + 1])
    if len(starts) != N_STOCKS:
        raise ValueError(f"expected {N_STOCKS} stock segments, found {len(starts)} (starts={starts.tolist()})")
    return starts


def stock_ids(n: int, starts: np.ndarray) -> np.ndarray:
    """Stock index 0..4 for each of n rows, given segment starts."""
    ids = np.zeros(n, dtype=np.int64)
    for s in starts[1:]:
        ids[s:] += 1
    return ids


def to_frame(raw: np.ndarray, meta: dict, starts: np.ndarray | None = None) -> pd.DataFrame:
    """
    Tidy frame: one row per snapshot, 144 features, 5 labels (class indices),
    and metadata columns file, kind, fold, day, stock, row, row_in_stock.

    `starts`: stock segment starts found elsewhere (from the DecPre version of
    the same file, for z-score data, whose prices cannot be compared in
    relative terms). By default they are found from this file's mid-prices.
    """
    T = raw.shape[1]
    df = pd.DataFrame(raw[:N_FEATURES].T, columns=feature_cols())
    raw_labels = raw[N_FEATURES:].T.astype(np.int64)
    lut = np.zeros(4, dtype=np.int64)
    for k, v in RAW_LABEL_TO_CLASS.items():
        lut[k] = v
    for i, h in enumerate(HORIZONS):
        df[label_col(h)] = lut[raw_labels[:, i]]

    if starts is None:
        starts = stock_boundaries(mid_price(raw))
    starts = np.asarray(starts, dtype=np.int64)
    if len(starts) != N_STOCKS or starts[0] != 0 or (np.diff(starts) <= 0).any() or starts[-1] >= T:
        raise ValueError(f"invalid stock starts {starts.tolist()} for {T} rows")
    stock = stock_ids(T, starts)
    row = np.arange(T, dtype=np.int64)
    df["file"] = meta["file"]
    df["kind"] = meta["kind"]
    df["fold"] = meta["fold"]
    df["day"] = -1 if meta["day"] is None else meta["day"]
    df["stock"] = stock
    df["row"] = row
    df["row_in_stock"] = row - starts[stock]
    return df


def zscore_stats(raws: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean and SD (dividing by N) of each of the 144 features over all
    snapshots of the given files, all stocks pooled: the statistics the
    published FI-2010 z-score files use (Ntakaris et al., Eq. 5; which data
    they cover is checked in tests/test_fi2010.py).
    """
    x = np.hstack([r[:N_FEATURES] for r in raws])
    return x.mean(axis=1), x.std(axis=1)


def apply_zscore(raw: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """
    Copy of `raw` with the 144 features z-scored with the given statistics;
    labels unchanged. Features with SD 0 become 0, as in the published files.
    """
    out = raw.copy()
    safe = np.where(sd == 0, 1.0, sd)
    out[:N_FEATURES] = (raw[:N_FEATURES] - mean[:, None]) / safe[:, None]
    out[:N_FEATURES][sd == 0] = 0.0
    return out


def split_gap(max_T: int, max_horizon: int = max(HORIZONS)) -> int:
    """Rows dropped between train and val: at least T-1 plus the label horizon."""
    return max_T - 1 + max_horizon


def assign_splits(df: pd.DataFrame, val_frac: float, gap: int) -> pd.Series:
    """
    Split labels for every row.

    Test files -> "test". In training files, for each stock separately, the
    last `val_frac` of the stock's rows -> "val", the `gap` rows just before
    them -> "gap" (never used), the rest -> "train". The training file holds
    days 1..N back to back per stock, so with N=7 and val_frac=0.2 the
    validation block approximates the last 1.4 days of each stock.
    """
    split = pd.Series("test", index=df.index, dtype=object)
    train_mask = df["kind"] == "train"
    for (_, _), g in df[train_mask].groupby(["file", "stock"], sort=False):
        n = len(g)
        n_val = int(np.floor(n * val_frac))
        val_start = n - n_val
        gap_start = max(0, val_start - gap)
        pos = g["row_in_stock"].to_numpy()
        labels = np.where(pos >= val_start, "val", np.where(pos >= gap_start, "gap", "train"))
        split.loc[g.index] = labels
    return split


def window_starts(segment_keys: np.ndarray, rows: np.ndarray, T: int) -> np.ndarray:
    """
    Start positions of all length-T windows that stay inside one segment.

    `segment_keys` identifies the segment of each row (e.g. file/stock/split),
    `rows` is the row number within the file. Rows must be sorted so that
    each segment is contiguous; a window is valid only if all T rows share a
    key and the row numbers are consecutive (no gaps).
    """
    n = len(rows)
    if n < T:
        return np.zeros(0, dtype=np.int64)
    same_key = segment_keys[:-1] == segment_keys[1:]
    consecutive = np.diff(rows) == 1
    ok_step = (same_key & consecutive).astype(np.int64)          # step i -> i+1 is inside a segment
    # A window starting at i is valid iff steps i .. i+T-2 are all ok.
    if T == 1:
        return np.arange(n, dtype=np.int64)
    csum = np.concatenate([[0], np.cumsum(ok_step)])
    i = np.arange(n - T + 1)
    valid = (csum[i + T - 1] - csum[i]) == T - 1
    return i[valid].astype(np.int64)
