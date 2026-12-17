import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import fi2010  # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")


def make_raw(seg_sizes=(30, 40, 50, 60, 70), levels=(0.26, 0.13, 0.17, 0.125, 0.35), seed=0):
    """
    Synthetic FI-2010-shaped array (149, T): five stock segments at distinct
    price levels, small within-stock moves, ask > bid, labels in {1, 2, 3}.
    """
    rng = np.random.default_rng(seed)
    T = sum(seg_sizes)
    raw = np.zeros((fi2010.N_ROWS, T))
    mid = np.concatenate([lvl * (1 + 1e-4 * rng.standard_normal(n).cumsum())
                          for lvl, n in zip(levels, seg_sizes)])
    for level in range(fi2010.N_LEVELS):
        r = 4 * level
        raw[r] = mid + 0.0005 * (level + 1)        # ask price
        raw[r + 1] = rng.uniform(0.001, 0.01, T)   # ask volume
        raw[r + 2] = mid - 0.0005 * (level + 1)    # bid price
        raw[r + 3] = rng.uniform(0.001, 0.01, T)   # bid volume
    raw[fi2010.N_LOB:fi2010.N_FEATURES] = rng.standard_normal((fi2010.N_ENGINEERED, T))
    raw[fi2010.N_FEATURES:] = rng.integers(1, 4, size=(5, T))
    return raw


@pytest.fixture
def raw():
    return make_raw()


def real_file(name):
    path = os.path.join(RAW_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not present (run fetch_data.sh)")
    return path
