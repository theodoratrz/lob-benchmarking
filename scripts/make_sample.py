"""
Build the small real-data sample in tests/data/fi2010_sample/ from data/raw/.

For each of the four FI-2010 files used, keep the first N snapshots of each
of the five stocks (N=300 for the training file, N=100 for each test file),
in the original 149-row text format, gzipped. The sample is redistributed
under CC BY 4.0; see tests/data/fi2010_sample/README.md.

    uv run python scripts/make_sample.py
"""
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import fi2010  # noqa: E402

RAW = "data/raw"
OUT = "tests/data/fi2010_sample"
PER_STOCK = {"train": 300, "test": 100}
FILES = ["Train_Dst_NoAuction_DecPre_CF_7.txt", "Test_Dst_NoAuction_DecPre_CF_7.txt",
         "Test_Dst_NoAuction_DecPre_CF_8.txt", "Test_Dst_NoAuction_DecPre_CF_9.txt"]

os.makedirs(OUT, exist_ok=True)
for name in FILES:
    raw = fi2010.read_raw(os.path.join(RAW, name))
    starts = fi2010.stock_boundaries(fi2010.mid_price(raw))
    n = PER_STOCK[fi2010.parse_filename(name)["kind"]]
    cols = np.concatenate([np.arange(s, s + n) for s in starts])
    # Same number format as the original files, so values are copied exactly.
    with gzip.GzipFile(os.path.join(OUT, name + ".gz"), "wb", mtime=0) as f:
        np.savetxt(f, raw[:, cols], fmt="%.7e")
    print(f"{name}: {len(cols)} snapshots")
