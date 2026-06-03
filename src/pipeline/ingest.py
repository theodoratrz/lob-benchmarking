"""
pipeline/ingest.py

Loads raw FI-2010 .txt files into Spark DataFrames and writes them
to Parquet under data/processed/raw/.

FI-2010 file format:
  - Shape: (149, T) — rows are features/labels, columns are timesteps
  - Rows 0–39:    40 raw LOB features (10 levels × bid/ask × price/vol)
  - Rows 40–143: 104 engineered microstructure features (pre-computed)
  - Rows 144–148: 5 label columns for horizons k=1,3,5,10 (+ one extra)
  - Label values: 1 (down), 2 (stationary), 3 (up) → remapped to 0, 1, 2

Filename convention: {Split}_Dst_NoAuction_{Norm}_CF_{stock_id}.txt
  e.g. Train_Dst_NoAuction_DecPre_CF_7.txt → stock_id=7, split=train
"""

import os
import glob
import yaml
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Spark ─────────────────────────────────────────────────────────────────────

def build_spark(cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"])
        .master(cfg["spark"]["master"])
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory",   cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ── Column names ──────────────────────────────────────────────────────────────

def lob_feature_cols(n_levels: int = 10) -> list[str]:
    """
    Names for the 40 raw LOB columns (rows 0–39).
    Order matches FI-2010: for each level, bid_price, ask_price, bid_vol, ask_vol.
    """
    cols = []
    for level in range(1, n_levels + 1):
        cols += [
            f"bid_price_{level}",
            f"ask_price_{level}",
            f"bid_vol_{level}",
            f"ask_vol_{level}",
        ]
    return cols  # length 40


def engineered_feature_cols(n_engineered: int = 104) -> list[str]:
    """
    Generic names for the 104 pre-computed microstructure features (rows 40–143).
    FI-2010 doesn't document these individually, so we name them feat_0..feat_103.
    """
    return [f"feat_{i}" for i in range(n_engineered)]


def label_col_names() -> list[str]:
    """
    Names for the 5 label rows (rows 144–148).
    We keep k=1,3,5,10 and drop the 5th (undocumented extra horizon).
    """
    return ["label_k1", "label_k3", "label_k5", "label_k10"]


# ── File parsing ──────────────────────────────────────────────────────────────

def parse_filename(path: str) -> tuple[int, str]:
    """
    Extract stock_id and split from filename.

    Examples:
      Train_Dst_NoAuction_DecPre_CF_7.txt  → (7, "train")
      Test_Dst_NoAuction_DecPre_CF_7.txt   → (7, "test")
    """
    basename = os.path.splitext(os.path.basename(path))[0]  # strip .txt
    parts = basename.split("_")

    # Last part is the stock id
    stock_id = int(parts[-1])

    # First part is the split name
    split_raw = parts[0].lower()  # "train" or "test"
    split = "train" if split_raw == "train" else "test"

    return stock_id, split


def txt_to_pandas(filepath: str) -> pd.DataFrame:
    """
    Load a single FI-2010 .txt file and return a tidy pandas DataFrame.

    Steps:
      1. Load the (149, T) matrix with np.loadtxt
      2. Transpose to (T, 149) so each row is one timestep
      3. Split into features (cols 0–143) and labels (cols 144–148)
      4. Remap labels from {1,2,3} to {0,1,2}  (down / stationary / up)
      5. Attach stock_id, split, and timestep index columns
    """
    # Step 1 — load raw matrix, shape (149, T)
    raw = np.loadtxt(filepath)

    # Step 2 — transpose to (T, 149): each row = one LOB snapshot
    data = raw.T

    n_lob        = 40   # raw LOB features
    n_engineered = 104  # pre-computed microstructure features
    n_features   = n_lob + n_engineered  # 144 total feature rows

    # Step 3 — split features and labels
    features = data[:, :n_features]          # (T, 144)
    labels   = data[:, n_features:n_features + 4]  # (T, 4) — k=1,3,5,10 only

    # Step 4 — remap labels: 1→0 (down), 2→1 (stationary), 3→2 (up)
    labels = (labels - 1).astype(int)

    # Step 5 — build column names
    all_feature_cols = lob_feature_cols(n_levels=10) + engineered_feature_cols(104)

    # Assemble DataFrame
    df = pd.DataFrame(features, columns=all_feature_cols)
    df["label_k1"]  = labels[:, 0]
    df["label_k3"]  = labels[:, 1]
    df["label_k5"]  = labels[:, 2]
    df["label_k10"] = labels[:, 3]

    # Attach metadata
    stock_id, split = parse_filename(filepath)
    df["stock_id"] = stock_id
    df["split"]    = split
    df["timestep"] = np.arange(len(df))

    return df


# ── Main ingestion ────────────────────────────────────────────────────────────

def ingest(cfg: dict, spark: SparkSession) -> None:
    """
    Walk data/raw/, load all .txt files, and write a single
    Parquet dataset partitioned by (stock_id, split) to data/processed/raw/.
    """
    raw_dir = cfg["data"]["raw_dir"]
    out_dir = os.path.join(cfg["data"]["processed_dir"], "raw")

    # Find all .txt files recursively
    txt_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.txt"), recursive=True))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found under '{raw_dir}'.\n"
            "Run: bash setup_data.sh"
        )

    print(f"Found {len(txt_files)} files — ingesting...\n")

    all_dfs = []
    for path in txt_files:
        df = txt_to_pandas(path)
        print(f"  {os.path.basename(path):50s}  {len(df):>7,} rows  "
              f"stock={df['stock_id'].iloc[0]}  split={df['split'].iloc[0]}")
        all_dfs.append(df)

    # Concatenate all files into one pandas DataFrame, then hand to Spark
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal rows : {len(combined):,}")
    print(f"Total cols : {len(combined.columns)}")

    # Convert to Spark DataFrame and write partitioned Parquet
    sdf = spark.createDataFrame(combined)
    (
        sdf.write
        .mode("overwrite")
        .partitionBy("stock_id", "split")
        .parquet(out_dir)
    )

    print(f"\nWritten to {out_dir}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg   = load_config()
    spark = build_spark(cfg)
    ingest(cfg, spark)
    spark.stop()