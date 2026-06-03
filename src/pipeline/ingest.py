"""
pipeline/ingest.py

Loads raw FI-2010 .npy files into Spark DataFrames and writes them
to Parquet. The FI-2010 format stores each day as a (features, samples)
numpy array where rows are features (40 LOB + 5 label horizons = 45)
and columns are time steps.
"""

import os
import glob
import yaml
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, FloatType, IntegerType, StringType
)


def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_spark(cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"])
        .master(cfg["spark"]["master"])
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def build_schema(n_features: int) -> StructType:
    """Build Spark schema: 40 LOB feature columns + label columns + metadata."""
    fields = []

    # LOB feature columns: bid_price_1 .. ask_vol_10
    sides = ["bid", "ask"]
    types = ["price", "vol"]
    for level in range(1, n_features // 4 + 1):
        for side in sides:
            for t in types:
                fields.append(StructField(f"{side}_{t}_{level}", FloatType(), False))

    # Label columns for each horizon
    for k in [1, 3, 5, 10]:
        fields.append(StructField(f"label_k{k}", IntegerType(), False))

    # Metadata
    fields.append(StructField("stock_id", IntegerType(), False))
    fields.append(StructField("day", IntegerType(), False))
    fields.append(StructField("timestep", IntegerType(), False))

    return StructType(fields)


def npy_to_pandas(filepath: str, stock_id: int, day: int, n_features: int) -> pd.DataFrame:
    """
    Load a single FI-2010 .npy file into a pandas DataFrame.

    FI-2010 layout: shape (45, T)
      rows 0..39  — 40 LOB features (10 levels × bid/ask × price/vol)
      rows 40..44 — labels for k=1,3,5,10 and one extra horizon
    """
    raw = np.load(filepath)  # shape (45, T)

    features = raw[:n_features, :].T        # (T, 40)
    labels_raw = raw[n_features:, :].T      # (T, 5)

    # FI-2010 labels are 1/2/3 — remap to 0/1/2 (down/stationary/up)
    labels = (labels_raw[:, [0, 1, 2, 4]] - 1).astype(int)  # k=1,3,5,10

    n_samples = features.shape[0]

    # Build column names
    sides = ["bid", "ask"]
    types = ["price", "vol"]
    feature_cols = [
        f"{side}_{t}_{level}"
        for level in range(1, n_features // 4 + 1)
        for side in sides
        for t in types
    ]

    df = pd.DataFrame(features, columns=feature_cols)
    df["label_k1"] = labels[:, 0]
    df["label_k3"] = labels[:, 1]
    df["label_k5"] = labels[:, 2]
    df["label_k10"] = labels[:, 3]
    df["stock_id"] = stock_id
    df["day"] = day
    df["timestep"] = np.arange(n_samples)

    return df


def ingest(cfg: dict, spark: SparkSession) -> None:
    """
    Walk data/raw/, load all .npy files, and write a single
    partitioned Parquet dataset to data/processed/raw/.
    """
    raw_dir = cfg["data"]["raw_dir"]
    out_dir = os.path.join(cfg["data"]["processed_dir"], "raw")
    n_features = cfg["data"]["n_features"]

    npy_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.npy"), recursive=True))
    if not npy_files:
        raise FileNotFoundError(
            f"No .npy files found under {raw_dir}. "
            "Please download FI-2010 and place files there."
        )

    print(f"Found {len(npy_files)} .npy files — ingesting...")

    all_dfs = []
    for path in npy_files:
        # Expected filename pattern: Train_Dst_NoAuction_ZScore_CF_{stock}_{day}.npy
        # or similar — we extract stock/day from position in sorted list
        parts = os.path.splitext(os.path.basename(path))[0].split("_")
        try:
            stock_id = int(parts[-2])
            day = int(parts[-1])
        except (ValueError, IndexError):
            # Fall back to index-based IDs if filename doesn't match pattern
            idx = npy_files.index(path)
            stock_id = idx // 10
            day = idx % 10 + 1

        pdf = npy_to_pandas(path, stock_id=stock_id, day=day, n_features=n_features)
        all_dfs.append(pdf)
        print(f"  Loaded {path} — {len(pdf):,} rows")

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"Total rows: {len(combined):,}")

    sdf = spark.createDataFrame(combined)
    (
        sdf.write
        .mode("overwrite")
        .partitionBy("stock_id", "day")
        .parquet(out_dir)
    )
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    cfg = load_config()
    spark = build_spark(cfg)
    ingest(cfg, spark)
    spark.stop()
