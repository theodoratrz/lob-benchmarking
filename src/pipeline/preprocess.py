"""
pipeline/preprocess.py

Reads the raw ingested Parquet and prepares two feature stores:

  1. data/processed/classical/
       Flat (T, 144) feature matrix — all 40 LOB + 104 engineered features.
       Used by Spark MLlib classical models.

  2. data/processed/deep/
       LOB-only (T, 40) features — raw bid/ask prices and volumes.
       Deep models (DeepLOB, CNN-LSTM, Transformer) build their own
       sequence tensors from this in the PyTorch Dataset class.

The FI-2010 data arrives pre-normalised (DecPre = Decimal Precision),
so no normalisation is applied here. We do however verify data quality
and print class distribution so we know what we're working with.
"""

import os
import yaml
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ── Config & Spark ────────────────────────────────────────────────────────────

def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_spark(cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"] + "-preprocess")
        .master(cfg["spark"]["master"])
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory",   cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ── Column name helpers ───────────────────────────────────────────────────────

def lob_cols(n_levels: int = 10) -> list[str]:
    """The 40 raw LOB columns produced by ingest.py."""
    cols = []
    for level in range(1, n_levels + 1):
        cols += [
            f"bid_price_{level}",
            f"ask_price_{level}",
            f"bid_vol_{level}",
            f"ask_vol_{level}",
        ]
    return cols


def engineered_cols(n: int = 104) -> list[str]:
    """The 104 pre-computed microstructure feature columns."""
    return [f"feat_{i}" for i in range(n)]


def label_cols() -> list[str]:
    return ["label_k1", "label_k3", "label_k5", "label_k10"]


def meta_cols() -> list[str]:
    return ["stock_id", "split", "timestep"]


# ── Quality checks ────────────────────────────────────────────────────────────

def check_nulls(sdf, feature_cols: list[str]) -> None:
    """Raise if any feature column contains nulls."""
    null_counts = sdf.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in feature_cols
    ]).collect()[0].asDict()

    bad = {k: v for k, v in null_counts.items() if v > 0}
    if bad:
        raise ValueError(f"Null values found in columns: {bad}")
    print("  Null check passed — no nulls in feature columns.")


def print_class_distribution(sdf) -> None:
    """Print label class balance per split for k=1 (proxy for all horizons)."""
    print("\n  Class distribution (label_k1):")
    (
        sdf.groupBy("split", "label_k1")
        .count()
        .orderBy("split", "label_k1")
        .show()
    )


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(cfg: dict, spark: SparkSession) -> None:
    in_dir           = os.path.join(cfg["data"]["processed_dir"], "raw")
    out_classical    = os.path.join(cfg["data"]["processed_dir"], "classical")
    out_deep         = os.path.join(cfg["data"]["processed_dir"], "deep")

    n_levels     = cfg["data"]["n_levels"]      # 10
    n_engineered = 104

    all_feature_cols = lob_cols(n_levels) + engineered_cols(n_engineered)  # 144
    lob_only_cols    = lob_cols(n_levels)                                   # 40

    print(f"Reading ingested data from {in_dir}...")
    sdf = spark.read.parquet(in_dir)

    total = sdf.count()
    print(f"  Total rows: {total:,}")
    print(f"  Columns:    {len(sdf.columns)}")

    # ── Quality checks ────────────────────────────────────────────────────────
    print("\nRunning quality checks...")
    check_nulls(sdf, all_feature_cols + label_cols())
    print_class_distribution(sdf)

    # ── Write classical feature store (all 144 features) ─────────────────────
    print(f"\nWriting classical feature store to {out_classical}...")
    classical_cols = all_feature_cols + label_cols() + meta_cols()
    (
        sdf.select(classical_cols)
        .write
        .mode("overwrite")
        .partitionBy("stock_id", "split")
        .parquet(out_classical)
    )

    # ── Write deep feature store (40 raw LOB features only) ──────────────────
    print(f"Writing deep feature store to {out_deep}...")
    deep_cols = lob_only_cols + label_cols() + meta_cols()
    (
        sdf.select(deep_cols)
        .write
        .mode("overwrite")
        .partitionBy("stock_id", "split")
        .parquet(out_deep)
    )

    print("\nPreprocessing complete.")
    print(f"  Classical store : {len(all_feature_cols)} features  →  {out_classical}")
    print(f"  Deep store      : {len(lob_only_cols)} features   →  {out_deep}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg   = load_config()
    spark = build_spark(cfg)
    preprocess(cfg, spark)
    spark.stop()