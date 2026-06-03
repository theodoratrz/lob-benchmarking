"""
pipeline/features.py

Computes microstructure features from the normalised LOB snapshots
and writes the final feature store to data/features/.

Features computed:
  - Mid price and spread
  - Price and volume imbalances at each level
  - Bid/ask queue depth ratios
  - Rolling price momentum (short window)
  - Accumulated order flow imbalance (OFI)

The output Parquet is the input to both classical and deep models.
"""

import os
import yaml
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_spark(cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"] + "-features")
        .master(cfg["spark"]["master"])
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def add_microstructure_features(sdf, n_levels: int = 10):
    """
    Add derived microstructure features to the LOB DataFrame.
    All features are computed from the 40 raw LOB columns.
    """
    # ── Mid price and spread ──────────────────────────────────────────────
    sdf = sdf.withColumn("mid_price", (F.col("ask_price_1") + F.col("bid_price_1")) / 2)
    sdf = sdf.withColumn("spread", F.col("ask_price_1") - F.col("bid_price_1"))

    # ── Price imbalance at best quote ─────────────────────────────────────
    # (ask_price_1 - bid_price_1) / (ask_price_1 + bid_price_1)
    sdf = sdf.withColumn(
        "price_imbalance_1",
        (F.col("ask_price_1") - F.col("bid_price_1")) /
        (F.col("ask_price_1") + F.col("bid_price_1") + 1e-8)
    )

    # ── Volume imbalance at each level ────────────────────────────────────
    for level in range(1, n_levels + 1):
        bid_v = F.col(f"bid_vol_{level}")
        ask_v = F.col(f"ask_vol_{level}")
        sdf = sdf.withColumn(
            f"vol_imbalance_{level}",
            (bid_v - ask_v) / (bid_v + ask_v + 1e-8)
        )

    # ── Aggregate volume imbalance across all levels ──────────────────────
    total_bid = sum(F.col(f"bid_vol_{l}") for l in range(1, n_levels + 1))
    total_ask = sum(F.col(f"ask_vol_{l}") for l in range(1, n_levels + 1))
    sdf = sdf.withColumn(
        "aggregate_vol_imbalance",
        (total_bid - total_ask) / (total_bid + total_ask + 1e-8)
    )

    # ── Bid/ask depth (total volume on each side) ─────────────────────────
    sdf = sdf.withColumn("bid_depth", total_bid)
    sdf = sdf.withColumn("ask_depth", total_ask)
    sdf = sdf.withColumn("depth_ratio", total_bid / (total_ask + 1e-8))

    # ── Rolling mid-price momentum ────────────────────────────────────────
    # Lag the mid price within (stock_id, day) ordered by timestep
    w_lag = (
        Window
        .partitionBy("stock_id", "day")
        .orderBy("timestep")
    )
    sdf = sdf.withColumn("mid_price_lag1", F.lag("mid_price", 1).over(w_lag))
    sdf = sdf.withColumn("mid_price_lag5", F.lag("mid_price", 5).over(w_lag))

    sdf = sdf.withColumn(
        "momentum_1",
        F.col("mid_price") - F.col("mid_price_lag1")
    )
    sdf = sdf.withColumn(
        "momentum_5",
        F.col("mid_price") - F.col("mid_price_lag5")
    )

    # Fill nulls from lag operations with 0
    sdf = sdf.fillna(0.0, subset=["mid_price_lag1", "mid_price_lag5",
                                   "momentum_1", "momentum_5"])

    # Drop intermediate lag columns
    sdf = sdf.drop("mid_price_lag1", "mid_price_lag5")

    return sdf


def engineer_features(cfg: dict, spark: SparkSession) -> None:
    in_dir = os.path.join(cfg["data"]["processed_dir"], "normalised")
    out_dir = cfg["data"]["features_dir"]
    n_levels = cfg["data"]["n_levels"]

    print(f"Reading normalised data from {in_dir}...")
    sdf = spark.read.parquet(in_dir)

    print("Computing microstructure features...")
    sdf = add_microstructure_features(sdf, n_levels=n_levels)

    print(f"Writing feature store to {out_dir}...")
    (
        sdf.write
        .mode("overwrite")
        .partitionBy("stock_id", "split")
        .parquet(out_dir)
    )

    # Summary
    n_rows = sdf.count()
    n_cols = len(sdf.columns)
    print(f"\nFeature store: {n_rows:,} rows × {n_cols} columns")
    print("Feature engineering complete.")


if __name__ == "__main__":
    cfg = load_config()
    spark = build_spark(cfg)
    engineer_features(cfg, spark)
    spark.stop()
