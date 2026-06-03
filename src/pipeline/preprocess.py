"""
pipeline/preprocess.py

Reads the raw Parquet, applies normalisation per stock per day,
and writes the processed dataset ready for feature engineering
and model training.

Normalisation strategies:
  zscore  — zero mean, unit variance (default, matches FI-2010 paper)
  minmax  — scale to [0, 1]
  decimal — divide by power of 10
"""

import os
import yaml
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, MinMaxScaler
from pyspark.ml import Pipeline


def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_spark(cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"] + "-preprocess")
        .master(cfg["spark"]["master"])
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def get_feature_cols(n_features: int) -> list[str]:
    return [
        f"{side}_{t}_{level}"
        for level in range(1, n_features // 4 + 1)
        for side in ["bid", "ask"]
        for t in ["price", "vol"]
    ]


def label_cols() -> list[str]:
    return ["label_k1", "label_k3", "label_k5", "label_k10"]


def zscore_normalise(sdf, feature_cols: list[str]):
    """
    Z-score normalise each feature column independently,
    computing mean/std per (stock_id, day) window to avoid
    look-ahead bias (each day is normalised in isolation).
    """
    w = Window.partitionBy("stock_id", "day")

    for col in feature_cols:
        mean_col = F.mean(col).over(w)
        std_col = F.stddev(col).over(w)
        sdf = sdf.withColumn(
            col,
            F.when(std_col > 0, (F.col(col) - mean_col) / std_col).otherwise(0.0)
        )
    return sdf


def assign_split(sdf, train_days, val_days, test_days):
    """Tag each row with its train/val/test split based on day."""
    sdf = sdf.withColumn(
        "split",
        F.when(F.col("day").isin(train_days), "train")
         .when(F.col("day").isin(val_days), "val")
         .when(F.col("day").isin(test_days), "test")
         .otherwise("unknown")
    )
    return sdf


def preprocess(cfg: dict, spark: SparkSession) -> None:
    in_dir = os.path.join(cfg["data"]["processed_dir"], "raw")
    out_dir = os.path.join(cfg["data"]["processed_dir"], "normalised")
    n_features = cfg["data"]["n_features"]
    method = cfg["normalization"]["method"]

    print(f"Reading from {in_dir}...")
    sdf = spark.read.parquet(in_dir)

    feature_cols = get_feature_cols(n_features)

    print(f"Applying {method} normalisation per (stock_id, day)...")
    if method == "zscore":
        sdf = zscore_normalise(sdf, feature_cols)
    elif method == "minmax":
        # MinMax also per (stock_id, day) to avoid look-ahead
        w = Window.partitionBy("stock_id", "day")
        for col in feature_cols:
            min_col = F.min(col).over(w)
            max_col = F.max(col).over(w)
            sdf = sdf.withColumn(
                col,
                F.when(
                    max_col - min_col > 0,
                    (F.col(col) - min_col) / (max_col - min_col)
                ).otherwise(0.0)
            )
    else:
        raise ValueError(f"Unknown normalisation method: {method}")

    print("Assigning train/val/test splits...")
    sdf = assign_split(
        sdf,
        train_days=cfg["data"]["train_days"],
        val_days=cfg["data"]["val_days"],
        test_days=cfg["data"]["test_days"],
    )

    print(f"Writing to {out_dir}...")
    (
        sdf.write
        .mode("overwrite")
        .partitionBy("stock_id", "split")
        .parquet(out_dir)
    )

    # Print class distribution summary
    print("\nClass distribution (label_k1):")
    (
        sdf.groupBy("split", "label_k1")
        .count()
        .orderBy("split", "label_k1")
        .show()
    )

    print("Preprocessing complete.")


if __name__ == "__main__":
    cfg = load_config()
    spark = build_spark(cfg)
    preprocess(cfg, spark)
    spark.stop()
