"""Data loading shared by the classical models."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src import fi2010

KEYS = ["file", "stock", "row"]


def store_path(cfg: dict) -> str:
    return os.path.join(cfg["data"]["processed_dir"], "fi2010")


def spark_splits(cfg: dict, spark, label: str):
    """Train and test Spark DataFrames with the 144 features, one label and row keys."""
    from pyspark.sql import functions as F

    sdf = spark.read.parquet(store_path(cfg)).select(fi2010.feature_cols() + [label] + KEYS + ["split"])
    # Sorting fixes the row order, so partition contents are identical between runs.
    train = sdf.filter(F.col("split") == "train").drop("split").orderBy(*KEYS)
    test = sdf.filter(F.col("split") == "test").drop("split").orderBy(*KEYS)
    return train, test


def to_sorted_pandas(sdf) -> pd.DataFrame:
    """Spark -> pandas with an explicit row order (Spark's collect order is not guaranteed)."""
    return sdf.toPandas().sort_values(KEYS, kind="stable").reset_index(drop=True)


def class_weights(y: np.ndarray, n_classes: int = 3) -> dict[int, float]:
    """Inverse-frequency class weights from training labels."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return {c: len(y) / (n_classes * counts[c]) for c in range(n_classes)}


def add_weight_column(train, label: str, weights: dict[int, float]):
    from pyspark.sql import functions as F

    expr = F.when(F.col(label) == 0, weights[0]).when(F.col(label) == 1, weights[1]).otherwise(weights[2])
    return train.withColumn("weight", expr)


def spark_label_array(sdf, label: str) -> np.ndarray:
    return np.array([r[0] for r in sdf.select(label).collect()], dtype=np.int64)
