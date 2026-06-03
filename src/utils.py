import yaml
from pyspark.sql import SparkSession


def load_config(path: str = "configs/pipeline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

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

def all_feature_cols(n_levels: int = 10, n_engineered: int = 104) -> list[str]:
    """All 144 feature columns: the 40 raw LOB columns followed by the 104 engineered features."""
    return lob_cols(n_levels) + engineered_cols(n_engineered)