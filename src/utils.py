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
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
