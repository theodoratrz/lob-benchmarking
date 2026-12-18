import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_spark(cfg: dict, extra_conf: dict | None = None):
    """
    Local Spark session with a fixed thread count and partitioning, so that
    the partition layout (and hence floating-point summation order) does not
    depend on the machine's core count.
    """
    from pyspark.sql import SparkSession

    threads = cfg["runtime"]["threads"]
    builder = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"])
        .master(f"local[{threads}]")
        .config("spark.executor.memory", cfg["spark"]["executor_memory"])
        .config("spark.driver.memory", cfg["spark"]["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(threads))
        .config("spark.default.parallelism", str(threads))
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.ui.enabled", "false")
    )
    for k, v in (extra_conf or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
