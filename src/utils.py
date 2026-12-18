import os
import shutil
import tempfile

import yaml

# Spark's scratch space (shuffle and spill files) lives here, inside the
# gitignored data/ folder, not in the system temp folder. Each Spark session
# gets its own subfolder, which stop_spark() deletes.
SPARK_LOCAL_DIR = "data/tmp/spark"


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
    base = os.path.abspath(cfg["spark"].get("local_dir", SPARK_LOCAL_DIR))
    os.makedirs(base, exist_ok=True)
    local_dir = tempfile.mkdtemp(prefix=f"session-{os.getpid()}-", dir=base)
    # Python workers (e.g. XGBoost's) and the JVM also put temp files here.
    os.environ["TMPDIR"] = local_dir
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
        .config("spark.local.dir", local_dir)
        .config("spark.driver.extraJavaOptions", f"-Djava.io.tmpdir={local_dir}")
    )
    for k, v in (extra_conf or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    spark._lob_local_dir = local_dir
    return spark


def stop_spark(spark) -> None:
    """Stop the session and delete its scratch folder."""
    local_dir = getattr(spark, "_lob_local_dir", None)
    try:
        spark.stop()
    finally:
        if local_dir:
            shutil.rmtree(local_dir, ignore_errors=True)
