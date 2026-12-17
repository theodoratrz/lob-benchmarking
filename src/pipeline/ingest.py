"""
pipeline/ingest.py

Raw FI-2010 .txt files -> one Parquet feature store, partitioned by split.

Steps:
  1. Parse each configured file into a tidy frame (src/fi2010.py): 144 named
     features, 5 labels mapped to class indices (0=down, 1=stationary, 2=up),
     and file/stock/row metadata. Stock boundaries come from the data.
  2. Assign splits: test files -> test; in the training file, per stock,
     train | gap | val (last 20% of the stock's rows).
  3. Quality checks with Spark (no nulls, expected row counts, label range).
  4. Write Parquet to <processed_dir>/fi2010, partitioned by split, and
     <processed_dir>/fi2010_manifest.json with input checksums and row counts.

Usage:
    python -m src.pipeline.ingest [--config configs/pipeline.yaml]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src import fi2010
from src.utils import build_spark, load_config


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frame(cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    raw_dir = cfg["data"]["raw_dir"]
    frames, inputs = [], []
    for name in cfg["data"]["files"]:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run: bash fetch_data.sh <path to downloaded zip>")
        meta = fi2010.parse_filename(path)
        df = fi2010.to_frame(fi2010.read_raw(path), meta)
        inputs.append({"file": name, "sha256": sha256(path), "rows": len(df),
                       "stock_rows": df.groupby("stock").size().tolist()})
        print(f"  {name:42s} {len(df):>8,} rows  stocks={inputs[-1]['stock_rows']}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    split_cfg = cfg["split"]
    gap = fi2010.split_gap(split_cfg["max_T"])
    df["split"] = fi2010.assign_splits(df, val_frac=split_cfg["val_frac"], gap=gap)
    return df, inputs


def quality_checks(sdf, expected_rows: int) -> dict:
    n = sdf.count()
    if n != expected_rows:
        raise ValueError(f"row count {n} != expected {expected_rows}")
    cols = fi2010.feature_cols() + fi2010.label_cols()
    nulls = sdf.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first().asDict()
    bad = {k: v for k, v in nulls.items() if v}
    if bad:
        raise ValueError(f"null values in columns: {bad}")
    for c in fi2010.label_cols():
        lo, hi = sdf.agg(F.min(c), F.max(c)).first()
        if lo < 0 or hi > 2:
            raise ValueError(f"{c} outside 0..2: [{lo}, {hi}]")
    counts = {r["split"]: r["count"] for r in sdf.groupBy("split").count().collect()}
    return {"rows": n, "split_rows": dict(sorted(counts.items()))}


def ingest(cfg: dict, spark: SparkSession) -> dict:
    out_dir = os.path.join(cfg["data"]["processed_dir"], "fi2010")
    print("Reading raw files...")
    df, inputs = build_frame(cfg)

    sdf = spark.createDataFrame(df)
    print("Running quality checks...")
    summary = quality_checks(sdf, expected_rows=len(df))

    print(f"Writing {out_dir} ...")
    sdf.write.mode("overwrite").partitionBy("split").parquet(out_dir)

    manifest = {
        "inputs": inputs,
        "split": {**cfg["split"], "gap": fi2010.split_gap(cfg["split"]["max_T"])},
        "label_mapping": {str(k): fi2010.CLASS_NAMES[v] for k, v in fi2010.RAW_LABEL_TO_CLASS.items()},
        "horizons_events": list(fi2010.HORIZONS),
        **summary,
    }
    with open(out_dir + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: manifest[k] for k in ("rows", "split_rows")}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    spark = build_spark(cfg)
    try:
        ingest(cfg, spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
