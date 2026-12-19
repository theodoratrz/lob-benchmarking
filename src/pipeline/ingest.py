"""
pipeline/ingest.py

Raw FI-2010 .txt files -> one Parquet feature store, partitioned by split.

Steps:
  1. Parse each configured file into a tidy frame (src/fi2010.py): 144 named
     features, 5 labels mapped to class indices (0=down, 1=stationary, 2=up),
     and file/stock/row metadata. Stock boundaries come from the data: from
     the file itself, or (data.stock_boundaries_from: DecPre) from the
     DecPre version of the same file, as for the published z-score files.
     With data.normalisation, the features are z-scored here with statistics
     from the configured files (see normalise()).
  2. Assign splits: test files -> test; in the training file, per stock,
     train | gap | val (last 20% of the stock's rows).
  3. Quality checks with Spark (no nulls, expected row counts, label range).
  4. Write Parquet to <processed_dir>/fi2010, partitioned by split, and
     <processed_dir>/fi2010_manifest.json with input checksums and row counts.

Usage:
    python -m src.pipeline.ingest --config configs/full.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src import fi2010
from src.utils import build_spark, stop_spark, load_config


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boundaries_from_twin(raw_dir: str, name: str, raw, normalisation: str):
    """
    Stock starts of `name`, found on the same file in another normalisation
    (DecPre, where the 5% mid-price jump between stocks is visible). The two
    files must have the same number of rows and identical labels.
    """
    twin = fi2010.with_normalisation(name, normalisation)
    path = os.path.join(raw_dir, twin)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (needed for stock boundaries). Run fetch_data.sh")
    other = fi2010.read_raw(path)
    if other.shape != raw.shape:
        raise ValueError(f"{name} {raw.shape} and {twin} {other.shape} differ in shape")
    if not np.array_equal(other[fi2010.N_FEATURES:], raw[fi2010.N_FEATURES:]):
        raise ValueError(f"{name} and {twin} have different labels")
    return twin, fi2010.stock_boundaries(fi2010.mid_price(other))


def normalise(cfg: dict, raws: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """
    Our own z-score normalisation (config data.normalisation): per feature,
    the mean and SD of every snapshot of `stats_from` (all stocks pooled) are
    applied to every file. Files listed in `check_against` must then match the
    published z-score file to within `check_tolerance`, or ingest stops.
    Returns the normalised arrays and a record for the manifest.
    """
    norm = cfg["data"]["normalisation"]
    if norm.get("method") != "zscore":
        raise ValueError(f"unknown normalisation {norm.get('method')!r}")
    raw_dir = cfg["data"]["raw_dir"]
    for name in norm["stats_from"]:
        if name not in raws:
            raise ValueError(f"stats_from file {name} is not one of data.files")
    mean, sd = fi2010.zscore_stats([raws[n] for n in norm["stats_from"]])
    out = {name: fi2010.apply_zscore(raw, mean, sd) for name, raw in raws.items()}
    checks = []
    tol = float(norm.get("check_tolerance", 0.0))
    for name, published in (norm.get("check_against") or {}).items():
        path = os.path.join(raw_dir, published)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found (normalisation check). Run fetch_data.sh")
        ref = fi2010.read_raw(path)
        if ref.shape != out[name].shape or not np.array_equal(ref[fi2010.N_FEATURES:], out[name][fi2010.N_FEATURES:]):
            raise ValueError(f"{published} does not have the same rows and labels as {name}")
        diff = float(np.abs(ref[:fi2010.N_FEATURES] - out[name][:fi2010.N_FEATURES]).max())
        print(f"  normalisation check: {name} vs {published}: max |difference| {diff:.2e} (tolerance {tol:g})")
        if diff > tol:
            raise ValueError(f"our z-score of {name} differs from {published} by {diff:.3g} > {tol:g}")
        checks.append({"file": name, "published": published, "published_sha256": sha256(path),
                       "max_abs_difference": diff})
    record = {"method": "zscore", "stats_from": list(norm["stats_from"]),
              "stats_rows": int(sum(raws[n].shape[1] for n in norm["stats_from"])),
              "check_tolerance": tol, "checks": checks,
              "mean": mean.tolist(), "sd": sd.tolist()}
    return out, record


def build_frame(cfg: dict) -> tuple[pd.DataFrame, list[dict], dict | None]:
    raw_dir = cfg["data"]["raw_dir"]
    boundaries_from = cfg["data"].get("stock_boundaries_from")
    if boundaries_from and cfg["data"].get("normalisation"):
        raise ValueError("use either data.stock_boundaries_from or data.normalisation, not both")
    raws, records, starts = {}, {}, {}
    for name in cfg["data"]["files"]:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run: bash fetch_data.sh <path to downloaded zip>")
        raw = fi2010.read_raw(path)
        records[name] = {"file": name, "sha256": sha256(path)}
        if boundaries_from:
            twin, starts[name] = boundaries_from_twin(raw_dir, name, raw, boundaries_from)
            records[name]["stock_boundaries_from"] = {"file": twin, "sha256": sha256(os.path.join(raw_dir, twin))}
        else:
            # Found before any normalisation, on the file's own prices.
            starts[name] = fi2010.stock_boundaries(fi2010.mid_price(raw))
        raws[name] = raw

    norm_record = None
    if cfg["data"].get("normalisation"):
        raws, norm_record = normalise(cfg, raws)

    frames, inputs = [], []
    for name, raw in raws.items():
        df = fi2010.to_frame(raw, fi2010.parse_filename(name), starts=starts[name])
        inputs.append({**records[name], "rows": len(df), "stock_rows": df.groupby("stock").size().tolist()})
        print(f"  {name:42s} {len(df):>8,} rows  stocks={inputs[-1]['stock_rows']}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    split_cfg = cfg["split"]
    gap = fi2010.split_gap(split_cfg["max_T"])
    df["split"] = fi2010.assign_splits(df, val_frac=split_cfg["val_frac"], gap=gap)
    return df, inputs, norm_record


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
    df, inputs, norm_record = build_frame(cfg)

    sdf = spark.createDataFrame(df)
    print("Running quality checks...")
    summary = quality_checks(sdf, expected_rows=len(df))

    print(f"Writing {out_dir} ...")
    sdf.write.mode("overwrite").partitionBy("split").parquet(out_dir)

    manifest = {
        "inputs": inputs,
        "normalisation": norm_record,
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
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    spark = build_spark(cfg)
    try:
        ingest(cfg, spark)
    finally:
        stop_spark(spark)


if __name__ == "__main__":
    main()
