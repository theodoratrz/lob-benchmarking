# Workflow: raw FI-2010 files -> Parquet store -> one process per run -> tables and plots.
# Two steps; the data store is built on its own first:
#
#   uv run snakemake ingest --cores 4 --configfile configs/full.yaml     # 1. data store
#   uv run snakemake classical --cores 4 --configfile configs/full.yaml  # 2. classical models + report
#   uv run snakemake deep --cores 4 --configfile configs/full.yaml       #    deep models (on a GPU) + report
#   uv run snakemake --cores 4 --configfile configs/full.yaml            #    every model + report
# (Targets go before --configfile, which takes several values.) Smoke test:
#   uv run snakemake ingest --cores 2 --configfile configs/smoke.yaml && uv run snakemake --cores 2 --configfile configs/smoke.yaml
#
# Runs do not depend on the store in the DAG, so rebuilding the store never
# redoes finished runs. Instead each run records the sha256 of the store's
# manifest, a run stops at once if there is no store, and the report refuses
# any run made on other data than the current store. If the data change,
# delete the affected run folders and rerun step 2.
#
# Every run uses runtime.threads threads, so --cores equal to that value
# runs one model at a time (results do not depend on --cores).

import os
import re
import shutil
import sys
import time

CLASSICAL = ["logistic", "xgboost", "lightgbm"]
DEEP = ["cnn_lstm", "deeplob"]

CONFIG_FILE = workflow.overwrite_configfiles[0] if workflow.overwrite_configfiles else "configs/full.yaml"
RESULTS = config["results_dir"]
STORE_MANIFEST = os.path.join(config["data"]["processed_dir"], "fi2010_manifest.json")
THREADS = config["runtime"]["threads"]

MIN_FREE_GB = config["runtime"].get("min_free_gb", 10)
SPARK_LOCAL_DIR = config["spark"].get("local_dir", "data/tmp/spark")


def check_free_space():
    free_gb = shutil.disk_usage(".").free / 1e9
    if free_gb < MIN_FREE_GB:
        raise WorkflowError(
            f"Only {free_gb:.1f} GB free on the disk holding {os.getcwd()}; this workflow "
            f"needs at least {MIN_FREE_GB} GB (runtime.min_free_gb in {CONFIG_FILE}). "
            "Spark writes shuffle files during training and fails partway when the disk fills. "
            "Free some space and rerun."
        )


# Runs before any job, including on a dry run.
check_free_space()

onstart:
    # Scratch folders left behind by runs that crashed before cleaning up.
    shutil.rmtree(SPARK_LOCAL_DIR, ignore_errors=True)


def run_dirs(models):
    return [
        f"{RESULTS}/runs/{m}/h{h}/seed{s}"
        for m in models if m in config["models"]
        for h in config["models"][m].get("horizons", config["horizons"])
        for s in config["models"][m]["seeds"]
    ]


def metrics_files(models):
    return [d + "/metrics.json" for d in run_dirs(models)]


REPORT = [f"{RESULTS}/summary.csv", f"{RESULTS}/summary.md", f"{RESULTS}/runs.csv",
          f"{RESULTS}/summary_by_day.csv", f"{RESULTS}/summary_by_day.md",
          f"{RESULTS}/plots/macro_f1_by_horizon.png", f"{RESULTS}/plots/f1_by_class.png"]


TARGET_FILES = {
    "all": metrics_files(CLASSICAL + DEEP) + REPORT,
    "classical": metrics_files(CLASSICAL) + REPORT,
    "deep": metrics_files(DEEP) + REPORT,
    "report": REPORT,
    "ingest": [STORE_MANIFEST],
}
STARTED = time.time()

onsuccess:
    # Snakemake can finish "successfully" without having made what was asked
    # (with ancient() inputs it dropped every run once the store had to be
    # rebuilt). Check that every requested result exists, and that the report
    # files were written by this invocation when they were requested.
    wanted, fresh = set(workflow.dag.targetfiles), set()
    for rule_ in workflow.dag.targetrules:
        wanted.update(TARGET_FILES.get(rule_.name, []))
        if rule_.name in ("classical", "deep"):
            fresh.update(REPORT)
    missing = sorted(f for f in wanted if not os.path.exists(f))
    stale = sorted(f for f in fresh if os.path.exists(f) and os.path.getmtime(f) < STARTED)
    if missing or stale:
        print("ERROR: the workflow finished but did not produce what was requested.", file=sys.stderr)
        for f in missing:
            print(f"  missing: {f}", file=sys.stderr)
        for f in stale:
            print(f"  not rewritten by this run: {f}", file=sys.stderr)
        sys.exit(1)


rule all:
    input: metrics_files(CLASSICAL + DEEP), REPORT


rule classical:
    input: metrics_files(CLASSICAL)
    shell: "python -m src.report --config {CONFIG_FILE}"


rule deep:
    input: metrics_files(DEEP)
    shell: "python -m src.report --config {CONFIG_FILE}"


def raw_inputs():
    """The configured files, plus the files needed to check or locate them."""
    data = config["data"]
    files = list(data["files"])
    twin = data.get("stock_boundaries_from")
    if twin:
        files += [re.sub(r"_[A-Za-z]+_CF_", f"_{twin}_CF_", f) for f in data["files"]]
    files += list((data.get("normalisation") or {}).get("check_against", {}).values())
    return [os.path.join(data["raw_dir"], f) for f in files]


rule ingest:
    input: raw_inputs()
    output: STORE_MANIFEST
    # A change to the data or split settings rebuilds the store.
    params: data=config["data"], split=config["split"]
    threads: THREADS
    shell: "python -m src.pipeline.ingest --config {CONFIG_FILE}"


rule train:
    # No input: a run does not depend on the store's timestamp. src.run stops
    # if the store is missing and records which store it used.
    output: f"{RESULTS}/runs/{{model}}/h{{horizon}}/seed{{seed}}/metrics.json"
    wildcard_constraints: model="[a-z_]+", horizon=r"\d+", seed=r"\d+"
    threads: THREADS
    params: out=lambda w: f"{RESULTS}/runs/{w.model}/h{w.horizon}/seed{w.seed}"
    shell:
        "python -m src.run --config {CONFIG_FILE} --model {wildcards.model} "
        "--horizon {wildcards.horizon} --seed {wildcards.seed} --out {params.out}"


rule report:
    input: metrics_files(CLASSICAL + DEEP)
    output: REPORT
    shell: "python -m src.report --config {CONFIG_FILE}"
