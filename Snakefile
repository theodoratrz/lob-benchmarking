# Workflow: raw FI-2010 files -> Parquet store -> one process per run -> tables and plots.
#
#   uv run snakemake --cores 4 --configfile configs/full.yaml            # everything
#   uv run snakemake classical --cores 4 --configfile configs/full.yaml  # classical models + report
#   uv run snakemake deep --cores 4 --configfile configs/full.yaml       # deep models (on a GPU) + report
# (Targets go before --configfile, which takes several values.)
#   uv run snakemake --cores 2 --configfile configs/smoke.yaml           # smoke test on the sample
#
# Every run uses runtime.threads threads, so --cores equal to that value
# runs one model at a time (results do not depend on --cores).

import os
import re
import shutil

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
          f"{RESULTS}/plots/macro_f1_by_horizon.png", f"{RESULTS}/plots/f1_by_class.png"]


rule all:
    input: metrics_files(CLASSICAL + DEEP), REPORT


rule classical:
    input: metrics_files(CLASSICAL)
    shell: "python -m src.report --config {CONFIG_FILE}"


rule deep:
    input: metrics_files(DEEP)
    shell: "python -m src.report --config {CONFIG_FILE}"


def raw_inputs():
    """The configured files, plus their twins that give the stock boundaries."""
    files = list(config["data"]["files"])
    twin = config["data"].get("stock_boundaries_from")
    if twin:
        files += [re.sub(r"_[A-Za-z]+_CF_", f"_{twin}_CF_", f) for f in config["data"]["files"]]
    return [os.path.join(config["data"]["raw_dir"], f) for f in files]


rule ingest:
    input: raw_inputs()
    output: STORE_MANIFEST
    threads: THREADS
    shell: "python -m src.pipeline.ingest --config {CONFIG_FILE}"


rule train:
    # ancient(): committed runs are not redone just because the store was rebuilt later.
    input: ancient(STORE_MANIFEST)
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
