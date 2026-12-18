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

CLASSICAL = ["logistic", "xgboost", "lightgbm"]
DEEP = ["cnn_lstm", "deeplob_inspired", "deeplob"]

CONFIG_FILE = workflow.overwrite_configfiles[0] if workflow.overwrite_configfiles else "configs/full.yaml"
RESULTS = config["results_dir"]
STORE_MANIFEST = os.path.join(config["data"]["processed_dir"], "fi2010_manifest.json")
THREADS = config["runtime"]["threads"]


def run_dirs(models):
    return [
        f"{RESULTS}/runs/{m}/h{h}/seed{s}"
        for m in models if m in config["models"]
        for h in config["horizons"]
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


rule ingest:
    input: [os.path.join(config["data"]["raw_dir"], f) for f in config["data"]["files"]]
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
