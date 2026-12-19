# Reproducibility notes

## Environment

- Python 3.12 (pinned in `pyproject.toml` and `.python-version`).
- Java 17 or 21 for Spark 4 (tested with OpenJDK 21.0.13 on macOS; the CI
  and Docker image use OpenJDK 21).
- All Python packages are locked with hashes in `uv.lock`
  (uv 0.13.17). Create the environment with `uv sync --frozen`.
- PyTorch 2.16.0 is locked in two variants, as dependency groups that
  exclude each other:
  - `cpu` (default): the PyTorch CPU wheel index (`2.16.0+cpu` on Linux, the
    standard build on macOS). Used on macOS, in CI and in the Docker image.
  - `cuda`: the PyPI build, CUDA 13 on Linux x86-64, which needs NVIDIA
    driver 580 or newer. For Colab:
    `uv sync --frozen --no-default-groups --group dev --group cuda`, then run
    commands with `uv run --no-sync` (a plain `uv run` would switch back to
    the default `cpu` group).
- Spark's scratch space (`spark.local.dir`, and the JVM and Python temp
  folders of a Spark process) is `data/tmp/spark/` (gitignored), one
  subfolder per session, deleted when the session stops; the workflow clears
  any leftovers at start.
- The workflow refuses to start with less than `runtime.min_free_gb` of free
  disk (10 GB for the full config): a full disk made a Spark run fail partway
  with a shuffle-write error.
- In the Linux image, Spark's ML (logistic regression) logs that it cannot
  load a native BLAS and uses its Java implementation. This is one of the
  platform differences below.

## Workflow

Two steps per config; the data store is built on its own first:

    bash fetch_data.sh <downloaded zip>                                   # once: verify and extract
    uv run snakemake ingest --cores 4 --configfile configs/full.yaml      # 1. data store
    uv run snakemake classical --cores 4 --configfile configs/full.yaml   # 2. models + report
    uv run snakemake deep --cores 4 --configfile configs/full.yaml        #    (GPU, Colab)

Training runs do not depend on the store in Snakemake's job graph, so a
rebuilt store never silently redoes or skips runs. Instead:

- a run stops at once if the store is missing, and records the sha256 of the
  store's manifest in its `metrics.json`;
- the report refuses any run made on other data than the current store, and
  lists those runs (delete them and rerun step 2);
- at the end of every invocation the workflow checks that everything that
  was requested exists (and, for `classical` and `deep`, that the report was
  rewritten by this invocation), and fails otherwise.

The last check exists because Snakemake 9.27.2 finished with exit status 0
after doing only the ingest: with the runs' store input marked `ancient()`,
once the store had to be rebuilt it dropped every run and the report from the
job graph. This was reproduced in a toy workflow, which also showed the check
turning that case into a failure.

## Data and normalisation

All models use FI-2010 without auction periods, fold 7 (train on days 1-7,
test on days 8, 9 and 10), **z-score normalised** as in the DeepLOB paper,
but normalised here (`configs/full.yaml`, `data.normalisation`): the DecPre
(decimal precision) files are read, their stock boundaries are found on
their own prices, and every file is z-scored per feature with the mean and SD
(dividing by N) of all snapshots of the training file (days 1-7), all five
stocks pooled. Features with SD 0 become 0.

Why not the published z-score files as they are: they are normalised with
rolling statistics (see below), so test days 9 and 10 are on a different
scale from the training data. On those two days the tree models collapse
(XGBoost and LightGBM fall to about 0.21 macro F1 at k = 1, against about
0.54 on DecPre data, while day 8 matches); the runs on the published files
are kept as a secondary table (`configs/published_zscore.yaml`,
`results/published_zscore/`).

**Checked.** Ingest compares our result with the published z-score
training file and test day 8, which use the same days 1-7 statistics, and
stops if any value differs by more than 5e-4 (z units); the differences are
recorded in the store manifest. For **days 9 and 10 the normalisation is our
own**: no published file uses training-day statistics for them, so the only
check is that the same code reproduces the other two files.
`tests/test_fi2010.py` repeats this on the full files (and shows that ours
differ from the published days 9 and 10, as expected).

**What the published z-score files use** (verified on the official files in
`tests/test_fi2010.py`; the dataset paper, Ntakaris et al.,
arXiv:1705.03233 v5, Sec. 3.4, Eq. 5, defines the z-score per feature but not
over which data): each file equals (x - mean) / SD for every feature, to
within 2.3e-4 in z units (consistent with the files' printed precision),
with the mean and SD of all five stocks pooled over every day before it:
days 1-7 for the training file and day 8, days 1-8 for day 9, days 1-9 for
day 10. Features constant over those days (9 of the 104 engineered features)
are 0. Each published z-score file also has the same rows as its DecPre twin
(same shape, identical labels, every LOB feature a linear map of the DecPre
one, identical stock boundaries and per-stock row counts; also checked on
the committed sample in CI).

What this does and does not show:

- In both versions, test days are normalised only with earlier days, so the
  test set does not leak into its own normalisation. Our validation rows
  (the last 20% of each stock's training rows) are part of the days 1-7
  statistics, so validation data enters the normalisation of the training
  data; this affects model selection only, not the test set.
- The published statistics are inferred by matching the DecPre files, not
  read from a description by the authors. DecPre is itself a rescaling of the
  raw data; a linear rescaling gives the same z-scores either way.
- The checks work at the precision the files are printed with (8 significant
  digits); they cannot tell apart statistics that agree to that precision.

## Seeds and determinism

Every run calls `src.repro.set_seed(seed, threads, use_torch)` first.

| Component | What is fixed |
|---|---|
| Python, NumPy | `random.seed`, `np.random.seed` |
| PyTorch | `torch.manual_seed` (all devices), `torch.use_deterministic_algorithms(True)`, cuDNN deterministic and benchmark off, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, fixed thread count |
| DataLoader | shuffling uses its own seeded `torch.Generator`; each worker seeds NumPy/random from its torch seed |
| Mixed precision | off (fp32 throughout) |
| Spark | `local[threads]`, fixed shuffle and default parallelism, adaptive execution off, inputs sorted by (file, stock, row); Spark-to-pandas results re-sorted by the same keys |
| Logistic regression (Spark L-BFGS) | no randomness; one run per horizon |
| XGBoost | `seed`, `tree_method=hist`, CPU, one Spark worker with a fixed number of threads |
| LightGBM | `random_state` (derives bagging/feature seeds), `deterministic=True`, `force_row_wise=True`, fixed `n_jobs` |

`tests/test_smoke.py` runs every model twice with the same seed, each in its
own process, on the committed sample and requires identical predictions and
metrics; it also requires a different seed to change the result for the
models that use randomness. This passes on macOS (Apple M4, CPU).

## What is not (or not yet shown to be) deterministic

- **Across thread counts and platforms.** Results are reproducible for the
  same platform, library versions and `runtime.threads`. Changing the thread
  count (LightGBM, XGBoost, Spark partitioning, PyTorch CPU kernels) or moving
  between macOS/arm64, Linux/x86-64 and CUDA changes floating-point summation
  order, so results can differ in the last bits and occasionally in a
  prediction. Reported numbers therefore name the machine they came from.
- **CUDA.** `torch.use_deterministic_algorithms(True)` makes PyTorch raise an
  error, rather than silently run, if a model uses an operation that has no
  deterministic CUDA implementation. Whether the deep models hit one on the
  Colab T4 is checked in the first Colab run; anything found is listed here.
  CPU and CUDA results are not expected to match each other.
- **Wall-clock times** (`train_seconds`, per-epoch seconds) and the
  `environment` block of `metrics.json` differ between runs by design and
  are excluded from the determinism test.
- **Python hash randomisation** is not fixed (`PYTHONHASHSEED`); no result
  depends on set or hash ordering.

## Colab (deep models on a T4)

`notebooks/lob-bench.ipynb` drives the GPU runs. It holds no model code; it:

1. Checks that `nvidia-smi` reports driver 580 or newer, and stops otherwise
   (the locked CUDA 13 torch cannot use an older driver; the torch build is
   not swapped).
2. Clones the repository at a fixed commit and mounts Google Drive.
3. Installs Java 21 (Spark ingest) and uv 0.13.17, then
   `uv sync --frozen --no-default-groups --group dev --group cuda`: same
   Python 3.12, torch 2.16.0 (PyPI CUDA 13 wheel) and other packages as
   `uv.lock`. Everything then runs with `uv run --no-sync`.
4. Verifies the FI-2010 zip (copied to Drive) with `fetch_data.sh` and ingests.
5. **Preflight** (`scripts/colab_preflight.py`): two seed-0 runs per deep
   model on an evenly spaced subset (20,000 / 5,000 / 5,000 train / val /
   test windows, 2 epochs), which must give identical predictions, training
   history and checkpoint weights; then one timed epoch per model on the full
   data. Its outputs come back as `colab_preflight.zip` and are reviewed
   before any full run.
6. **Full runs**: `snakemake deep`, with the run folders on Drive so a
   disconnect loses at most the run in progress. Each run writes
   `predictions.parquet`, `run.log` and `metrics.json`, whose `environment`
   block records Python, every library version, torch thread count and
   deterministic flag, CUDA, cuDNN, GPU name, NVIDIA driver, CPU, OS,
   `CUBLAS_WORKSPACE_CONFIG`, git commit and dirty flag, and the sha256 of
   `uv.lock`, the config and the data manifest.
7. The run folders come back as a zip (checkpoints excluded), to be checked
   and committed outside Colab. Nothing is pushed from Colab.
