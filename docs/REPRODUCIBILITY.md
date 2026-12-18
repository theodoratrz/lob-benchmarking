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
