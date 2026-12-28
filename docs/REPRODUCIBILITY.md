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
| DataLoader | training order for epoch e is a permutation fixed by (seed, e) alone (`EpochShuffleSampler`), so a resumed run sees the same batches; each worker seeds NumPy/random from its torch seed (the datasets use no randomness) |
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
  deterministic CUDA implementation. Neither deep model hit one on the Colab
  T4, and repeated runs there were identical (see the preflight below).
  CPU and CUDA results are not expected to match each other, and results on
  another GPU type are not expected to match the T4's.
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
   before any full run. It is done and committed; the script refuses to run
   if its output folder exists, before writing anything (see below).
6. **Deep runs** (Part B): one `python -m src.run` process per
   (model, k, seed) in a list, the [reduced grid](#reduced-deep-grid), one
   block at a time. Each run folder is linked to Drive. The cell stops if the
   checkout is not at `COMMIT` or if any tracked file in it is modified. Each
   run writes `run_start.json` before training (commit, config and data
   checksums, environment), then `predictions.parquet`, `run.log` and
   `metrics.json`, whose `environment` block records Python, every library
   version, torch thread count and deterministic flag, CUDA, cuDNN, GPU name,
   NVIDIA driver, CPU, OS, `CUBLAS_WORKSPACE_CONFIG`, git commit, dirty flag
   and `git status` (the list of modified tracked files), and the sha256 of
   `uv.lock`, the config and the data manifest. An aborted run's
   `aborted.json` records the same environment and the run key.
   **Existing folders**: `src.run` checks a folder before writing to it. It
   skips a run whose `metrics.json` (or `aborted.json`) records this commit
   and this config checksum, continues one whose `run_start.json` does, and
   refuses any other folder, including one with no such record (made by older
   code): it exits with code 4 and an error naming the folder, and neither
   skips nor overwrites it (`tests/test_run_folder.py`).
7. The run folders come back as a zip (weights and saved states excluded),
   to be checked and committed outside Colab. Nothing is pushed from Colab.

### Preflight result (Tesla T4, commit a44efa9)

Committed in `results/colab_preflight/` (`preflight.json` and every run
folder). Environment: Colab, Tesla T4, NVIDIA driver 580.82.07, CUDA 13.2,
cuDNN 9.28.1, torch 2.16.0, Python 3.12.3. The data store built on Colab has
the same manifest checksum as the one built on the Apple M4
(`3d6692e6...`), so both used identical data.

- **Determinism.** For both models the two seed-0 runs had identical
  test predictions, training history (losses and accuracies per epoch),
  checkpoint weights (`torch.equal` on every tensor) and macro F1.
  For CNN-LSTM this is a real test: it predicted all three classes
  (340 / 2,267 / 2,393 down / stationary / up on the 5,000 test windows).
  **For DeepLOB the identical prediction files are trivially identical:
  after 2 epochs it predicted "stationary" for all 5,000 windows, in both
  runs.** Its determinism rests on the bit-identical checkpoint weights and
  loss history, not on the predictions.
- **Epoch time on the full data** (train plus validation, fp32): DeepLOB
  86 s (202,762 training windows, batch 32), CNN-LSTM 40 s (203,212, batch
  256). Projected for 9 runs each: DeepLOB 4.5 h if every run stops early at
  the first opportunity (21 epochs) and 21.5 h if every run reaches the
  100-epoch cap; CNN-LSTM 1.6 h (16 epochs) to 5 h (50-epoch cap).
- **DeepLOB after one full epoch** also predicted only "stationary" on the
  test days (macro F1 0.276; validation accuracy 0.580, the share of
  stationary labels). One epoch says nothing about later epochs; this is
  what the pilot looks at.

The preflight ran before the change to per-epoch shuffling
(`EpochShuffleSampler`), so later runs do not reproduce its numbers bit for
bit; the determinism property it tested is unchanged, and
`tests/test_resume.py` covers the new code.

### Why some Colab runs recorded `git_dirty` true

Four runs made on 22 December 2026 at commit `298cc17` (see
[Reduced deep grid](#reduced-deep-grid)) record `git_dirty: true`; the records do not say which file was modified.
The only write to a committed file found in the notebook's steps, reproduced
in a fresh clone at `298cc17`: running Part A made
`scripts/colab_preflight.py` write
`results/colab_preflight/determinism/config.yaml`, a committed file, before
it checked that its output folder existed and refused. Because the current
`configs/full.yaml` has two DeepLOB keys the preflight's config did not
(`adam_form: keras`, `drop_last: false`), the rewrite changes that file, and
every run started afterwards in the same session records a modified
checkout. This is the likely cause, not a proven one. The records do show
that `configs/full.yaml` (checksum `635bdf33...`) and `uv.lock` were as
committed. Fixed at the source: the script now refuses before writing anything, Part B stops
on a modified checkout, and every run records the list of modified files, not
only the flag.

### Resuming a run

After every epoch a deep run writes `epochs.jsonl` (train and validation
loss and accuracy, validation macro F1, validation predicted-class counts,
learning rate, epoch time) and `resume_state.pt` (weights, optimiser and
scheduler state, epoch counter, early-stopping state, best weights so far,
history, and the torch, CUDA, NumPy and Python RNG states), written to a
temporary file and renamed so a session that dies mid-write leaves the
previous state. If `resume_state.pt` exists when the run starts, it
continues after the saved epoch. The state records a key (git commit,
config and data-store checksums, model, horizon, seed, torch version, GPU
name, abort rule) and a state with a different key is refused rather than
resumed. `tests/test_resume.py` checks on CPU that a run interrupted after
epoch 2 and resumed gives the same history, best epoch, test predictions and
weights as an uninterrupted run, that another run's state is refused, and
the abort rule below, including that an aborted run is not rerun.

### DeepLOB against the paper: audit

Before the pilot, the DeepLOB implementation was checked item by item
against the paper (Zhang, Zohren and Roberts, arXiv:1808.03668 v6, read in
the arXiv HTML rendering) and, where the paper says the models were "built
using Keras [...] based on the TensorFlow backend" (Sec. V-A), against the
Keras 2.2.4 source (`keras/optimizers.py`, `keras/layers/*.py`). Verdicts
are as found at commit c30c592; the "Changed" column says what was done
about each.

| Item | Paper | Verdict | Changed |
|---|---|---|---|
| Adam learning rate 0.01, epsilon 1 | "we set the parameter epsilon to 1 and the learning rate to 0.01" (V-A) | MATCHES | no |
| How epsilon enters the update | Keras: added to sqrt(v_t) before the bias correction; torch.optim.Adam adds it after. With epsilon 1, torch's early steps were much larger (in torch terms Keras's epsilon is 31.6 at step 1, 3.2 at step 100, 1.26 at step 1,000, about 1 after the first epoch) | DEVIATES | **yes**: `adam_form: keras`, `src/deep/optim.py` (`KerasAdam`), tested step by step against a transcription of the Keras 2.2.4 update (`tests/test_optim.py`). DeepLOB only |
| Adam betas | not stated; 0.9 / 0.999 are both Keras's and torch's defaults | UNKNOWN | no |
| Weight initialisation | not stated | UNKNOWN (was PyTorch's defaults) | **yes**: Keras 2.2.4's defaults (Glorot-uniform kernels for convolutions, LSTM input weights and the dense layer; orthogonal LSTM recurrent weights; zero biases; LSTM forget-gate bias 1). **This is an inference from "built using Keras" (Sec. V-A), not something the paper specifies.** DeepLOB only (`DeepLOB.keras_init`) |
| Input (1, 100, 40), feature order | 100 most recent states (III-C); per level ask price, ask volume, bid price, bid volume (Eq. 6) | MATCHES | no |
| Normalisation of the model input | the published z-score files "without any emendation" (III-C) | MATCHES for training, validation and test day 8 (agree with the published files within 2.3e-4); DEVIATES on test days 9 and 10, by decision (see Data and normalisation) | no |
| Label mapping | uses the dataset's own labels (III-C) | MATCHES (class numbering does not matter for unweighted cross-entropy) | no |
| Mapping of k = 10 / 20 / 50 to label rows | not stated | UNKNOWN; k = 1, 2, 5 events is our inference | no |
| Loss | categorical cross-entropy (V-A); no weighting or smoothing mentioned | MATCHES (`class_weighted: false`, `label_smoothing: 0.0`) | no |
| Architecture | Figs. 3 and 4, Sec. IV-B | MATCHES (conv blocks of 16 filters, Inception@32, LSTM 64, dense 3, Leaky-ReLU 0.01, zero padding keeping the time length) | no |
| Parameter count | "about 60,000" (IV-B), "60k" (Table III) | MATCHES. 60,691 is our count of this model in Keras's convention, not a number from the paper; PyTorch reports 60,947 (its LSTM has a second bias vector, 4 x 64) | no |
| Batch size 32 | "mini-batches of size 32" (V-A) | MATCHES; but the last partial batch of each epoch was dropped (10 of 202,762 windows), which Keras's `fit` keeps | **yes**: `drop_last: false`. DeepLOB only |
| LSTM gate (recurrent) activation | not stated | UNKNOWN: Keras's default depends on its version (hard sigmoid in 2.2.4, read in the source; sigmoid in later versions, not checked) and the paper gives no version. torch's sigmoid is kept | no |
| Validation split for FI-2010 | not stated (stated only for the LSE data) | UNKNOWN; ours is the last 20% of each stock's training rows, after a gap | no |
| Checkpoint used for the test | not stated (training stops after 20 epochs without a better validation accuracy) | UNKNOWN; ours is the epoch with the best validation accuracy | no |

**The paper's metrics.** Tables I and II report accuracy, precision, recall
and F1 for FI-2010 without saying how they are averaged over classes. In
every DeepLOB row of both tables recall equals accuracy (for example
Table II, k = 10: accuracy 84.47, recall 84.47; k = 50: 80.51 and 80.51),
which is what class-frequency-weighted recall gives; our headline is macro
F1. Together with the unstated validation split, this is why our numbers
are not presented as a replication.

CNN-LSTM and the classical models are unchanged by these fixes: they keep
torch's Adam, PyTorch's default initialisation and `drop_last` true
(`tests/test_deeplob.py` checks this). The authors' public code
(github.com/zcakhaa) differs from the paper in several ways (32/64 filters,
dropout, learning rate 0.0001, larger batches, decimal-precision data, about
142,000 parameters) and was not used as the reference.

### DeepLOB pilot

One run before the grid: DeepLOB, k = 5, seed 0, with the settings in
`configs/full.yaml` unchanged (the paper's setup: Adam lr 0.01, epsilon 1 in
Keras's form, Keras default initialisation, batch 32 keeping the last partial
batch, unweighted cross-entropy, early stop after 20 epochs without a better
validation accuracy, cap 100 epochs), fp32, no speed changes. It must run at
the commit that contains the audit fixes (or later); a saved state from an
earlier commit is refused (see Resuming a run). Its
purpose is to see whether DeepLOB gets past predicting one class and how
many epochs it runs, before the cost of the grid is decided. At most about
2.4 h on a T4. Its folder is the grid's DeepLOB k = 5 seed 0 run.

**Abort rule, fixed before any pilot result:** at the end of epoch 10, if
every validation prediction is the same class, the run stops. It writes
`aborted.json` (the rule, the epoch, the class counts and the history),
does not evaluate the test split, writes no predictions or metrics, and
exits with code 3; the notebook then stops. The rule is checked once, at
epoch 10. It is not used to change any setting: the run ends and the next
step is decided from the logs.

**Pilot result** (`results/full/runs/deeplob/h5/seed0/`): run on Colab, Tesla
T4, driver 580.82.07, CUDA 13.2, torch 2.16.0, at commit `298cc17`
(`git_dirty` false), config and data-store checksums equal to this
repository's (`635bdf33...`, `3d6692e6...`). Not resumed. At epoch 10 the
validation predictions were 18,764 down, 15,497 stationary and 16,192 up, so
the abort rule did not stop it. The best validation accuracy was 0.7525 at
epoch 37; none of epochs 38-57 beat it, so training stopped after epoch 57.
Epochs took 87.5-93.3 s (5,131 s for the whole run, including data loading and the test
predictions). Test macro F1 0.7746, accuracy 0.7915 (138,102 test windows),
recomputed from `predictions.parquet` on the Apple M4 with the same values.
The `.pt` files (weights and saved state) are not committed.

Before the pilot, a diagnostic run of the first 10 epochs with the same code
and config on the Apple M4 CPU (not kept, not a result) showed the same
pattern: all three classes predicted from epoch 2 on, validation macro F1
0.7143 at epoch 10 (T4: 0.7097). CPU and GPU arithmetic differ, so the
numbers are close but not equal.

### Reduced deep grid

The planned grid (two models, k = 1, 2, 5, three seeds: 18 runs) does not fit
the GPU budget: the pilot alone took 85 minutes of training on the T4 (57
epochs), so nine DeepLOB runs could need about 13 hours, before CNN-LSTM. The
grid is reduced to three seeds at k = 5 and one seed (seed 0) at k = 1 and
k = 2, for both models: 10 runs, of which the pilot is one. Part B runs them in
this order, one block at a time:

| Block | Runs |
|---|---|
| (done) | DeepLOB k = 5 seed 0: the pilot, commit `298cc17`, committed |
| 1 (done) | DeepLOB k = 1 seed 0: commit `f18483b`, committed; test macro F1 0.7240, not stopped by the abort rule |
| 2 | DeepLOB k = 5 seeds 1 and 2 |
| 3 | CNN-LSTM k = 5 seeds 0, 1 and 2 |
| 4 | CNN-LSTM k = 1 seed 0 |
| 5 | DeepLOB k = 2 seed 0 |
| 6 | CNN-LSTM k = 2 seed 0 |

Settings are those of `configs/full.yaml`, unchanged. The abort rule is on for
every run. **A run the abort rule stops is an outcome: it is reported as such
in the tables and is not rerun**, and no setting is changed because of it. A
cell with one seed is one run, not a mean, and is labelled with n.

The runs after the pilot are made at a later commit than the pilot's. The
commits between them change only records and checks (`run_start.json`,
`git status` in the records, the run-folder check, the preflight's refusal,
the notebook). The model, data and config files are unchanged, and the only
change to `src/deep/train.py` adds the run key and environment to
`aborted.json`; `git diff 298cc17 <commit> -- src/deep src/fi2010.py
src/pipeline configs` shows this.

**Not counted.** Four runs were made at `298cc17` on 22 December 2026 by an
older version of the notebook (through Snakemake, without the abort rule),
with the modified checkout described above: CNN-LSTM k = 5 seed 2 and k = 1
seed 0, DeepLOB k = 5 seed 1 (all finished) and DeepLOB k = 5 seed 2 (stopped
at epoch 47). They are not committed and not used; the same runs are in the
reduced grid above. The earlier runs at `a44efa9` are a labelled record in
[`results/precheck_a44efa9/`](../results/precheck_a44efa9/README.md).
