# LOB benchmarking: mid-price direction on FI-2010

A reproducible benchmark of classical and deep models that predict the
direction of the next mid-price move (down, stationary, up) from limit order
book snapshots, on the public FI-2010 dataset. Every number in this README
comes from a run made by the workflow in this repository; the machine is
named with each table.

- Classical models: logistic regression (Spark MLlib), XGBoost, LightGBM.
  Results below (Apple M4, CPU).
- Deep models: DeepLOB as published (Zhang, Zohren and Roberts, 2019) and a
  CNN-LSTM. Two DeepLOB runs are done (k = 5 and k = 1, seed 0, Colab Tesla
  T4); the other deep runs are pending.
- Headline metric: macro F1 on the three test days (days 8, 9 and 10).

> **Earlier results retracted.** The results this repository showed before
> December 2026 are withdrawn. They were typed into the code by hand, the
> deep models were selected on the test set, and the horizons and up/down
> classes were mislabelled (details under [What the audit found](#what-the-audit-found)).
> Everything below was rerun from scratch. No hyperparameter was tuned.

## Results

### Classical models (main table)

Macro F1 on test days 8-10, mean ± sample SD over seeds (n = number of seeds;
logistic regression has no randomness, so one run). Horizon k in events.
Machine: Apple M4, CPU. Data: FI-2010, no auction, fold 7, z-scored with the
statistics of training days 1-7 (see [Data](#data)).

| Model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| Logistic regression | 0.402 (n=1) | 0.441 (n=1) | 0.435 (n=1) | 0.433 (n=1) | 0.427 (n=1) |
| XGBoost | 0.540 ± 0.001 (n=3) | 0.653 ± 0.000 (n=3) | 0.609 ± 0.000 (n=3) | 0.563 ± 0.001 (n=3) | 0.504 ± 0.000 (n=3) |
| LightGBM | 0.531 ± 0.001 (n=3) | 0.642 ± 0.000 (n=3) | 0.597 ± 0.001 (n=3) | 0.547 ± 0.001 (n=3) | 0.483 ± 0.002 (n=3) |

Source: [`results/full/summary.md`](results/full/summary.md); every run's
predictions, metrics and log are in `results/full/runs/`. Per test day:
[`results/full/summary_by_day.md`](results/full/summary_by_day.md) (the tree
models score between 0.47 and 0.66 on each of the three days).

![Macro F1 by horizon](results/full/plots/macro_f1_by_horizon.png)

Per-class F1: [`results/full/plots/f1_by_class.png`](results/full/plots/f1_by_class.png).

### Deep models

| Model | k = 1 | k = 2 | k = 5 |
|---|---|---|---|
| DeepLOB | 0.7240 (n = 1: seed 0) | pending | 0.7746 (n = 1: seed 0) |
| CNN-LSTM | pending | pending | pending |

Macro F1 on the test days (8-10). Machine: Google Colab, Tesla T4 GPU
(driver 580.82.07, torch 2.16.0). Each cell is a single run, test scored with
the weights of the epoch with the best validation accuracy:

- k = 5: the pilot, commit `298cc17`
  ([`metrics.json`](results/full/runs/deeplob/h5/seed0/metrics.json)); early
  stopping after epoch 57, best epoch 37.
- k = 1: commit `f18483b`
  ([`metrics.json`](results/full/runs/deeplob/h1/seed0/metrics.json)); early
  stopping after epoch 92, best epoch 72. Between the two commits the model,
  data and config files are unchanged, except that `src/deep/train.py` writes
  more to `aborted.json` (see the
  [plan](docs/REPRODUCIBILITY.md#reduced-deep-grid)).

One seed is not a mean; these are not comparable with the paper's figures
(see [DeepLOB](#deeplob)).

Planned, a reduced grid because of the GPU budget: DeepLOB and CNN-LSTM at
k = 5 with three seeds each, and one seed (seed 0) at k = 1 and k = 2, all on a
Colab T4 with the abort rule on; a run the rule stops is reported as such, not
rerun ([plan](docs/REPRODUCIBILITY.md#reduced-deep-grid)). A preflight on the T4
is done (see [Reproducing](#reproducing)). The k = 1 DeepLOB run above is
the first block of that plan; the other blocks are not run.

Earlier deep runs at commit `a44efa9`, before the DeepLOB fixes, are kept as a
labelled record, not results:
[`results/precheck_a44efa9/`](results/precheck_a44efa9/README.md). All five
DeepLOB runs there predicted "stationary" for every test window.

### Secondary table: the published rolling-normalised files

The same classical models on FI-2010's own z-score files, used as published.
Machine: Apple M4, CPU.

| Model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|
| Logistic regression | 0.401 (n=1) | 0.441 (n=1) | 0.435 (n=1) | 0.433 (n=1) | 0.428 (n=1) |
| XGBoost | 0.375 ± 0.002 (n=3) | 0.447 ± 0.001 (n=3) | 0.453 ± 0.001 (n=3) | 0.450 ± 0.001 (n=3) | 0.451 ± 0.001 (n=3) |
| LightGBM | 0.368 ± 0.002 (n=3) | 0.447 ± 0.001 (n=3) | 0.446 ± 0.001 (n=3) | 0.440 ± 0.001 (n=3) | 0.419 ± 0.001 (n=3) |

Source: [`results/published_zscore/summary.md`](results/published_zscore/summary.md),
config `configs/published_zscore.yaml`.

The difference is in test days 9 and 10. The published files normalise each
test day with the statistics of all days before it (days 1-8 for day 9, days
1-9 for day 10), so those two days are on a different scale from the training
data. On the published files the tree models score 0.49-0.66 on day 8 but
0.20-0.40 on days 9 and 10; logistic regression hardly changes
([`results/published_zscore/summary_by_day.md`](results/published_zscore/summary_by_day.md)).
This is why the main table uses our own normalisation.

## What the audit found

The repository was audited before any result was regenerated. What was
wrong, and where the evidence is:

1. **Deep models selected on the test set.** The old training code computed
   its "validation" loss on the test loader and kept the checkpoint with the
   lowest one, then reported test F1 for that checkpoint
   (`git show 96252c4:src/deep/deeplob.py`, lines 165-211; the same in
   `src/deep/cnn_lstm.py`). Those deep-model scores are leaked. Now the
   validation split is the last 20% of each stock's training rows, and the
   test days are evaluated once, after training (`src/deep/train.py`).
2. **Results typed in by hand.** The old results table and plots were built
   from a dictionary of F1 values written into the code, with no run outputs
   behind them (`git show e07b49e^:src/evaluation/metrics.py`). Now the report
   is built only from run folders, and recomputes F1 from each run's
   predictions (`src/report.py`).
3. **Horizons and classes mislabelled.** The old code read only the first
   four of FI-2010's five label rows and called them k = 1, 3, 5, 10; the
   rows are for 1, 2, 3, 5 and 10 events (Ntakaris et al.). It also
   subtracted 1 from the raw labels and called class 0 "down", while the
   dataset record says "1" is an up-movement, so up and down were swapped
   (`git show 7f14942^:src/pipeline/ingest.py`, lines 73-76). Fixed in
   7f14942; the mapping is pinned by a test (`tests/test_fi2010.py`).
4. **The published labelling rules do not reproduce the shipped labels.**
   See [Labels](#labels).
5. **Normalisation differs on test days 9 and 10.** See the secondary table
   above and [Data](#data).

## Data

**FI-2010** (Ntakaris et al., 2018): limit order book data for five stocks
over ten trading days, published on Fairdata under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
licence (rights holder: BigDataFinance). Record:
urn:nbn:fi:csc-kata20170601153214969115,
<https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649>.

**This repository does not redistribute the dataset.** Download it yourself
(Fairdata's download needs a browser), then verify and extract it:

    bash fetch_data.sh <path to the downloaded zip>

`fetch_data.sh` checks `BenchmarkDatasets.zip` against its published sha256
(`cea93692...f664`) and each of the eight extracted files against
[`checksums/fi2010.sha256`](checksums/fi2010.sha256), and stops on any
mismatch. The only FI-2010 data in the repository is a small excerpt used by
the tests and CI (`tests/data/fi2010_sample/`, the first 300 or 100
snapshots of each stock per file, values unchanged), with its attribution and
changes described in
[`tests/data/fi2010_sample/README.md`](tests/data/fi2010_sample/README.md).

**Split.** Fold 7, no auction periods: train on days 1-7, test on days 8, 9
and 10. Validation: the last 20% of each stock's training rows, with a gap
before them so that no window or label horizon crosses into it.

**Normalisation.** Z-score, as in the DeepLOB paper, but computed here: the
decimal-precision (DecPre) files are z-scored per feature with the mean and
SD of all snapshots of training days 1-7, all stocks pooled, for all four
files. The same code reproduces the published z-score training file and test
day 8 (which use those same statistics) to within 5e-4, checked at every
ingest and in the tests. **Test days 9 and 10 are our own normalisation**: no
published file normalises them with the training days' statistics, so the
check above is the only one available for them. The published files' rolling
statistics were found by matching them against the DecPre files; the dataset
paper does not say which days its statistics cover. Details and caveats:
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#data-and-normalisation).

## Labels

The models use FI-2010's shipped labels, read with the dataset record's
"1 = up", and are scored with macro F1.

Two published rules describe how such labels are made. The dataset paper
(Ntakaris et al., Eq. 8) compares the mean of the next k mid-prices with the
current mid-price, with a threshold of 0.002; the DeepLOB paper's Eq. 3 is
the same rule, which it says FI-2010 uses (its Eq. 4 compares the means of
the previous and next k mid-prices, for its own LSE data).
`scripts/check_labels.py` applies both rules to the DecPre files and compares
them with the shipped labels
([`results/label_check/label_check.md`](results/label_check/label_check.md)):

- the shipped labels mark 36-75% of rows as moves, depending on k; Eq. 8
  with threshold 0.002 marks at most 0.2%;
- exact agreement with Eq. 8 at threshold 0.002 is 0.25-0.64, about the
  share of rows the shipped labels mark stationary (the rule marks almost
  every row stationary);
- with the threshold set so that the rule marks as many moves as the shipped
  labels, agreement is 0.51-0.64 for Eq. 8 and 0.65-0.81 for Eq. 4.

So neither rule, in the variants tried, reproduces the labels. Any
explanation of the gap would be a guess; none is offered. The direction is
only weakly checked: among rows labelled up or down, the sign of the Eq. 8
return agrees with "1 = up" for 54-67% of rows.

**Horizons** are named in events, 1, 2, 3, 5 and 10, as in the dataset paper.
The deep models run on k = 1, 2 and 5. Taking these to be the DeepLOB paper's
k = 10, 20 and 50 is our inference: the paper does not say which label rows
it used, but every k it uses is ten times one of the label horizons.

## DeepLOB

`src/deep/deeplob.py` follows the paper's architecture (Figures 3 and 4,
Sec. IV-B) and training setup (Sec. V-A): input of the 100 most recent
snapshots x 40 features, three convolution blocks, an Inception module, a
64-unit LSTM, cross-entropy loss, Adam with learning rate 0.01 and epsilon 1,
batch size 32, and stopping once validation accuracy has not improved for 20
epochs (capped at 100 epochs; the paper reports "about 100"). The model has
"about 60,000" parameters, as the paper says; counted in Keras's convention
it has 60,691 (our count), and PyTorch reports 60,947.

Before any run it was audited item by item against the paper
([table](docs/REPRODUCIBILITY.md#deeplob-against-the-paper-audit)). Three
things were changed to match the Keras setup the paper says it used:
Keras's form of the Adam update (it adds epsilon before the bias
correction), Keras's default weight initialisation (an inference from
"built using Keras"; the paper gives none), and keeping the last partial
batch of each epoch. What the paper does not state (Adam's betas, the
validation split, which checkpoint is tested, the LSTM gate function, the
mapping of k to label rows) is listed as unknown there.

**No replication claim.** Our setup is close to the paper's Setup 2 (train on
days 1-7, test on days 8-10), but the validation split and model selection
may differ, and the paper's metrics look like class-weighted averages
(recall equals accuracy in every row), while ours is macro F1. Our numbers
will not be put side by side with the paper's as a replication.

The CNN-LSTM keeps the repository's original architecture and training
setup.

## Reproducing

Requirements: [uv](https://docs.astral.sh/uv/) 0.13.17, Java 17 or 21 (for
Spark), about 10 GB of free disk for the full workflow.

    uv sync --frozen                                                      # locked environment (Python 3.12)
    bash fetch_data.sh <downloaded zip>                                   # verify and extract the data
    uv run snakemake ingest --cores 4 --configfile configs/full.yaml      # 1. data store
    uv run snakemake classical --cores 4 --configfile configs/full.yaml   # 2. classical runs + report

The workflow has two steps on purpose. Runs do not depend on the data store
in Snakemake's graph, so rebuilding the store never silently reruns or skips
them; instead a run stops if the store is missing, the report refuses any run
made on a different store, and the workflow fails at the end if anything
requested is missing. Why: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#workflow).

**Smoke test without the full data.** The tests and a smoke version of the
workflow run on the committed sample, locally or in Docker:

    uv run pytest -q
    docker build -t lob-benchmarking .
    docker run --rm lob-benchmarking      # tests, then the two-step smoke workflow

CI (`.github/workflows/ci.yml`) runs the same on every push.

**Deep models (GPU).** `notebooks/lob-bench.ipynb` runs them on Google Colab
at a fixed commit, in the same locked environment with the CUDA build of
PyTorch. It holds no model code. Part A, a preflight, is done and committed
(`results/colab_preflight/`): on a Tesla T4, two runs with the same seed gave
identical weights and training histories for both models, and one epoch on
the full data took 86 s for DeepLOB and 40 s for CNN-LSTM. Part B runs the
models, saving after every epoch so a lost session resumes where it stopped.

**Determinism.** Seeds, deterministic PyTorch and LightGBM settings, and
fixed thread counts make repeated runs on the same machine identical;
`tests/test_smoke.py` checks this for every model. Results are not expected
to match bit for bit across platforms or thread counts. Details, and what is
not deterministic: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Layout

    fetch_data.sh, checksums/   verify and extract FI-2010
    Snakefile, configs/         workflow; full, smoke and secondary configs
    src/fi2010.py               file format, labels, stock boundaries, splits, windows
    src/pipeline/ingest.py      Spark ingest and normalisation -> Parquet store
    src/classical/, src/deep/   models; src/run.py runs one (model, horizon, seed)
    src/report.py               tables and plots from run folders only
    scripts/                    sample maker, label check, Colab preflight
    results/                    committed run folders and reports
    tests/                      unit, smoke and determinism tests
    docs/REPRODUCIBILITY.md     environment, workflow, data, determinism, audits

## Citing

See [`CITATION.cff`](CITATION.cff). Please also cite the dataset and the
papers this work builds on:

- Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M. and Iosifidis, A.
  (2018). Benchmark dataset for mid-price forecasting of limit order book
  data with machine learning methods. *Journal of Forecasting* 37(8),
  852-866. doi:10.1002/for.2543. [arXiv:1705.03233](https://arxiv.org/abs/1705.03233).
  (The old README cited arXiv:1809.03118, which is a different paper.)
- Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M. and Iosifidis, A.
  (2017). Benchmark Dataset for Mid-Price Forecasting of Limit Order Book
  Data with Machine Learning Methods [dataset]. Fairdata.
  urn:nbn:fi:csc-kata20170601153214969115. CC BY 4.0.
- Zhang, Z., Zohren, S. and Roberts, S. (2019). DeepLOB: Deep convolutional
  neural networks for limit order books. *IEEE Transactions on Signal
  Processing* 67(11), 3001-3012. doi:10.1109/TSP.2019.2907260.
  [arXiv:1808.03668](https://arxiv.org/abs/1808.03668).

## Licence

Code: [MIT](LICENSE). The FI-2010 data is not part of this repository's
licence; it is CC BY 4.0 (see [Data](#data)).
