# Pre-fix deep runs at commit a44efa9: superseded, not results

These seven runs are kept as a record. **They are not results** and are not
used in any table. They were superseded by the DeepLOB fixes and the later
changes to the training code, and the runs that replace them are listed in
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md).

| | These runs | Current runs |
|---|---|---|
| Commit | `a44efa92c09eff8789a5cc54984345c2cf28b54f` (before the DeepLOB audit fixes) | `298cc17` or later |
| `configs/full.yaml` sha256 | `eaf01a1319fb...` (no `adam_form`, no `drop_last` for DeepLOB) | `635bdf332e65...` |
| Abort rule | none (run by an older version of the Colab notebook through Snakemake, which does not pass it) | on, at epoch 10 |
| Machine | Google Colab, Tesla T4, 19-20 December 2026 (`environment` in each `metrics.json`) | the same |

Each folder holds the run's `metrics.json` and `run.log` as written on Colab,
and `prediction_counts.json`: the counts of predicted and true classes in the
run's `predictions.parquet`. The predictions, weights and checkpoints are not
committed.

## Finding

All five DeepLOB runs (k = 1, seeds 0, 1 and 2; k = 2, seeds 0 and 2) predicted
"stationary" for every one of the 138,102 test windows
(`prediction_counts.json`). Each stopped at epoch 21 with its best epoch at 1:
validation accuracy never improved after the first epoch, and training stops
after 20 epochs without improvement. Their macro F1 is identical across seeds:
0.2763 at k = 1 and 0.2557 at k = 2. This matches what the T4 preflight showed
for this code on a small subset ([`results/colab_preflight/`](../colab_preflight/)).

| Run | Epochs | Best epoch | Test macro F1 | Predicted (down / stationary / up) |
|---|---|---|---|---|
| deeplob k=1 seed 0 | 21 | 1 | 0.2763 | 0 / 138,102 / 0 |
| deeplob k=1 seed 1 | 21 | 1 | 0.2763 | 0 / 138,102 / 0 |
| deeplob k=1 seed 2 | 21 | 1 | 0.2763 | 0 / 138,102 / 0 |
| deeplob k=2 seed 0 | 21 | 1 | 0.2557 | 0 / 138,102 / 0 |
| deeplob k=2 seed 2 | 21 | 1 | 0.2557 | 0 / 138,102 / 0 |
| cnn_lstm k=1 seed 2 | 50 | 48 | 0.5303 | 23,539 / 94,754 / 21,159 |
| cnn_lstm k=2 seed 0 | 50 | 48 | 0.4733 | 28,811 / 84,920 / 25,721 |

(CNN-LSTM uses 10-snapshot windows, so it has 139,452 test windows.)

## What the comparison with the pilot shows, and what it does not

The DeepLOB pilot at commit `298cc17`
([`results/full/runs/deeplob/h5/seed0/`](../full/runs/deeplob/h5/seed0/))
predicts all three classes. Set against these runs, that is a before/after
comparison of the **whole set of changes** between the two commits, not of any
single fix. For DeepLOB those are: Keras's form of the Adam update, Keras's
default initialisation, keeping the last partial batch, and a new shuffling
sampler (each epoch's order depends only on the seed and the epoch, used by
both deep models). The horizons also differ: these DeepLOB runs are at k = 1
and 2, the pilot at k = 5. No run here isolates which change mattered.

The two CNN-LSTM runs are not results either: their settings are the same as
now, but the shuffling sampler changed, so they are not the runs the current
code makes.
