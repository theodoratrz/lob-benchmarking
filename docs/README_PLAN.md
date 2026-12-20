# README plan (step 6)

What the rewritten README must say. Working document: delete it once the
README is written. Every number in the README comes from a committed run or
check in this repository, with the machine named.

## Retraction note (top of the README)

- The earlier results (removed in e07b49e; last in git at its parent) are
  retracted. They were untraceable (typed by hand into `metrics.py`, no run
  outputs) and the deep-model numbers were leaked: checkpoints were selected
  on the test set. The horizons were also mislabelled and up/down swapped.
- Everything was rerun from scratch with the workflow in this repository, on
  FI-2010 z-scored with the training days' statistics (see Data). No
  hyperparameter was tuned.
- How the new numbers differ: a table of retracted vs new macro F1, built
  from `git show e07b49e^:results/metrics.csv` and `results/full/summary.csv`,
  with the old horizon columns relabelled to what they appear to be (old
  "1, 3, 5, 10" vs new k = 1, 2, 3, 5: the DecPre classical runs of 8bbcce4
  matched them that way). Say plainly that this mapping is inferred from the
  numbers. The DecPre classical results remain in git at 8bbcce4; they are not
  shown as results.

## Results

- Main classical table: `results/full/summary.md` (logistic regression,
  XGBoost, LightGBM; k = 1, 2, 3, 5, 10; mean ± sample SD over seeds; Apple M4
  CPU; data z-scored with training-day statistics), and the two plots in
  `results/full/plots/`.
- Deep table (after the Colab runs): DeepLOB and CNN-LSTM, k = 1, 2, 5, three
  seeds, Colab T4, from the same report.
- Secondary table, clearly labelled **"published rolling-normalised files"**:
  `results/published_zscore/summary.md`, the same classical models on the
  published z-score files as they are. Describe the effect on days 9 and 10
  with the per-test-day tables `results/full/summary_by_day.md` and
  `results/published_zscore/summary_by_day.md`: on the published files the
  tree models fall to about 0.20-0.40 macro F1 on days 9 and 10, while day 8
  matches the main table; logistic regression barely changes. Explain why
  (rolling statistics: days 1-8 and 1-9 instead of the training days). The
  secondary runs were redone at 23e2b85 and give predictions identical to the
  first runs on those files (055fd6f).
- Headline metric: macro F1. Per-class F1 in the plot.

## Data

- FI-2010 from Fairdata (CC BY 4.0, BigDataFinance), manual browser download
  (proof-of-work challenge), checked by `fetch_data.sh` against the published
  sha256 of `BenchmarkDatasets.zip` and per-file checksums.
- Normalisation: z-score, as in the DeepLOB paper, computed by us from the
  DecPre files with the mean and SD of training days 1-7, all stocks pooled,
  for all four files. Say that **days 9 and 10 are our own normalisation**
  and how it was checked: the same code reproduces the published z-score
  training file and test day 8 to within 5e-4 (checked at every ingest, and
  in the tests); no published file normalises days 9 and 10 with training-day
  statistics. Summarise `docs/REPRODUCIBILITY.md` "Data and normalisation":
  what the published files use (rolling statistics, inferred from the files,
  not stated by the authors), and that validation rows enter the training
  statistics.
- Validation split: last 20% of each stock's training rows, gap T-1 + 10;
  approximates the last 1.4 days (day boundaries are not recoverable).

## Workflow

- Two steps (ingest, then models); why (the Snakemake `ancient()` problem),
  and the three safeguards: runs stop without a store, the report refuses
  runs on other data, the end-of-run check. Commands from
  `docs/REPRODUCIBILITY.md` "Workflow".

## Labels (decided)

- Use the shipped labels with the dataset record's "1 = up". Macro F1 headline.
- Name both papers' labelling rules: the dataset paper's (Ntakaris et al.,
  Eq. 8: mean of the next k mid-prices vs the current mid-price, threshold
  0.002) and the DeepLOB paper's (Eq. 3, the same form, which it says FI-2010
  uses; its Eq. 4, previous-k vs next-k means, is for its LSE data).
- Neither reproduces the shipped labels: the shipped labels mark 27-81% of
  rows as moves, the rule ≤0.3%; exact agreement 0.20-0.73; no variant tried
  (including Eq. 4 and a threshold matched to the move share) exceeds about
  0.79.
- "1 = up" follows the dataset record and is only weakly supported by our
  check (53-67% sign agreement); pinned by a test.
- Any explanation of the mismatch is an unverified guess; say so.

## Horizons (decided)

- Name horizons 1, 2, 3, 5, 10 events, as the dataset paper does.
- Deep models run on k = 1, 2, 5. Mapping these to the DeepLOB paper's
  Setup 2 horizons k = 10, 20, 50 is an **inference**: the DeepLOB paper does
  not state which label rows it used. Evidence: it says FI-2010 was built from
  blocks of 10 events, the dataset paper (Sec. 3.4) says each representation
  "contains information for 10 consecutive events" (though its Sec. 5.1 calls
  each sample an event), and every k the DeepLOB paper uses (10, 20, 50, 100)
  is 10 times a label horizon.

## DeepLOB

- Architecture and training setup from the DeepLOB paper (arXiv:1808.03668
  v6: Figures 3 and 4, Sec. IV-B and V-A); list the choices where the paper
  is silent (from the `src/deep/deeplob.py` docstring), the epoch cap of 100
  (the paper reports "about 100 epochs"), and the checkpoint rule.
- Summarise the audit against the paper (table in docs/REPRODUCIBILITY.md):
  what matches, the three Keras-related fixes (Adam epsilon form, Keras default
  initialisation as an inference from "built using Keras", last partial
  batch kept), and what the paper leaves unknown. Parameter count: the paper
  says "about 60,000"; 60,691 is our Keras-style count; PyTorch reports 60,947.
- **No replication claim.** Our setup is close to the paper's Setup 2 (train
  on the first 7 days, test on the last 3) but differs in the validation
  split (the paper does not say how it built one) and the model selection.
  The paper reports accuracy, precision, recall and F1, with recall equal to
  accuracy in every row, which suggests class-weighted averages; our headline
  is macro F1, so the numbers are not comparable. Do not put them side by side
  as a replication.
- CNN-LSTM: the repo's original architecture and training setup, unchanged.
- DeepLOB-inspired: dropped (in git history only).

## Reproducibility

- One command per stage (`fetch_data.sh`, Snakemake targets), locked uv
  environment (CPU and CUDA torch groups), Docker image and CI running the
  smoke test on the committed sample, seeds and determinism tests, what is not
  deterministic (from `docs/REPRODUCIBILITY.md`), Colab notebook.

## Citations

- Ntakaris, Magris, Kanniainen, Gabbouj, Iosifidis. Benchmark Dataset for
  Mid-Price Forecasting of Limit Order Book Data with Machine Learning
  Methods. Journal of Forecasting, 2018, doi:10.1002/for.2543;
  **arXiv:1705.03233** (the old README's arXiv:1809.03118 is an unrelated
  paper).
- Zhang, Zohren, Roberts. DeepLOB: Deep Convolutional Neural Networks for
  Limit Order Books. IEEE Trans. Signal Processing 67(11), 2019;
  arXiv:1808.03668.
- The dataset itself (Fairdata record, CC BY 4.0), as in
  `tests/data/fi2010_sample/README.md`.
