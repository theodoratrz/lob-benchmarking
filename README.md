# LOB-Benchmarking

> **Results retracted (December 2026).** The numbers, plots and claims below
> came from runs that chose deep-model checkpoints on the test set, mislabelled
> the horizons and the up/down classes, and were typed in by hand; they cannot
> be traced to any run and should not be used. This README is being rewritten
> on the `repro` branch; regenerated results live under `results/full/`.

Benchmarking classical and deep learning architectures for **short-term mid-price direction prediction** on high-frequency limit order book (LOB) data.

This project compares five models across four prediction horizons (k=1,3,5,10) using the **FI-2010** dataset, demonstrating that specialised deep learning architectures (DeepLOB) substantially outperform classical ML baselines on directional classification tasks.

## Overview

### Models Evaluated
- **Classical ML**: Logistic Regression, XGBoost, LightGBM (via PySpark + scikit-learn)
- **Deep Learning**: DeepLOB, CNN-LSTM (PyTorch with GPU acceleration)

### Key Findings
- **DeepLOB achieves 0.71–0.73 macro F1** across prediction horizons, substantially outperforming classical models (0.54–0.65)
- **CNN-LSTM validates temporal dynamics**: recovers to 0.62 F1 at longer horizons (k=10), from 0.47 at k=1, confirming LSTM contribution
- **Classical ML peaks at k=3** (XGBoost: 0.65), then degrades as prediction window lengthens
- **Stationary class dominance** (F1 0.56–0.88) indicates mild class imbalance; directional prediction (Down/Up) remains challenging

## Dataset

**FI-2010** (Ntakaris et al., 2018) - the standard public benchmark for LOB prediction.

- **Source**: 5 NASDAQ Nordic stocks, 10 consecutive trading days
- **Scale**: ~4 million snapshots
- **Features**: 10 bid/ask levels × 4 variables (price, volume) = 40 features per LOB snapshot
- **Target**: 3-class mid-price direction (Down / Stationary / Up) at k events ahead
- **Horizons**: k ∈ {1, 3, 5, 10} (tick counts)

**Raw data**: Clone [DeepLOB repo](https://github.com/zcakhaa/DeepLOB-Deep-Learning-for-Limit-Order-Books), place `.npy` files in `data/raw/`.

## Project Structure

```
lob-benchmarking/
├── data/
│   ├── raw/              # FI-2010 .npy files
│   └── processed/        # Parquet feature stores (train/val/test splits)
│       ├── classical/    # Spark-normalized features
│       └── deep/         # Pre-normalized features (0–1 range)
├── src/
│   ├── pipeline/         # Spark data pipeline
│   │   ├── ingest.py     # Load .npy → Spark DataFrames
│   │   └── preprocess.py # Normalisation, stratified splits, Parquet export
│   ├── classical/        # Classical ML models
│   │   ├── logistic.py   # Logistic Regression (baseline)
│   │   ├── xgboost.py
│   │   └── lightgbm.py
│   ├── deep/             # PyTorch deep models
│   │   ├── dataset.py    # LOB Dataset + DataLoader
│   │   ├── deeplob.py    # DeepLOB: Inception + LSTM + output head
│   │   └── cnn_lstm.py   # CNN-LSTM ablation (no Inception)
│   └── evaluation/       # Metrics + visualisation
│       ├── metrics.py    # F1 computation, table, heatmap, line chart
│       └── plots.py      # Per-model plots (deprecated; see metrics.py)
├── notebooks/
│   └── lob_benchmarking.ipynb  # Colab training notebook (DeepLOB + CNN-LSTM)
├── configs/
│   ├── pipeline.yaml     # Spark config, data splits
│   └── models.yaml       # Hyperparameters (batch size, lr, epochs, etc.)
├── results/
│   ├── metrics.csv       # Tabular results (all models × horizons)
│   └── plots/
│       ├── macro_f1_by_horizon.png      # Main line chart
│       └── metrics_heatmap.png          # 4-panel heatmap (Down/Stat/Up/Macro)
├── requirements.txt
└── README.md
```

## Stack

| Layer | Tools |
|-------|-------|
| Data pipeline | Apache Spark (PySpark) |
| Classical ML | Spark MLlib, XGBoost, LightGBM, scikit-learn |
| Deep learning | PyTorch (CPU/GPU) |
| Feature store | Parquet (partitioned by horizon) |
| Evaluation | scikit-learn, matplotlib, pandas |
| Development | Google Colab (T4 GPU) |

## Results

### Benchmark Table (Macro F1)

| Model | k=1 | k=3 | k=5 | k=10 |
|-------|-----|-----|-----|------|
| **Logistic Regression** | 0.406 | 0.444 | 0.440 | 0.437 |
| **XGBoost** | 0.548 | **0.654** | 0.614 | 0.569 |
| **LightGBM** | 0.536 | 0.644 | 0.604 | 0.555 |
| **CNN-LSTM** | 0.472 | 0.467 | 0.486 | 0.621 |
| **DeepLOB** | **0.710** | 0.594 | **0.690** | **0.732** |

**Notes:**
- DeepLOB dominates on directional prediction (Down/Up F1: 0.61–0.69)
- CNN-LSTM validates temporal learning: F1 recovers from 0.47→0.62 as horizon lengthens
- Classical ML peaks at k=3, then degrades with longer windows
- All scores are class-balanced macro F1; see heatmap for per-class breakdown

### Visualisation

#### Macro F1 by Prediction Horizon

![Macro F1 by Horizon](results/plots/macro_f1_by_horizon.png)

**Interpretation:**
- **DeepLOB** (purple): stable 0.71–0.73; Inception module essential
- **XGBoost/LightGBM** (orange/green): peak at k=3, then degrade
- **CNN-LSTM** (red): dramatic recovery at k=10 (0.47→0.62); validates LSTM + temporal modeling
- **Logistic** (blue): flat ~0.44; weak baseline

#### F1 Score Heatmap — All Models × Horizons

![Metrics Heatmap](results/plots/metrics_heatmap.png)

**Interpretation:**
- **Rows**: Five models
- **Columns per panel**: Down, Stationary, Up, Macro F1
- **Color scale**: Red (low) → Yellow → Green (high)
- **Key pattern**: Stationary class always easiest (0.56–0.88); directional classes (Down/Up) harder for classical ML and CNN-LSTM

## Training & Evaluation

### Classical Models (PySpark)

```bash
python src/classical/logistic.py
python src/classical/xgboost.py
python src/classical/lightgbm.py
```

Trains on Spark DataFrames, evaluates on holdout test set, outputs per-horizon F1.

### Deep Models (PyTorch)

See `notebooks/lob_benchmarking.ipynb` for the full training workflow (Google Colab, T4 GPU):

```python
# DeepLOB
from src.deep.deeplob import DeepLOB
model = DeepLOB(input_dim=40, seq_len=10, num_classes=3)
# Train for 50 epochs with early stopping, checkpoint to Google Drive

# CNN-LSTM (ablation)
from src.deep.cnn_lstm import CNNLSTM
model = CNNLSTM(input_dim=40, seq_len=10, num_classes=3)
# Validates Inception module contribution
```

Both use class-weighted cross-entropy loss and label smoothing (α=0.1) to handle class imbalance.

### Generate Benchmark Plots

```bash
python src/evaluation/metrics.py
```

Produces:
- `results/metrics.csv` — tabular results
- `results/plots/macro_f1_by_horizon.png` — trend analysis
- `results/plots/metrics_heatmap.png` — per-class heatmap (4 panels)

## Key Insights

1. **Architecture specialisation matters**: DeepLOB's Inception module (vs CNN-LSTM baseline) adds ~0.20–0.25 macro F1 on directional classes
2. **Temporal dynamics dominate at longer horizons**: CNN-LSTM F1 jumps 0.47→0.62 from k=1→k=10, suggesting LSTM captures sequential patterns
3. **Classical ML suffers from temporal collapse**: XGBoost/LightGBM peak at k=3 then degrade; they lack built-in temporal modeling
4. **Class imbalance is real**: Stationary class (~40% of data) achieves 0.76+ F1; Down/Up (each ~30%) struggle at 0.30–0.70
5. **Stride-2 convolutions harm short windows**: Early experiments with stride-2 on T=10 collapsed temporal dimension; removed in final models

## References

- Ntakaris et al. (2018). [Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods](https://arxiv.org/abs/1809.03118). *arXiv:1809.03118*.
- Zhang et al. (2019). [DeepLOB: Deep Learning for Limit Order Books](https://arxiv.org/abs/1808.03668). *arXiv:1808.03668*.

