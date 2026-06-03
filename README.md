# LOB Benchmark

Benchmarking classical ML and deep learning architectures for short-term mid-price direction prediction using the FI-2010 limit order book dataset.

## Overview

This project implements and compares two families of models on high-frequency LOB data:

- **Classical ML** (Logistic Regression, XGBoost, LightGBM) trained via Apache Spark MLlib for distributed processing
- **Deep Learning** (DeepLOB, CNN-LSTM, Transformer) trained via PyTorch with Apple MPS (Metal Performance Shaders) GPU acceleration

The data pipeline is built on Apache Spark, producing clean Parquet feature stores consumed by both model families.

## Dataset

**FI-2010** (Ntakaris et al., 2018) — the standard public benchmark for LOB mid-price prediction.
- 5 NASDAQ Nordic stocks, 10 consecutive trading days
- ~4 million time series samples
- 10 levels of bid/ask prices and volumes (40 features per snapshot)
- 3-class target: mid-price direction (up / stationary / down)
- Prediction horizons: k = 1, 3, 5, 10 events ahead

Clone: https://github.com/zcakhaa/DeepLOB-Deep-Learning-for-Limit-Order-Books

Place raw `.npy` files under `data/raw/`.

## Stack

| Layer | Technology |
|---|---|
| Data pipeline | Apache Spark (PySpark) |
| Classical ML | Spark MLlib + XGBoost + LightGBM |
| Deep learning | PyTorch (MPS backend) |
| Feature store | Parquet |
| Evaluation | scikit-learn metrics, matplotlib |
| Trading sim | Custom (Sharpe, PnL, drawdown) |

## Project Structure

```
lob-benchmark/
├── data/
│   ├── raw/              # FI-2010 raw .npy files
│   ├── processed/        # Spark-processed Parquet files
│   └── features/         # Engineered feature sets
├── src/
│   ├── pipeline/         # Spark ingestion + preprocessing
│   │   ├── ingest.py     # Load raw data into Spark DataFrames
│   │   ├── preprocess.py # Normalisation, labelling
│   │   └── features.py   # Microstructure feature engineering
│   ├── classical/        # Spark MLlib models
│   │   ├── logistic.py
│   │   ├── xgboost.py
│   │   └── lightgbm.py
│   ├── deep/             # PyTorch MPS models
│   │   ├── dataset.py    # PyTorch Dataset + DataLoader
│   │   ├── deeplob.py    # DeepLOB architecture
│   │   ├── cnn_lstm.py   # CNN-LSTM architecture
│   │   └── transformer.py
│   ├── evaluation/       # Metrics + comparison plots
│   │   ├── metrics.py
│   │   └── plots.py
│   └── simulation/       # Trading simulation
│       └── backtest.py
├── configs/
│   ├── pipeline.yaml     # Spark + data config
│   └── models.yaml       # Hyperparameters
├── tests/
├── notebooks/            # Exploration + visualisation
├── requirements.txt
└── README.md
```

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/pipeline/ingest.py
python src/pipeline/preprocess.py
python src/pipeline/features.py

# Train classical models
python src/classical/logistic.py

# Train deep models
python src/deep/deeplob.py
```

## Results

All F1 scores are macro-averaged across three classes: Down (0), Stationary (1), Up (2).
Per-class breakdown available in the plots below.

| Model | k=1 F1 | k=3 F1 | k=5 F1 | k=10 F1 |
|---|---|---|---|---|
| Logistic Regression | 0.407 | 0.441 | 0.440 | 0.450 |
| XGBoost | - | - | - | - |
| LightGBM | - | - | - | - |
| DeepLOB | - | - | - | - |
| CNN-LSTM | - | - | - | - |
| Transformer | - | - | - | - |

### Logistic Regression - F1 by Horizon
![Logistic Regression F1](results/plots/F1_Score_by_Prediction_Horizon.png)
## References

- Ntakaris et al. (2018). Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods.
- Zhang et al. (2019). DeepLOB: Deep Learning for Limit Order Books.
