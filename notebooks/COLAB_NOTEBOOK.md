# lob-bench — Deep Model Training Notebook

**Trains DeepLOB and CNN-LSTM across all 4 prediction horizons (k=1,3,5,10)**  
Saves checkpoints to Google Drive, evaluates, and generates benchmark plots.

---

## Cell 1: Install Dependencies

```python
!pip install -q torch pandas scikit-learn matplotlib numpy pyyaml
print("✓ Dependencies installed")
```

---

## Cell 2: Mount Google Drive & Create Checkpoint Directory

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.makedirs('/content/drive/MyDrive/lob-bench-checkpoints', exist_ok=True)
print("✓ Google Drive mounted")
print(f"Checkpoint directory: /content/drive/MyDrive/lob-bench-checkpoints")
```

---

## Cell 3: Upload & Extract Project

```python
from google.colab import files
import zipfile

print("Upload colab_upload.zip when prompted...")
uploaded = files.upload()  # Select colab_upload.zip

# Extract
with zipfile.ZipFile('/content/colab_upload.zip', 'r') as z:
    z.extractall('/content/lob-benchmarking')

import os
os.chdir('/content/lob-benchmarking')
print(f"✓ Project extracted")
print(f"Files: {os.listdir('.')[:10]}")
```

---

## Cell 4: Verify GPU & Configure Paths

```python
!nvidia-smi

import sys
sys.path.insert(0, '/content/lob-benchmarking')
print("✓ GPU verified")
print("✓ Paths configured")
```

---

## Cell 5: Load Config & Verify Data

```python
import yaml
import torch
import os

# Load config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

cfg = load_config("configs/pipeline.yaml")
cfg["deep"]["checkpoint_dir"] = "/content/drive/MyDrive/lob-bench-checkpoints"

print(f"Config loaded:")
print(f"  Checkpoint dir: {cfg['deep']['checkpoint_dir']}")
print(f"  Data dir: {cfg['data']['processed_dir']}")

# Verify Parquet data
print("\n── Verifying Parquet feature stores ──")
parquet_dir = cfg["data"]["processed_dir"] + "/deep"

missing = []
for k in [1, 3, 5, 10]:
    train_path = f"{parquet_dir}/k{k}_train"
    test_path = f"{parquet_dir}/k{k}_test"
    if not os.path.exists(train_path):
        missing.append(train_path)
    if not os.path.exists(test_path):
        missing.append(test_path)

if missing:
    print(f"❌ Missing Parquet files:")
    for p in missing:
        print(f"  {p}")
    raise FileNotFoundError("Run Spark pipeline first")
else:
    print(f"✓ All k=1,3,5,10 feature stores found")

# Verify GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✓ Using device: {device}")
```

---

## Cell 6: Load Models & Dataset

```python
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from src.deep.dataset import LOBDataset
from src.deep.deeplob import DeepLOB
from src.deep.cnn_lstm import CNNLSTM

print("✓ Models and dataset utilities loaded")
```

---

## Cell 7: Train DeepLOB (Optional)

```python
# Skip if deeplob_k1.pt, deeplob_k3.pt, deeplob_k5.pt, deeplob_k10.pt
# already exist in Google Drive

print("="*70)
print("TRAINING DeepLOB ACROSS ALL HORIZONS")
print("="*70)

from src.deep.deeplob import run as run_deeplob

for k in [1, 3, 5, 10]:
    print(f"\n── Training DeepLOB k={k} ──")
    run_deeplob(k, cfg)

print("\n✓ DeepLOB training complete. Checkpoints saved to Google Drive.")
```

---

## Cell 8: Train CNN-LSTM (Optional)

```python
# Skip if cnn_lstm_k1.pt, cnn_lstm_k3.pt, cnn_lstm_k5.pt, cnn_lstm_k10.pt
# already exist in Google Drive

print("="*70)
print("TRAINING CNN-LSTM (ABLATION STUDY)")
print("="*70)
print("CNN-LSTM validates the Inception module contribution to DeepLOB")
print("Estimated time: ~2.5 hours for all 4 horizons on T4 GPU")

from src.deep.cnn_lstm import run as run_cnn_lstm

for k in [1, 3, 5, 10]:
    print(f"\n── Training CNN-LSTM k={k} ──")
    run_cnn_lstm(k, cfg)

print("\n✓ CNN-LSTM training complete. Checkpoints saved to Google Drive.")
```

---

## Cell 9: Evaluate Checkpoints (Inference Only)

```python
# Loads trained checkpoints and runs inference on test set.
# Use this if training was split across Colab sessions.

def load_and_evaluate(model_cls, checkpoint_prefix, horizons=[1, 3, 5, 10]):
    """
    Load checkpoint for each horizon, run inference on test set, compute F1.
    
    Args:
        model_cls: DeepLOB or CNNLSTM class
        checkpoint_prefix: "deeplob" or "cnn_lstm"
        horizons: list of k values to evaluate
    
    Returns:
        {k: {0: f1_down, 1: f1_stat, 2: f1_up}, ...}
    """
    ckpt_dir = cfg["deep"]["checkpoint_dir"]
    results = {}
    
    for k in horizons:
        ckpt_path = f"{ckpt_dir}/{checkpoint_prefix}_k{k}.pt"
        
        # Check checkpoint exists
        if not os.path.exists(ckpt_path):
            print(f"❌ Missing checkpoint: {ckpt_path}")
            continue
        
        print(f"\n── {checkpoint_prefix.upper()} k={k} ──")
        
        # Load dataset & model
        ds = LOBDataset(parquet_dir, split="test", horizon=k, T=10)
        loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=False)
        
        model = model_cls(T=10).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        
        # Inference
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                preds = model(x).argmax(1).cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(y.tolist())
        
        # Compute per-class F1
        f1s = f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2], zero_division=0)
        macro_f1 = f1s.mean()
        
        results[k] = {0: round(f1s[0], 4), 1: round(f1s[1], 4), 2: round(f1s[2], 4)}
        
        print(f"  Down={f1s[0]:.4f}  Stat={f1s[1]:.4f}  Up={f1s[2]:.4f}  Macro={macro_f1:.4f}")
    
    return results


# Evaluate both models
print("Evaluating DeepLOB...")
deeplob_results = load_and_evaluate(DeepLOB, "deeplob")

print("\n\nEvaluating CNN-LSTM...")
cnn_lstm_results = load_and_evaluate(CNNLSTM, "cnn_lstm")
```

---

## Cell 10: Generate Individual Model Plots

```python
# Plot per-model F1 trends across horizons

from src.evaluation.plots import plot_f1_by_horizon

print("="*70)
print("GENERATING INDIVIDUAL MODEL PLOTS")
print("="*70)

if deeplob_results:
    plot_f1_by_horizon(deeplob_results, "DeepLOB_F1_by_Horizon")
    print("✓ Saved results/plots/DeepLOB_F1_by_Horizon.png")

if cnn_lstm_results:
    plot_f1_by_horizon(cnn_lstm_results, "CNN_LSTM_F1_by_Horizon")
    print("✓ Saved results/plots/CNN_LSTM_F1_by_Horizon.png")
```

---

## Cell 11: Generate Benchmark Comparison Plots

```python
# Combines deep learning results with classical ML to produce:
#   - metrics_heatmap.png (4-panel: Down/Stat/Up/Macro)
#   - macro_f1_by_horizon.png (line chart)
#   - metrics.csv (raw data)

from src.evaluation.metrics import main as generate_metrics

print("="*70)
print("GENERATING BENCHMARK COMPARISON PLOTS")
print("="*70)

# All results: classical ML + deep learning
results = {
    "Logistic": {
        1:  {0: 0.2780, 1: 0.6480, 2: 0.2930},
        3:  {0: 0.3080, 1: 0.6790, 2: 0.3450},
        5:  {0: 0.3300, 1: 0.6250, 2: 0.3650},
        10: {0: 0.3570, 1: 0.5590, 2: 0.3960},
    },
    "XGBoost": {
        1:  {0: 0.4280, 1: 0.7900, 2: 0.4250},
        3:  {0: 0.5590, 1: 0.8460, 2: 0.5560},
        5:  {0: 0.5250, 1: 0.7940, 2: 0.5220},
        10: {0: 0.5060, 1: 0.7010, 2: 0.5010},
    },
    "LightGBM": {
        1:  {0: 0.4240, 1: 0.7640, 2: 0.4210},
        3:  {0: 0.5570, 1: 0.8260, 2: 0.5500},
        5:  {0: 0.5280, 1: 0.7640, 2: 0.5210},
        10: {0: 0.5100, 1: 0.6520, 2: 0.5030},
    },
    "CNN-LSTM": cnn_lstm_results,
    "DeepLOB": deeplob_results,
}

# Validate data
for model, horizons in results.items():
    if not horizons:
        print(f"⚠ Warning: No results for {model}")

print("\nGenerating comparison plots...")
df = generate_metrics(results)

print("\n" + "="*70)
print("✓ BENCHMARK COMPLETE")
print("="*70)
print("Files generated:")
print("  - results/metrics.csv")
print("  - results/plots/metrics_heatmap.png")
print("  - results/plots/macro_f1_by_horizon.png")
```

---

## Cell 12: Download Results

```python
from google.colab import files

print("="*70)
print("DOWNLOADING RESULTS")
print("="*70)

# Individual model plots
print("\nDownloading individual model plots...")
files.download('results/plots/DeepLOB_F1_by_Horizon.png')
files.download('results/plots/CNN_LSTM_F1_by_Horizon.png')

# Benchmark plots
print("\nDownloading benchmark comparison plots...")
files.download('results/plots/metrics_heatmap.png')
files.download('results/plots/macro_f1_by_horizon.png')
files.download('results/metrics.csv')

print("\n✓ All files downloaded!")
```

---

## Cell 13: Summary

```python
print("\n" + "="*70)
print("NOTEBOOK COMPLETE")
print("="*70)
print("""
What was done:
  ✓ Dependencies installed
  ✓ Google Drive mounted
  ✓ Project extracted and configured
  ✓ GPU verified (CUDA available)
  ✓ Parquet data verified
  ⊘ DeepLOB trained (run Cell 7 to execute)
  ⊘ CNN-LSTM trained (run Cell 8 to execute)
  ✓ Checkpoints evaluated
  ✓ Individual model plots generated
  ✓ Benchmark comparison plots generated
  ✓ Results downloaded

Key outputs:
  - metrics_heatmap.png (4-panel visualization)
  - macro_f1_by_horizon.png (line chart)
  - metrics.csv (raw results)
  - DeepLOB_F1_by_Horizon.png (individual plot)
  - CNN_LSTM_F1_by_Horizon.png (individual plot)

Next steps:
  1. Push updated README, metrics.py to GitHub
  2. Commit new plots and CSV
  3. Update repo documentation
""")
```

---

## Usage Instructions

1. **Create new Colab notebook** (colab.research.google.com)
2. **Copy-paste each cell** into separate Colab cells in order
3. **Cells 7–8 are optional**: Only run if you need to (re)train models
4. **Cells 9–13 always run**: These evaluate checkpoints and generate plots
5. **Download outputs** from Cell 12

---

## Notes

- Classical ML models (Logistic, XGBoost, LightGBM) are trained separately via `src/classical/*.py` (PySpark on CPU)
- This notebook trains **PyTorch models only** (DeepLOB, CNN-LSTM)
- All checkpoints are saved to Google Drive for persistence across Colab session resets
- Evaluation (Cell 9) runs inference only — no backprop, uses `torch.no_grad()`
- Benchmark comparison requires classical ML results to be pre-computed and hardcoded (Cell 11)
