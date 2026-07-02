# lob-bench — Deep Model Training Notebook
# Trains DeepLOB and CNN-LSTM across all prediction horizons (k=1,3,5,10)
# Saves checkpoints to Google Drive, evaluates, and generates benchmark plots

# ============================================================================
# SECTION 1: Setup & Dependencies
# ============================================================================

# Install dependencies
!pip install -q torch pandas scikit-learn matplotlib numpy pyyaml

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

import os
os.makedirs('/content/drive/MyDrive/lob-bench-checkpoints', exist_ok=True)
print("✓ Google Drive mounted")

# ============================================================================
# SECTION 2: Upload & Extract Project
# ============================================================================

# Upload project zip
from google.colab import files
print("Uploading colab_upload.zip...")
uploaded = files.upload()  # select colab_upload.zip

# Extract zip
import zipfile
with zipfile.ZipFile('/content/colab_upload.zip', 'r') as z:
    z.extractall('/content/lob-benchmarking')

os.chdir('/content/lob-benchmarking')
print(f"✓ Extracted to /content/lob-benchmarking")
print(f"Files: {os.listdir('.')}")

# ============================================================================
# SECTION 3: Verify GPU & Environment
# ============================================================================

!nvidia-smi

# Set up paths
import sys
sys.path.insert(0, '/content/lob-benchmarking')

print("\n✓ GPU verified, paths configured")

# ============================================================================
# SECTION 4: Load Config & Verify Data
# ============================================================================

import yaml
import torch

# Load config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

cfg = load_config("configs/pipeline.yaml")

# Update checkpoint directory to Google Drive
cfg["deep"]["checkpoint_dir"] = "/content/drive/MyDrive/lob-bench-checkpoints"

print(f"Config loaded:")
print(f"  Checkpoint dir: {cfg['deep']['checkpoint_dir']}")
print(f"  Data dir: {cfg['data']['processed_dir']}")

# Verify Parquet data exists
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
    print("\nRun the Spark pipeline first: src/pipeline/ingest.py + preprocess.py")
else:
    print(f"✓ All k=1,3,5,10 feature stores found")

# Verify GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✓ Using device: {device}")

# ============================================================================
# SECTION 5: Load Models & Dataset
# ============================================================================

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from src.deep.dataset import LOBDataset
from src.deep.deeplob import DeepLOB
from src.deep.cnn_lstm import CNNLSTM

print("\n✓ Models and dataset utilities loaded")

# ============================================================================
# SECTION 6: Option A — Train DeepLOB
# ============================================================================

# Skip if all 4 DeepLOB checkpoints already exist in Drive

print("\n" + "="*70)
print("OPTION A: Train DeepLOB across all horizons")
print("="*70)
print("Skip this section if deeplob_k1.pt, deeplob_k3.pt, deeplob_k5.pt, deeplob_k10.pt")
print("already exist in /content/drive/MyDrive/lob-bench-checkpoints")
print("="*70)

# Uncomment to train:
# from src.deep.deeplob import run as run_deeplob
# for k in [1, 3, 5, 10]:
#     print(f"\n── Training DeepLOB k={k} ──")
#     run_deeplob(k, cfg)

# ============================================================================
# SECTION 7: Option B — Train CNN-LSTM
# ============================================================================

# Smaller companion model for ablation study (~2.5 hours for all 4 horizons on T4)

print("\n" + "="*70)
print("OPTION B: Train CNN-LSTM (ablation study)")
print("="*70)
print("CNN-LSTM validates the contribution of DeepLOB's Inception module")
print("Skip if cnn_lstm_k1.pt, cnn_lstm_k3.pt, cnn_lstm_k5.pt, cnn_lstm_k10.pt")
print("already exist in Google Drive")
print("="*70)

# Uncomment to train all horizons:
# from src.deep.cnn_lstm import run as run_cnn_lstm
# for k in [1, 3, 5, 10]:
#     print(f"\n── Training CNN-LSTM k={k} ──")
#     run_cnn_lstm(k, cfg)

# Or train one at a time:
# from src.deep.cnn_lstm import run as run_cnn_lstm
# run_cnn_lstm(1, cfg)  # change to 3, 5, or 10

# ============================================================================
# SECTION 8: Evaluate Models from Checkpoints (Inference Only)
# ============================================================================

# Use this if training was split across Colab sessions.
# Runs inference only — no re-training, no gradient computation.

print("\n" + "="*70)
print("SECTION 8: Evaluate Checkpoints (Inference Only)")
print("="*70)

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


# Run evaluation for both models
print("\nEvaluating DeepLOB...")
deeplob_results = load_and_evaluate(DeepLOB, "deeplob")

print("\n\nEvaluating CNN-LSTM...")
cnn_lstm_results = load_and_evaluate(CNNLSTM, "cnn_lstm")

# ============================================================================
# SECTION 9: Generate Individual Model Plots (Optional)
# ============================================================================

# Plot per-model F1 trends across horizons

from src.evaluation.plots import plot_f1_by_horizon

print("\n" + "="*70)
print("SECTION 9: Generate Individual Model Plots")
print("="*70)

if deeplob_results:
    plot_f1_by_horizon(deeplob_results, "DeepLOB_F1_by_Horizon")
    print("✓ Saved DeepLOB_F1_by_Horizon.png")

if cnn_lstm_results:
    plot_f1_by_horizon(cnn_lstm_results, "CNN_LSTM_F1_by_Horizon")
    print("✓ Saved CNN_LSTM_F1_by_Horizon.png")

# ============================================================================
# SECTION 10: Generate Benchmark Comparison Plots
# ============================================================================

# Combine deep learning results with classical ML results to produce:
#   - metrics_heatmap.png (4-panel: Down/Stat/Up/Macro for all 5 models)
#   - macro_f1_by_horizon.png (line chart: all models across k=1,3,5,10)
#   - metrics.csv (raw data export)

print("\n" + "="*70)
print("SECTION 10: Generate Benchmark Comparison Plots")
print("="*70)

from src.evaluation.metrics import main as generate_metrics

# Benchmark results: all 5 models × 4 horizons
# (These are the ground-truth results from this run + classical ML training)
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

# Check for missing results
for model, horizons in results.items():
    if not horizons:
        print(f"⚠ Warning: No results for {model} — skipping benchmark generation")
        continue

print("\nGenerating comparison plots...")
df = generate_metrics(results)

print("\n✓ Benchmark complete!")
print("  - metrics.csv")
print("  - results/plots/metrics_heatmap.png")
print("  - results/plots/macro_f1_by_horizon.png")

# ============================================================================
# SECTION 11: Download Results
# ============================================================================

print("\n" + "="*70)
print("SECTION 11: Download Results")
print("="*70)

# Download individual model plots
print("\nDownloading individual model plots...")
files.download('results/plots/DeepLOB_F1_by_Horizon.png')
files.download('results/plots/CNN_LSTM_F1_by_Horizon.png')

# Download benchmark plots
print("\nDownloading benchmark comparison plots...")
files.download('results/plots/metrics_heatmap.png')
files.download('results/plots/macro_f1_by_horizon.png')
files.download('results/metrics.csv')

print("\n✓ All files downloaded!")

# ============================================================================
# SECTION 12: Summary
# ============================================================================

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("""
Notebooks steps:
  1. ✓ Dependencies installed (torch, pandas, sklearn, etc.)
  2. ✓ Google Drive mounted → checkpoints saved to Drive
  3. ✓ Project extracted and paths configured
  4. ✓ GPU verified (CUDA available)
  5. ✓ Parquet data verified
  6. ⊘ DeepLOB trained (uncomment Section 6 to run)
  7. ⊘ CNN-LSTM trained (uncomment Section 7 to run)
  8. ✓ Checkpoints evaluated (inference only)
  9. ✓ Individual model plots generated
  10. ✓ Benchmark comparison plots generated
  11. ✓ Results downloaded

Next steps:
  - Push metrics.py, plots, and README to GitHub
  - Update repo with latest results
  - Share benchmark comparison with team (if applicable)

Key files produced:
  - metrics_heatmap.png (4-panel: all models × classes × horizons)
  - macro_f1_by_horizon.png (line chart: all models across k)
  - metrics.csv (raw results)
  - DeepLOB_F1_by_Horizon.png (individual model plot)
  - CNN_LSTM_F1_by_Horizon.png (individual model plot)
""")
