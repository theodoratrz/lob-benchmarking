#!/usr/bin/env bash
# setup_data.sh
# Downloads and extracts the FI-2010 LOB benchmark dataset
# from the DeepLOB GitHub repository.
#
# Usage:
#   bash setup_data.sh

set -euo pipefail

DATA_DIR="data/raw"
ZIP_URL="https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/raw/master/data/data.zip"
ZIP_NAME="data.zip"

mkdir -p "$DATA_DIR"

echo "========================================"
echo "  LOB Benchmark — Data Setup"
echo "========================================"
echo ""

if [ -f "$ZIP_NAME" ]; then
    echo "Found existing $ZIP_NAME — skipping download."
else
    echo "Downloading FI-2010 dataset..."
    curl -L "$ZIP_URL" -o "$ZIP_NAME"
    echo "Download complete."
fi

echo ""
echo "Extracting to $DATA_DIR..."
unzip -o "$ZIP_NAME" -d "$DATA_DIR"

echo ""
echo "Contents of $DATA_DIR:"
ls -lh "$DATA_DIR"

echo ""
echo "Done! Now run the pipeline:"
echo "  python src/pipeline/ingest.py"
echo "  python src/pipeline/preprocess.py"
echo "  python src/pipeline/features.py"