#!/usr/bin/env bash
# fetch_data.sh — verify a manually downloaded FI-2010 archive and extract
# the eight files this project uses into data/raw/.
#
# The dataset (CC BY 4.0, Ntakaris et al.) is published on Fairdata:
#   https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649
# Fairdata's download service requires a browser (it asks the browser to
# solve a challenge before downloading), so this script does not download.
# Download the dataset in a browser ("Download all"), then run:
#
#   bash fetch_data.sh <path to the downloaded .zip>
#
# Accepted input: either the Fairdata package (it contains
# published/BenchmarkDatasets/BenchmarkDatasets.zip) or BenchmarkDatasets.zip
# itself. BenchmarkDatasets.zip must match the sha256 published in the
# Fairdata metadata; each extracted file must match checksums/fi2010.sha256.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMS="$REPO_DIR/checksums/fi2010.sha256"
RAW_DIR="$REPO_DIR/data/raw"
INNER_PATH="published/BenchmarkDatasets/BenchmarkDatasets.zip"
# Fold 7 (train on days 1-7, test on days 8, 9, 10), no auction periods.
# configs/full.yaml z-scores the DecPre files itself (training-day statistics)
# and checks the result against the published z-score files; the secondary
# config (configs/published_zscore.yaml) uses the z-score files as published.
MEMBERS=(
  "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_7.txt"
  "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_7.txt"
  "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_8.txt"
  "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_9.txt"
  "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Training/Train_Dst_NoAuction_DecPre_CF_7.txt"
  "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_7.txt"
  "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_8.txt"
  "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_9.txt"
)

die() { echo "ERROR: $*" >&2; exit 1; }

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

expected_sha() { awk -v n="$1" '$2 == n { print $1 }' "$SUMS"; }

[ $# -eq 1 ] || die "usage: bash fetch_data.sh <path to downloaded zip>"
ZIP="$1"
[ -f "$ZIP" ] || die "$ZIP not found"
command -v unzip >/dev/null || die "unzip is required"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/fi2010.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

EXPECTED_ZIP_SHA="$(expected_sha BenchmarkDatasets.zip)"
echo "Checking $ZIP ..."
if [ "$(sha256_of "$ZIP")" = "$EXPECTED_ZIP_SHA" ]; then
  BENCH="$ZIP"
elif unzip -l "$ZIP" "$INNER_PATH" >/dev/null 2>&1; then
  echo "Fairdata package detected; extracting BenchmarkDatasets.zip ..."
  unzip -q -j "$ZIP" "$INNER_PATH" -d "$WORK"
  BENCH="$WORK/BenchmarkDatasets.zip"
  [ "$(sha256_of "$BENCH")" = "$EXPECTED_ZIP_SHA" ] \
    || die "BenchmarkDatasets.zip inside $ZIP does not match the published sha256"
else
  die "$ZIP is neither BenchmarkDatasets.zip (sha256 $EXPECTED_ZIP_SHA) nor a Fairdata package containing it"
fi
echo "BenchmarkDatasets.zip sha256 OK ($EXPECTED_ZIP_SHA)"

mkdir -p "$RAW_DIR"
for f in "${MEMBERS[@]}"; do
  name="$(basename "$f")"
  unzip -q -o -j "$BENCH" "$f" -d "$WORK/out"
  got="$(sha256_of "$WORK/out/$name")"
  [ "$got" = "$(expected_sha "$name")" ] || die "$name sha256 mismatch ($got)"
  mv "$WORK/out/$name" "$RAW_DIR/$name"
  echo "  $name OK"
done
echo "Done: ${#MEMBERS[@]} files in $RAW_DIR. Next: python -m src.pipeline.ingest"
