#!/bin/bash
set -eo pipefail

BIDS=${BIDS:-/ro/szcore/bids/dianalund}
OUT=${OUT:-/scratch/predictions_dianalund}
WORKERS=${WORKERS:-8}
NOTCH=${NOTCH:-50}

ORIGINAL=$(ls /scratch/lookaround/lookaround_results/lookaroundnet_*.pt | tail -1)
MODIFIED=/app/lookaroundnet-modified/checkpoints/best_model.pt

cd "$LOOKAROUND_DIR"
python predict_lookaround.py --bids "$BIDS" --out "$OUT" \
    --original "$ORIGINAL" --modified "$MODIFIED" \
    --notch "$NOTCH" --workers "$WORKERS" 2>&1 | grep --line-buffered -v "filter_length\|eeg_filtered"

echo "Done. Predictions are in $OUT"
