#!/bin/bash
set -e

DATA=${DATA:-/app/data}
export BIDS=${BIDS:-$DATA/bids/tuh}
export OUT=${OUT:-$DATA/lookaround_results}
export EPOCHS=${EPOCHS:-200}
export LOADER_WORKERS=${LOADER_WORKERS:-8}

# Pas de barres de progression tqdm dans les logs du RCP
export TQDM_DISABLE=1

cd "$LOOKAROUND_DIR"

echo "BIDS dataset: $BIDS"
echo "Outputs: $OUT"
echo "Epochs: $EPOCHS"

echo
echo "=== LookAroundNet: preprocessing + training + test ==="
python run.py

echo
echo "Done. Results are in $OUT"