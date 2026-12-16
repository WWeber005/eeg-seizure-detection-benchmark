#!/bin/bash
set -e

DATA=${DATA:-/app/data}
BIDS=${BIDS:-$DATA/bids/tuh}
WORKERS=${WORKERS:-16}

TUSZ_CSV=$DATA/bids_tusz
NPZ=$DATA/npz_windows
FEATURES=$DATA/features/features.parquet
MODELS=$DATA/models_ours

cd "$ESL_DIR"

echo "BIDS dataset: $BIDS"
echo "Outputs: $DATA"
echo "Workers: $WORKERS"

echo
echo "=== 0/3 BIDS events.tsv -> TUSZ csv ==="
python convert_bids_to_tusz.py "$BIDS" "$TUSZ_CSV"

echo
echo "=== 1/3 Preprocessing (EDF + CSV -> NPZ) ==="
if [ -f "$NPZ/.done" ]; then
    echo "Already done, skipped"
else
    OMP_NUM_THREADS=1 python preprocess_TUHEEGSeizure.py "$TUSZ_CSV" "$NPZ" --workers "$WORKERS"
    touch "$NPZ/.done"
fi

echo
echo "=== 2/3 Feature extraction (NPZ -> parquet) ==="
if [ -f "$FEATURES" ]; then
    echo "Already done, skipped"
else
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python fxpipeline.py --root "$NPZ" --out "$FEATURES" --workers "$WORKERS" --no-progress
fi

echo
echo "=== 3/3 CatBoost training ==="
python train_catboost.py --features "$FEATURES" --esl_repo "$ESL_DIR" --out "$MODELS" --threads "$WORKERS"

echo
echo "Done. Results are in $MODELS"
