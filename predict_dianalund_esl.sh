#!/bin/bash
set -eo pipefail

BIDS=${BIDS:-/ro/szcore/bids/dianalund}
WORK=${WORK:-/scratch/esl_dianalund}
OUT=${OUT:-/scratch/predictions_dianalund}
WORKERS=${WORKERS:-8}

cd "$ESL_DIR"

echo "=== 1/4 BIDS events.tsv -> TUSZ csv ==="
python convert_bids_to_tusz.py "$BIDS" "$WORK/bids_tusz" > /dev/null

echo "=== 2/4 Preprocessing (EDF -> NPZ) ==="
if [ -f "$WORK/npz_windows/.done" ]; then
    echo "Already done, skipped"
else
    NOTCH_HZ=50 OMP_NUM_THREADS=1 python preprocess_TUHEEGSeizure.py "$WORK/bids_tusz" "$WORK/npz_windows" --workers "$WORKERS"
    touch "$WORK/npz_windows/.done"
fi

echo "=== 3/4 Feature extraction (NPZ -> parquet) ==="
if [ -f "$WORK/features.parquet" ]; then
    echo "Already done, skipped"
else
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python fxpipeline.py --root "$WORK/npz_windows" --out "$WORK/features.parquet" --workers "$WORKERS" --no-progress
fi

echo "=== 4/4 CatBoost predictions ==="
python predict_catboost.py --features "$WORK/features.parquet" --models_dir /scratch/esl/models_ours --out "$OUT/catboost_ours.csv"
python predict_catboost.py --features "$WORK/features.parquet" --models_dir "$ESL_DIR/models" --out "$OUT/catboost_authors.csv"

echo "Done. Predictions are in $OUT"
