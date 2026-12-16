import argparse
import os

import numpy as np
import pandas as pd

from infer import add_temporal_context_features, load_models, predict_ensemble_proba

parser = argparse.ArgumentParser()
parser.add_argument("--features", required=True)
parser.add_argument("--models_dir", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_parquet(args.features)
df = add_temporal_context_features(df, k=7, group_col="file_id")
df = df.reset_index(drop=True)

base_features = open(os.path.join(args.models_dir, "feature_cols_base.txt")).read().split()
full_features = open(os.path.join(args.models_dir, "feature_cols_full.txt")).read().split()

# same cleaning as in train_catboost.py
X_base = df[base_features].astype(np.float32).replace([np.inf, -np.inf], np.nan).values
X_full = df[full_features].astype(np.float32).replace([np.inf, -np.inf], np.nan).values

prob_base = predict_ensemble_proba(load_models(args.models_dir, 2, 10, "cb_base"), X_base)
prob_full = predict_ensemble_proba(load_models(args.models_dir, 2, 10, "cb_full"), X_full)
prob_sens = predict_ensemble_proba(load_models(args.models_dir, 1, 10, "cb_sens"), X_full)

df["probability"] = (prob_base + prob_full + prob_sens) / 3

os.makedirs(os.path.dirname(args.out), exist_ok=True)
df[["file_id", "start_sec", "end_sec", "probability"]].to_csv(args.out, index=False, float_format="%.5f")
print(f"{len(df)} windows from {df['file_id'].nunique()} recordings -> {args.out}")
