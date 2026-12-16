# -*- coding: utf-8 -*-

# =============================================================================
# This code is released for the publication:
#
#   "A Transparent AI Assurance and Benchmarking Framework for EEG Seizure
#    Detection on TUSZ Seeded with a Reproducible Gradient-Boosting Ensemble"
#
# License:
#   This repository is licensed as described in the GitHub project. See the
#   LICENSE file in the repository root.
#
# Citation / attribution requirement:
#    If you use this code (in whole or in part), please cite the main publication above.
#
# =============================================================================

"""
Patient-grouped K-fold CatBoost ensemble

Modes:
  
  - INFER:
        * Load saved models + feature_cols (+ best_threshold if present)
        * Load new feature file
        * Compute ensemble probabilities
        * If labels present:
              - print window-level metrics (0.5 + best_thr)
              - event-level summary + per-file metrics
          Else:
              - output probs + predicted events only (no GT metrics)

Requires: catboost, pandas, numpy, scikit-learn

python3 infer.py \
  --mode infer \
  --infer_path ./pipeline.parquet \
  --models_dir ./models \
  --splits 10 \
  --results_dir ./results

"""

import os
import re
import sys
import gc
import json
import math
from math import isnan
import argparse
import numpy as np
import pandas as pd
import datetime as dt
from contextlib import contextmanager
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils import resample
import joblib

# ---- CatBoost ----
try:
    from catboost import CatBoostClassifier, Pool
except ImportError as e:
    raise ImportError("CatBoost not found. Install with: pip install catboost") from e

# =============================================================================
# ============================= CONFIG ========================================
TARGET_COL          = "label"
META_COLS           = ["file_id", "win_idx", "start_sec", "end_sec"]

N_SPLITS            = 10          # fixed: 10-fold CV
N_REPEATS           = 2           # fixed: 2 repeated CV runs
RANDOM_STATE        = 42
MODELS_DIR          = "models"

# Event post-processing config
SMOOTH_SEC             = 30.0
DILATE_SEC             = 20.0
MERGE_GAP_SEC          = 40.0
MIN_EVENT_OVERLAP_SEC  = 10.0
MIN_PRED_EVENT_SEC     = 10.0
SAVE_EVENT_TABLES      = True
# ========================== I/O + LOGGING ====================================
@contextmanager
def tee_stdout(filepath: str, mode: str = "w", also_stderr: bool = True):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    f = open(filepath, mode, encoding="utf-8")

    class _Tee:
        def __init__(self, original, twin):
            self.original = original
            self.twin = twin
        def write(self, data):
            self.twin.write(data)
            self.original.write(data)
        def flush(self):
            self.twin.flush()
            self.original.flush()

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(old_out, f)
    if also_stderr:
        sys.stderr = _Tee(old_err, f)
    try:
        yield
    finally:
        sys.stdout = old_out
        if also_stderr:
            sys.stderr = old_err
        f.close()

def _load_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".feather":
        return pd.read_feather(path)
    if ext in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file type: {path}")

def _clean_for_json(obj):
    """
    Recursively convert numpy scalars/arrays to Python types
    so json.dump won't choke.
    """
    import numpy as np

    if isinstance(obj, dict):
        return {k: _clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_clean_for_json(v) for v in obj]
    elif isinstance(obj, tuple):
        return [_clean_for_json(v) for v in obj]  # JSON will store as list
    elif isinstance(obj, (np.integer, np.int_, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

def add_temporal_context_features(df: pd.DataFrame,
                                  k: int = 7,
                                  group_col: str = "file_id") -> pd.DataFrame:
    """
    Add symmetric ±k-window context & temporal-change features per numeric column.

    For each numeric base feature f (excluding META):
      Local window stats over [i-k, ..., i+k] (centered):
        - f_ctx_mean_pm{k}, f_ctx_min_pm{k}, f_ctx_max_pm{k}, f_ctx_std_pm{k}
        - f_ctx_range_pm{k} = max - min
        - f_ctx_z_pm{k}     = (f - mean) / (std + 1e-6)

      Temporal change features (per-file, ordered by start_sec then win_idx):
        - f_d1_rate         : first derivative ( (f_i - f_{i-1}) / Δt_prev )
        - f_d2_rate         : second derivative via central 2nd diff / median_stride^2
        - f_d1_mean_pm{k}   : rolling mean of f_d1_rate over ±k
        - f_d1_std_pm{k}    : rolling std of f_d1_rate over ±k
        - f_long_slope_pm{k}: long-baseline slope across ±k
                               ( f_{i+k} - f_{i-k} ) / ( t_{i+k} - t_{i-k} )

    Notes
    -----
    * Grouped by `group_col` (default file_id); no cross-file leakage.
    * Ordered by start_sec (then win_idx if present).
    * Diffs use actual wall-clock deltas (seconds) from start_sec.
    * All NaN-safe: if a denominator ≤ 0 or missing, result is NaN.
    * New columns are NOT in META_COLS so they’re auto-picked by _pick_feature_columns().
    """
    if df is None or df.empty:
        return df
    if group_col not in df.columns or "start_sec" not in df.columns:
        return df  # not a windowed table

    # Work on a copy once.
    df_base = df.copy()

    # Exclude meta columns from feature generation
    meta = {
        group_col,
        "patient_id",
        "win_idx",
        "start_sec",
        "end_sec",
        "label",
        "win_start_unix",
        "win_end_unix",
        "__file__",
    }

    base_feat_cols = [
        c for c in df_base.columns
        if c not in meta and np.issubdtype(df_base[c].dtype, np.number)
    ]
    if not base_feat_cols:
        return df_base

    # Sort within each file by time (stable)
    sort_cols = [group_col, "start_sec"]
    if "win_idx" in df_base.columns:
        sort_cols.append("win_idx")
    df_sorted = df_base.sort_values(sort_cols, kind="mergesort")

    window = 2 * int(k) + 1
    if window < 1:
        return df_sorted

    # Grouped helpers (by file)
    grouped = df_sorted.groupby(group_col, sort=False)

    # ---- Time deltas (seconds) and stride stats (computed ONCE) -------------
    t = df_sorted["start_sec"].astype(float)
    t_prev = grouped["start_sec"].shift(1).astype(float)
    t_next = grouped["start_sec"].shift(-1).astype(float)
    dt_prev = (t - t_prev)
    dt_next = (t_next - t)
    dt_central = (t_next - t_prev)

    # Per-file median stride (used to normalize the 2nd derivative)
    # (returns a Series aligned to df_sorted.index)
    def _median_stride(s: pd.Series) -> float:
        arr = s.values.astype(float)
        if arr.size < 2:
            return np.nan
        d = np.diff(arr)
        d = d[d > 0]
        return float(np.median(d)) if d.size else np.nan

    med_stride = grouped["start_sec"].transform(_median_stride)
    med_stride_sq = med_stride * med_stride

    # Long-baseline times for ±k slope
    t_pk = grouped["start_sec"].shift(k).astype(float)
    t_nk = grouped["start_sec"].shift(-k).astype(float)
    dt_long = (t_nk - t_pk)

    # Build all new columns in-memory, then concat once to avoid fragmentation
    ctx_data = {}

    for c in base_feat_cols:
        s = df_sorted[c].astype(float)

        # ---------- Centered rolling stats over ±k ----------
        roll = grouped[c].rolling(window=window, center=True, min_periods=1)
        mean_arr = roll.mean().reset_index(level=0, drop=True).astype(np.float32).values
        min_arr  = roll.min().reset_index(level=0, drop=True).astype(np.float32).values
        max_arr  = roll.max().reset_index(level=0, drop=True).astype(np.float32).values
        std_arr  = roll.std(ddof=0).reset_index(level=0, drop=True).astype(np.float32).values

        ctx_data[f"{c}_ctx_mean_pm{k}"]  = mean_arr
        ctx_data[f"{c}_ctx_min_pm{k}"]   = min_arr
        ctx_data[f"{c}_ctx_max_pm{k}"]   = max_arr
        ctx_data[f"{c}_ctx_std_pm{k}"]   = std_arr
        ctx_data[f"{c}_ctx_range_pm{k}"] = (max_arr - min_arr).astype(np.float32)

        # z-score using centered stats; guard against tiny std
        z = (s.values - mean_arr) / (std_arr + 1e-6)
        ctx_data[f"{c}_ctx_z_pm{k}"] = z.astype(np.float32)

        # ---------- First derivative (per second), using previous timestamp ----------
        s_prev = grouped[c].shift(1).astype(float)
        d1 = (s - s_prev) / np.where(dt_prev > 0, dt_prev, np.nan)
        d1 = d1.astype(float)

        # Rolling stats for d1 over ±k
        d1_series = pd.Series(d1.values, index=df_sorted.index)
        roll_d1 = d1_series.groupby(df_sorted[group_col], sort=False)\
                           .rolling(window=window, center=True, min_periods=1)
        ctx_data[f"{c}_d1_rate"]        = d1_series.astype(np.float32).values
        ctx_data[f"{c}_d1_mean_pm{k}"]  = roll_d1.mean().reset_index(level=0, drop=True).astype(np.float32).values
        ctx_data[f"{c}_d1_std_pm{k}"]   = roll_d1.std(ddof=0).reset_index(level=0, drop=True).astype(np.float32).values

        # ---------- Second derivative (approx.) ----------
        s_next = grouped[c].shift(-1).astype(float)
        # central 2nd diff normalized by median stride^2
        num2 = (s_next - 2.0 * s + s_prev)
        d2 = num2 / np.where(med_stride_sq > 0, med_stride_sq, np.nan)
        ctx_data[f"{c}_d2_rate"] = d2.astype(np.float32).values

        # ---------- Long-baseline slope across ±k neighbors ----------
        s_pk = grouped[c].shift(k).astype(float)
        s_nk = grouped[c].shift(-k).astype(float)
        long_slope = (s_nk - s_pk) / np.where(dt_long > 0, dt_long, np.nan)
        ctx_data[f"{c}_long_slope_pm{k}"] = long_slope.astype(np.float32).values

    # Assemble once -> no fragmentation warnings
    ctx_df = pd.DataFrame(ctx_data, index=df_sorted.index)
    df_out = pd.concat([df_sorted, ctx_df], axis=1)

    # Restore original row order
    df_out = df_out.sort_index()
    return df_out

def _ensure_binary_labels(y: np.ndarray):
    y = np.asarray(y).astype(int)
    uniq = np.unique(y)
    if not set(uniq).issubset({0, 1}):
        raise ValueError(f"Expected binary labels 0/1. Got {uniq}")
    return y
# ============================= METRICS =======================================
def _safe_auc_roc(y_true, y_prob):
    try:
        return roc_auc_score(y_true, y_prob)
    except Exception:
        return np.nan

def _safe_auprc(y_true, y_prob):
    try:
        return average_precision_score(y_true, y_prob)
    except Exception:
        return np.nan

def _metrics_from_preds(y_true, y_prob, threshold=0.5) -> dict:
    y_true = _ensure_binary_labels(y_true)
    y_prob = np.asarray(y_prob, float)
    thr = float(threshold)
    y_pred = (y_prob >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    out = {
        "threshold": thr,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) == 2 else np.nan,
        "sensitivity_recall_pos": sensitivity,
        "specificity_tnr": specificity,
        "auroc": _safe_auc_roc(y_true, y_prob),
        "auprc": _safe_auprc(y_true, y_prob),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return out

def _pretty_print_block(title: str, metrics: dict):
    print(f"\n=== {title} ===")
    keys = [
        "threshold","accuracy","precision_macro","precision_weighted",
        "recall_macro","recall_weighted","f1_macro","f1_weighted",
        "sensitivity_recall_pos","specificity_tnr",
        "balanced_accuracy","mcc","auroc","auprc","tp","tn","fp","fn"
    ]
    df = pd.DataFrame([{k: metrics.get(k, np.nan) for k in keys}])
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
        print(df.to_string(index=False))
# ====================== EVENT POST-PROCESSING HELPERS ========================
def _estimate_stride_seconds(df: pd.DataFrame) -> float:
    diffs = []
    for _, g in df.groupby("file_id", sort=False):
        s = np.sort(g["start_sec"].values.astype(float))
        d = np.diff(s)
        d = d[d > 0]
        if d.size:
            diffs.append(np.median(d))
    return float(np.median(diffs)) if diffs else 15.0

def _moving_average_same(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, float)
    n = x.size
    if n == 0:
        return x
    k = int(k)
    if k <= 1:
        return x.copy()
    k = min(k, n)
    if k % 2 == 0:
        k += 1 if (k + 1) <= n else -1
    kernel = np.ones(k, float) / k
    return np.convolve(x, kernel, mode="same")

def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask, int)
    n = m.size
    if n == 0 or radius <= 0:
        return m.copy()
    k = 2 * int(radius) + 1
    k = min(k, n)
    if k % 2 == 0:
        k -= 1
    if k < 1:
        k = 1
    conv = np.convolve(m, np.ones(k, int), mode="same")
    return (conv > 0).astype(int)

def _merge_intervals(intervals, max_gap_sec=0.0):
    if not intervals:
        return []
    intervals = sorted((float(s), float(e)) for s, e in intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + max_gap_sec:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]

def _mask_to_intervals(starts, ends, mask, max_gap_sec=0.0):
    starts = np.asarray(starts, float)
    ends   = np.asarray(ends,   float)
    mask   = np.asarray(mask,   int)
    n = int(min(starts.size, ends.size, mask.size))
    if n == 0:
        return []
    starts, ends, mask = starts[:n], ends[:n], mask[:n]
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    raw = [(float(starts[i]), float(ends[i])) for i in idx]
    return _merge_intervals(raw, max_gap_sec=max_gap_sec)

def _overlap_dur(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

def _interval_union_duration(intervals):
    return sum(max(0.0, e - s) for s, e in intervals)

def _interval_overlap_duration(A, B):
    i, j, tot = 0, 0, 0.0
    A = sorted(A)
    B = sorted(B)
    while i < len(A) and j < len(B):
        s = max(A[i][0], B[j][0])
        e = min(A[i][1], B[j][1])
        if e > s:
            tot += (e - s)
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return tot

def _first_overlap_time(gt, preds):
    for ps, pe in sorted(preds):
        if pe < gt[0]:
            continue
        if ps > gt[1]:
            break
        return max(ps, gt[0]) - gt[0]
    for ps, pe in sorted(preds):
        if ps <= gt[0] <= pe:
            return 0.0
    return np.nan

def postprocess_and_event_report(df_split: pd.DataFrame,
                                 probs: np.ndarray,
                                 split_name: str,
                                 thr: float,
                                 smooth_sec: float = SMOOTH_SEC,
                                 dilate_sec: float = DILATE_SEC,
                                 merge_gap_sec: float = MERGE_GAP_SEC,
                                 min_event_overlap_sec: float = MIN_EVENT_OVERLAP_SEC,
                                 min_pred_event_sec: float = MIN_PRED_EVENT_SEC,
                                 save_prefix: str | None = None):
    """
    With GT labels. Prints:
      1) event-level summary
      2) per-file metrics
    """
    required = {"file_id", "start_sec", "end_sec", "label"}
    if not required.issubset(df_split.columns):
        missing = required - set(df_split.columns)
        raise ValueError(f"{split_name}: missing columns {sorted(missing)}")
    if len(df_split) != len(probs):
        raise ValueError(f"{split_name}: probs must align with df_split.")

    probs = np.asarray(probs, float)

    per_file_rows = []
    pred_dump = []
    gt_dump = []

    smoothed_all = np.zeros_like(probs, float)
    predmask_all = np.zeros_like(probs, int)

    def _mask_from_intervals(starts_arr, ends_arr, intervals):
        if not intervals:
            return np.zeros_like(starts_arr, int)
        out = np.zeros_like(starts_arr, int)
        for i, (ws, we) in enumerate(zip(starts_arr, ends_arr)):
            for ps, pe in intervals:
                if not (we <= ps or ws >= pe):
                    out[i] = 1
                    break
        return out

    for fid, g in df_split.groupby("file_id", sort=False):
        idx = g.index.values
        g_local = g.reset_index(drop=False)

        starts = g_local["start_sec"].values.astype(float)
        ends   = g_local["end_sec"].values.astype(float)
        labs   = g_local["label"].values.astype(int)
        file_p = probs[idx]

        order = np.argsort(starts)
        starts_s = starts[order]
        ends_s   = ends[order]
        labs_s   = labs[order]
        p_sorted = file_p[order]

        stride = _estimate_stride_seconds(
            pd.DataFrame({"file_id": [fid]*len(starts_s),
                          "start_sec": starts_s})
        )
        stride = max(stride, 1e-6)

        k = int(round(smooth_sec / stride))
        smoothed = _moving_average_same(p_sorted, max(1, k))

        pred = (smoothed >= float(thr)).astype(int)

        radius = int(math.ceil(dilate_sec / stride))
        pred = _dilate_mask(pred, radius)

        pred_intervals_raw = _mask_to_intervals(starts_s, ends_s, pred, max_gap_sec=merge_gap_sec)

        if min_pred_event_sec and min_pred_event_sec > 0:
            pred_intervals = [(s, e) for (s, e) in pred_intervals_raw
                              if (e - s) >= float(min_pred_event_sec)]
        else:
            pred_intervals = pred_intervals_raw

        pred_mask = _mask_from_intervals(starts_s, ends_s, pred_intervals)

        gt_intervals = _mask_to_intervals(starts_s, ends_s, (labs_s == 1), max_gap_sec=0.0)

        dur_sec = float(ends_s.max() - starts_s.min()) if len(starts_s) else 0.0
        dur_h = dur_sec / 3600.0 if dur_sec > 0 else np.nan
        n_gt = len(gt_intervals)
        n_pred = len(pred_intervals)

        gt_cov = []
        latencies = []
        detected = 0

        for gt in gt_intervals:
            ov = 0.0
            for pr in pred_intervals:
                ov += _overlap_dur(gt, pr)
            cov = ov / max(1e-9, (gt[1] - gt[0]))
            gt_cov.append(cov)

            if any(_overlap_dur(gt, pr) >= float(min_event_overlap_sec) for pr in pred_intervals):
                detected += 1
                lat = _first_overlap_time(gt, pred_intervals)
                latencies.append(lat)

        n_fa = 0
        for pr in pred_intervals:
            if all(_overlap_dur(pr, gt) <= 0.0 for gt in gt_intervals):
                n_fa += 1

        pred_pos_time = _interval_union_duration(pred_intervals)
        gt_pos_time   = _interval_union_duration(gt_intervals)
        overlap_time  = _interval_overlap_duration(pred_intervals, gt_intervals)

        ppv_time    = (overlap_time / pred_pos_time) if pred_pos_time > 0 else np.nan
        recall_time = (overlap_time / gt_pos_time)   if gt_pos_time > 0 else np.nan
        sens_events = (detected / n_gt) if n_gt > 0 else np.nan
        fa_per_hour = (n_fa / dur_h) if (dur_h and np.isfinite(dur_h)) else np.nan

        lat_arr = np.array([v for v in latencies if np.isfinite(v)], float)
        lat_mean = float(np.nanmean(lat_arr)) if lat_arr.size else np.nan
        lat_med  = float(np.nanmedian(lat_arr)) if lat_arr.size else np.nan

        per_file_rows.append(dict(
            file_id=str(fid),
            duration_h=dur_h,
            n_gt=n_gt,
            n_pred=n_pred,
            n_detected=detected,
            n_fa=n_fa,
            sens_events=sens_events,
            fa_per_hour=fa_per_hour,
            overlap_cov_mean=float(np.nanmean(gt_cov)) if gt_cov else np.nan,
            overlap_cov_median=float(np.nanmedian(gt_cov)) if gt_cov else np.nan,
            ppv_time=ppv_time,
            recall_time=recall_time,
            latency_mean_s=lat_mean,
            latency_median_s=lat_med,
            pred_pos_time_min=pred_pos_time / 60.0,
            gt_pos_time_min=gt_pos_time / 60.0,
        ))

        for s, e in pred_intervals:
            pred_dump.append({"file_id": fid, "pred_start_sec": s, "pred_end_sec": e})
        for s, e in gt_intervals:
            gt_dump.append({"file_id": fid, "gt_start_sec": s, "gt_end_sec": e})

        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        smoothed_all[idx] = smoothed[inv]
        predmask_all[idx] = pred_mask[inv]

    per_file_df = pd.DataFrame(per_file_rows)

    tot_gt  = int(np.nan_to_num(per_file_df["n_gt"]).sum()) if not per_file_df.empty else 0
    tot_det = int(np.nan_to_num(per_file_df["n_detected"]).sum()) if not per_file_df.empty else 0
    sens_events_micro = (tot_det / tot_gt) if tot_gt > 0 else np.nan

    tot_fa = int(np.nan_to_num(per_file_df["n_fa"]).sum()) if not per_file_df.empty else 0
    tot_h  = float(np.nansum(per_file_df["duration_h"].values)) if not per_file_df.empty else 0.0
    fa_per_hour_micro = (tot_fa / tot_h) if tot_h > 0 else np.nan

    ppv_time_global, recall_time_global = np.nan, np.nan
    if pred_dump or gt_dump:
        pred_by_file, gt_by_file = {}, {}
        for r in pred_dump:
            pred_by_file.setdefault(r["file_id"], []).append((r["pred_start_sec"], r["pred_end_sec"]))
        for r in gt_dump:
            gt_by_file.setdefault(r["file_id"], []).append((r["gt_start_sec"], r["gt_end_sec"]))

        tot_overlap = 0.0
        tot_pred    = 0.0
        tot_gtpos   = 0.0
        for fid in set(list(pred_by_file.keys()) + list(gt_by_file.keys())):
            P = _merge_intervals(pred_by_file.get(fid, []), 0.0)
            G = _merge_intervals(gt_by_file.get(fid, []), 0.0)
            tot_overlap += _interval_overlap_duration(P, G)
            tot_pred    += _interval_union_duration(P)
            tot_gtpos   += _interval_union_duration(G)

        ppv_time_global    = (tot_overlap / tot_pred)  if tot_pred  > 0 else np.nan
        recall_time_global = (tot_overlap / tot_gtpos) if tot_gtpos > 0 else np.nan

    summary = dict(
        split=split_name,
        threshold=float(thr),
        smooth_sec=float(smooth_sec),
        dilate_sec=float(dilate_sec),
        merge_gap_sec=float(merge_gap_sec),
        min_event_overlap_sec=float(min_event_overlap_sec),
        min_pred_event_sec=float(min_pred_event_sec),
        event_sensitivity_micro=sens_events_micro,
        false_alarms_per_hour_micro=fa_per_hour_micro,
        time_ppv_global=ppv_time_global,
        time_recall_global=recall_time_global,
        files=int(per_file_df.shape[0]),
        total_gt_events=int(tot_gt),
        total_detected_events=int(tot_det),
        total_false_alarms=int(tot_fa),
        total_hours=float(tot_h),
    )

    print(f"\n==== Event-level Summary ({split_name}) ====")
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
        print(pd.DataFrame([summary]).to_string(index=False))

    print(f"\nPer-file event metrics ({split_name}):")
    cols = [
        "file_id","duration_h","n_gt","n_pred","n_detected","n_fa",
        "sens_events","fa_per_hour","overlap_cov_mean","ppv_time",
        "latency_median_s","pred_pos_time_min"
    ]
    cols = [c for c in cols if c in per_file_df.columns]
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
        print(per_file_df[cols].to_string(index=False))

    
    if SAVE_EVENT_TABLES:
        # save_prefix can include a directory; if None, use split_name in CWD
        pref = save_prefix or split_name
        out_dir = os.path.dirname(pref)
        if out_dir == "":
            out_dir = "."
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.basename(pref)
    
        per_file_df.to_csv(
            os.path.join(out_dir, f"{base}_event_metrics_per_file.csv"),
            index=False
        )
        pd.DataFrame(pred_dump).to_csv(
            os.path.join(out_dir, f"{base}_predicted_events.csv"),
            index=False
        )
        pd.DataFrame(gt_dump).to_csv(
            os.path.join(out_dir, f"{base}_gt_events.csv"),
            index=False
        )
    
        
    return dict(
        summary=summary,
        per_file=per_file_df,
        smoothed_probs=smoothed_all,
        pred_mask=predmask_all,
    )

def predict_events_without_gt(df_split: pd.DataFrame,
                              probs: np.ndarray,
                              thr: float,
                              smooth_sec: float = SMOOTH_SEC,
                              dilate_sec: float = DILATE_SEC,
                              merge_gap_sec: float = MERGE_GAP_SEC,
                              min_pred_event_sec: float = MIN_PRED_EVENT_SEC,
                              save_prefix: str | None = None):
    """
    For inference on unlabeled data:
      - uses file_id, start_sec, end_sec
      - returns predicted intervals per file
      - no GT-based metrics
    """
    required = {"file_id", "start_sec", "end_sec"}
    if not required.issubset(df_split.columns):
        missing = required - set(df_split.columns)
        raise ValueError(f"Inference: missing columns {sorted(missing)}")
    if len(df_split) != len(probs):
        raise ValueError("Inference: probs must align with df_split rows.")

    probs = np.asarray(probs, float)
    pred_rows = []

    for fid, g in df_split.groupby("file_id", sort=False):
        starts = g["start_sec"].values.astype(float)
        ends   = g["end_sec"].values.astype(float)
        file_p = probs[g.index.values]

        order = np.argsort(starts)
        starts_s = starts[order]
        ends_s   = ends[order]
        p_sorted = file_p[order]

        stride = _estimate_stride_seconds(
            pd.DataFrame({"file_id": [fid]*len(starts_s),
                          "start_sec": starts_s})
        )
        stride = max(stride, 1e-6)

        k = int(round(smooth_sec / stride))
        smoothed = _moving_average_same(p_sorted, max(1, k))

        pred = (smoothed >= float(thr)).astype(int)
        radius = int(math.ceil(dilate_sec / stride))
        pred = _dilate_mask(pred, radius)

        pred_intervals_raw = _mask_to_intervals(starts_s, ends_s, pred, max_gap_sec=merge_gap_sec)

        if min_pred_event_sec and min_pred_event_sec > 0:
            pred_intervals = [(s, e) for (s, e) in pred_intervals_raw
                              if (e - s) >= float(min_pred_event_sec)]
        else:
            pred_intervals = pred_intervals_raw

        for s, e in pred_intervals:
            pred_rows.append({"file_id": fid, "pred_start_sec": s, "pred_end_sec": e})

    pred_df = pd.DataFrame(pred_rows)
    print("\nPredicted events (no GT metrics, inference mode):")
    if not pred_df.empty:
        print(pred_df.head(20).to_string(index=False))
    else:
        print("No predicted events above threshold.")

    # if SAVE_EVENT_TABLES and save_prefix:
    #     pred_df.to_csv(f"{save_prefix}_predicted_events_only.csv", index=False)
    
    if SAVE_EVENT_TABLES and save_prefix:
        out_dir = os.path.dirname(save_prefix)
        if out_dir == "":
            out_dir = "."
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.basename(save_prefix)
        pred_df.to_csv(
            os.path.join(out_dir, f"{base}_predicted_events_only.csv"),
            index=False
        )

    return pred_df


# ======================= CATBOOST (CORE) =====================================

def predict_ensemble_proba(models, X: np.ndarray) -> np.ndarray:
    """
    Compute ensemble probability as the simple average of per-model P(y=1 | x).

    Expects:
      - models: iterable of fitted models with predict_proba
      - X: array-like, shape (n_samples, n_features)

    Returns:
      - probs: np.ndarray, shape (n_samples,)
    """
    if not models:
        raise ValueError("No models provided to predict_ensemble_proba().")

    X = np.asarray(X, dtype=np.float32)
    prob_list = []

    for idx, model in enumerate(models):
        if not hasattr(model, "predict_proba"):
            raise ValueError(f"Model at index {idx} has no predict_proba method.")

        preds = np.asarray(model.predict_proba(X))

        # Standard case: (n_samples, 2) -> use column 1 as P(class=1)
        if preds.ndim == 2 and preds.shape[1] >= 2:
            prob = preds[:, 1].astype(float)
        # Fallback: (n_samples,) already probabilities
        elif preds.ndim == 1:
            prob = preds.astype(float)
        else:
            raise ValueError(
                f"Unexpected predict_proba shape from model at index {idx}: {preds.shape}"
            )

        if prob.shape[0] != X.shape[0]:
            raise ValueError(
                f"Model at index {idx} returned {prob.shape[0]} probs "
                f"for {X.shape[0]} samples."
            )

        prob_list.append(prob)

    if not prob_list:
        raise ValueError("No valid probability outputs collected from models.")

    return np.mean(np.vstack(prob_list), axis=0)

def load_models(models_dir: str = MODELS_DIR,
                n_repeats: int = N_REPEATS,
                n_splits: int = N_SPLITS,
                model_prefix: str = "cb"):
    """
   Load CatBoost CV models of the form:
        {model_prefix}_r{rep}_fold{fold:02d}.cbm
    """
    models = []

    for rep in range(1, n_repeats + 1):
        for fold in range(1, n_splits + 1):
            # path = os.path.join(models_dir, f"cb_r{rep}_fold{fold:02d}.cbm")
            path = os.path.join(models_dir, f"{model_prefix}_r{rep}_fold{fold:02d}.cbm")

            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Expected model file not found: {path}. "
                    "Ensure training completed with the same configuration."
                )
            m = CatBoostClassifier()
            m.load_model(path)
            models.append(m)

    print(f"Loaded {len(models)} CatBoost models from {models_dir}")
    return models

# ============================ INFERENCE PIPELINE =============================
def run_inference_pipeline(df_inf: pd.DataFrame,
                           models_dir: str = MODELS_DIR,
                           n_repeats: int = N_REPEATS,
                           n_splits: int = N_SPLITS,
                           results_dir: str | None = None):
    if results_dir is None:
        results_dir = "."
    os.makedirs(results_dir, exist_ok=True)
    
    # ---- Load feature lists for both ensembles ------------------------------
    feature_cols_base_path = os.path.join(models_dir, "feature_cols_base.txt")
    feature_cols_full_path = os.path.join(models_dir, "feature_cols_full.txt")
    
    if not (os.path.exists(feature_cols_base_path) and os.path.exists(feature_cols_full_path)):
        raise FileNotFoundError(
            f"feature_cols_base.txt / feature_cols_full.txt not found in {models_dir}. "
            f"Run training mode first with this --models_dir."
        )
    
    with open(feature_cols_base_path, "r", encoding="utf-8") as f:
        base_feature_cols = [line.strip() for line in f if line.strip()]
    with open(feature_cols_full_path, "r", encoding="utf-8") as f:
        full_feature_cols = [line.strip() for line in f if line.strip()]
    
    # Load event post-processing parameters (unchanged)
    event_params_path = os.path.join(models_dir, "event_params.json")
    if os.path.exists(event_params_path):
        with open(event_params_path, "r", encoding="utf-8") as f:
            event_params = json.load(f)
    else:
        event_params = dict(
            SMOOTH_SEC=SMOOTH_SEC,
            DILATE_SEC=DILATE_SEC,
            MERGE_GAP_SEC=MERGE_GAP_SEC,
            MIN_EVENT_OVERLAP_SEC=MIN_EVENT_OVERLAP_SEC,
            MIN_PRED_EVENT_SEC=MIN_PRED_EVENT_SEC,
        )
    
    if n_splits != 10:
        raise ValueError(f"Inference expects 10 folds, got {n_splits}")
    
    # ---- Load CatBoost ensembles (BASE + FULL + SENS) -----------------------
    models_base = load_models(
        models_dir=models_dir,
        n_repeats=n_repeats,
        n_splits=n_splits,
        model_prefix="cb_base",
    )
    models_full = load_models(
        models_dir=models_dir,
        n_repeats=n_repeats,
        n_splits=n_splits,
        model_prefix="cb_full",
    )
    
    models_sens = load_models(
        models_dir=models_dir,
        n_repeats=1,
        n_splits=n_splits,
        model_prefix="cb_sens",
    )
    
    # ---- Apply the SAME temporal context transform as in training ----
    df_inf = add_temporal_context_features(df_inf, k=7, group_col="file_id")
    
    # ---- Ensure we have all required columns for both views ----
    for name, cols in (("base", base_feature_cols), ("full", full_feature_cols)):
        missing = [c for c in cols if c not in df_inf.columns]
        if missing:
            raise ValueError(f"Inference set missing {name} features: {missing[:50]} ...")
    
    X_base = df_inf[base_feature_cols].astype(np.float32).values
    X_full = df_inf[full_feature_cols].astype(np.float32).values
    
    # ---- CatBoost BASE + CatBoost FULL + high-sens FULL ensembles ----------
    probs_base = predict_ensemble_proba(models_base, X_base)
    probs_full = predict_ensemble_proba(models_full, X_full)
    probs_sens = predict_ensemble_proba(models_sens, X_full)
    
    # try:
    #     probs_rs300 = predict_random_subspace_catboost_mlp(
    #         df_inf,
    #         base_feature_cols=base_feature_cols,  # not actually used, but keeps signature happy
    #         models_dir=models_dir,
    #         n_subspaces=50,
    #         n_splits=n_splits//2,
    #         prefix="rs300",
    #     )
    #     have_rs300 = True
    # except Exception as e:
    #     print(f"[INFERENCE] RS300 ensemble not available: {e}")
    #     probs_rs300 = None
    #     have_rs300 = False

    # ---- FINAL ensemble: match training (BASE + FULL + SENS + RS300) -------
    # pieces = [probs_base, probs_full, probs_sens]
    # labels = ["CatBoost BASE", "CatBoost FULL", "CatBoost FULL (sens)"]
    
    # if have_rs300:
    #     pieces.append(probs_rs300)
    #     labels.append("RS300 random-subspace")
    
    # probs = np.mean(np.vstack(pieces), axis=0)
    # print(
    #     f"[INFERENCE] Using equal-weight average over {len(pieces)} ensembles: "
    #     + ", ".join(labels)
    # )
    
    # ---- FINAL ensemble: match training (BASE + FULL + SENS) ---------------
    pieces = [probs_base, probs_full, probs_sens]
    labels = ["CatBoost BASE", "CatBoost FULL", "CatBoost FULL (sens)"]
    
    probs = np.mean(np.vstack(pieces), axis=0)
    print(
        "[INFERENCE] Using equal-weight average over 3 ensembles: "
        + ", ".join(labels)
    )

    # -------------------------------------------------------------------------
    # Threshold handling + metrics / events
    # -------------------------------------------------------------------------
    thr = 0.44
    best_thr_path = os.path.join(models_dir, "best_threshold.txt")
    if os.path.exists(best_thr_path):
        try:
            with open(best_thr_path, "r", encoding="utf-8") as f:
                thr = float(f.read().strip())
        except Exception:
            pass

    df_inf = df_inf.copy()
    df_inf["prob"] = probs

    if TARGET_COL in df_inf.columns:
        # Labeled inference → full evaluation
        y = _ensure_binary_labels(df_inf[TARGET_COL].values)

        print("\n[INFERENCE] WINDOW-LEVEL METRICS (thr=0.5)")
        m05 = _metrics_from_preds(y, probs, threshold=0.5)
        _pretty_print_block("INFER @0.5", m05)

        print(f"\n[INFERENCE] WINDOW-LEVEL METRICS (thr={thr:.3f})")
        mbest = _metrics_from_preds(y, probs, threshold=thr)
        _pretty_print_block("INFER @best", mbest)

        if {"file_id","start_sec","end_sec"}.issubset(df_inf.columns):

            evt = postprocess_and_event_report(
                df_inf[["file_id","start_sec","end_sec","label"]].reset_index(drop=True),
                probs,
                split_name="infer",
                thr=thr,
                smooth_sec=event_params["SMOOTH_SEC"],
                dilate_sec=event_params["DILATE_SEC"],
                merge_gap_sec=event_params["MERGE_GAP_SEC"],
                min_event_overlap_sec=event_params["MIN_EVENT_OVERLAP_SEC"],
                min_pred_event_sec=event_params["MIN_PRED_EVENT_SEC"],
                save_prefix=os.path.join(results_dir, "infer")
            )

        else:
            evt = None

        return dict(
            df=df_inf,
            feature_cols_full=full_feature_cols,
            feature_cols_base=base_feature_cols,
            threshold=thr,
            window_metrics=dict(thr_0_5=m05, thr_best=mbest),
            events=evt,
            probs_combined=probs,
        )

    # Unlabeled inference: probs + predicted events only
    print("\n[INFERENCE] No labels found; skipping GT-based metrics.")
    if {"file_id","start_sec","end_sec"}.issubset(df_inf.columns):
        
        pred_evt = predict_events_without_gt(
            df_inf[["file_id","start_sec","end_sec"]].reset_index(drop=True),
            probs,
            thr=thr,
            smooth_sec=event_params["SMOOTH_SEC"],
            dilate_sec=event_params["DILATE_SEC"],
            merge_gap_sec=event_params["MERGE_GAP_SEC"],
            min_pred_event_sec=event_params["MIN_PRED_EVENT_SEC"],
            save_prefix=os.path.join(results_dir, "infer")
        )

    else:
        pred_evt = None
        print("[INFERENCE] file_id/start_sec/end_sec missing; only returning probabilities.")

    return dict(
        df=df_inf,
        feature_cols_full=full_feature_cols,
        feature_cols_base=base_feature_cols,
        threshold=thr,
        predicted_events=pred_evt,
        probs_combined=probs,
    )

# ================================ ENTRYPOINT =================================
def main():
    parser = argparse.ArgumentParser(description="CatBoost EEG classification (train/infer).")
    parser.add_argument("--mode", choices=["train", "infer"], required=True,
                        help="train: fit models; infer: load models & run inference.")
    
    parser.add_argument("--infer_path", type=str,
                        help="Features file for inference (for mode=infer).")
    parser.add_argument("--models_dir", type=str, default=MODELS_DIR,
                        help="Directory with fold models (for infer / train).")
    parser.add_argument("--splits", type=int, default=10,
                        help="Number of CV folds (train) or expected folds (infer).")
    
    parser.add_argument("--logdir", type=str,
                        help="Optional directory for logs (train only).")
    

    parser.add_argument("--results_dir", type=str, help="Directory for inference outputs (mode=infer).")

    args = parser.parse_args()
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    if args.mode != "infer": raise ValueError("Only infer mode supported in this script.")

    
    if not args.infer_path:
        raise ValueError("--infer_path is required in mode=infer.")
    infer_fp = args.infer_path
    if not os.path.exists(infer_fp):
        raise FileNotFoundError(f"Inference file not found: {infer_fp}")

    print("Mode: INFER")
    print("  INFER:", infer_fp)
    print(f"  MODELS_DIR = {args.models_dir}, N_SPLITS = {args.splits}")

    results_dir = args.results_dir or os.path.join(
        os.path.dirname(infer_fp) or ".",
        "infer_results"
    )
    os.makedirs(results_dir, exist_ok=True)

    df_inf = _load_any(infer_fp)
    
    results = run_inference_pipeline(
        df_inf, models_dir=args.models_dir, n_repeats=N_REPEATS, 
        n_splits=args.splits, results_dir=results_dir)

    # ---- choose an output prefix based on input file --------------------
    base = os.path.splitext(os.path.basename(infer_fp))[0]
    out_prefix = os.path.join(results_dir, f"{base}_infer")

    # 1) Save window-level rows with probabilities
    if "df" in results and isinstance(results["df"], pd.DataFrame):
        results["df"].to_csv(f"{out_prefix}_windows.csv", index=False)
        print(f"[INFERENCE] Saved window-level outputs -> {out_prefix}_windows.csv")
    
    # 2) Save predicted events (unlabeled case)
    if "predicted_events" in results and results["predicted_events"] is not None:
        results["predicted_events"].to_csv(
            f"{out_prefix}_predicted_events.csv", index=False
        )
        print(f"[INFERENCE] Saved predicted events -> {out_prefix}_predicted_events.csv")
    
    # 3) Save event-level metrics (labeled case)
    if "events" in results and results["events"] is not None:
        evt = results["events"]
    
        # summary table
        if "summary" in evt:
            pd.DataFrame([evt["summary"]]).to_csv(
                f"{out_prefix}_event_summary.csv", index=False
            )
            print(f"[INFERENCE] Saved event summary -> {out_prefix}_event_summary.csv")
    
        # per-file metrics
        if "per_file" in evt and isinstance(evt["per_file"], pd.DataFrame):
            evt["per_file"].to_csv(
                f"{out_prefix}_event_metrics_per_file.csv", index=False
            )
            print(f"[INFERENCE] Saved per-file event metrics -> {out_prefix}_event_metrics_per_file.csv")
    
        # optional: smoothed probs + masks (large but reproducible)
        if "smoothed_probs" in evt:
            np.save(f"{out_prefix}_smoothed_probs.npy", evt["smoothed_probs"])
            print(f"[INFERENCE] Saved smoothed probabilities -> {out_prefix}_smoothed_probs.npy")
    
        if "pred_mask" in evt:
            np.save(f"{out_prefix}_pred_mask.npy", evt["pred_mask"])
            print(f"[INFERENCE] Saved prediction mask -> {out_prefix}_pred_mask.npy")
    
    # 4) Save scalar/window metrics to JSON for reproducibility
    # Collect only lightweight, JSON-friendly metadata
    meta_for_json = {}
    for k, v in results.items():
        # Drop big / non-serializable entries
        if k in ["df", "predicted_events", "events",
                 "probs_cat", "probs_baseline", "probs_combined"]:
            continue
        meta_for_json[k] = v
    
    # Clean numpy types to plain Python for JSON
    meta_for_json_clean = _clean_for_json(meta_for_json)
    
    with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta_for_json_clean, f, indent=2)
    
    print(f"[INFERENCE] Saved metrics/meta -> {out_prefix}_metrics.json")


if __name__ == "__main__":
    main()
