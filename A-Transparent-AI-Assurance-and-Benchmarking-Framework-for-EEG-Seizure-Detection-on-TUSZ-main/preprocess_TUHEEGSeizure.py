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
This script:
1. Loads EDF + its annotation CSV.
2. Resamples to 200 Hz, applies bipolar montage + filters.
3. Tiles the recording into 60 s windows with 75% overlap (15 s stride).
can do it in all the dataSet using this command:

python3 preprocess_TUHEEGSeizure.py ../data/tuh/ preprocess


Saved per EDF (.npz):
    win60            : (N, n_chan, L60)
    labels           : (N,)
    win_start_sec    : (N,) seconds from file start
    win_end_sec      : (N,) seconds from file start
    win_start_unix   : (N,) UNIX epoch seconds (NaN if EDF lacks meas_date)
    win_end_unix     : (N,) UNIX epoch seconds (NaN if EDF lacks meas_date)
    chan_names       : (n_chan,)
    sfreq            : float
"""

import os
import re
import argparse

import numpy as np
import pandas as pd
import mne
import scipy.signal as signal
from concurrent.futures import ProcessPoolExecutor

# --- BIPOLAR MONTAGE DEFINITION ----------------------------------------------
BIPOLAR_CHANNELS = [
    "FP1-F7", "F7-T3", "T3-T5", "T5-O1",
    "FP2-F8", "F8-T4", "T4-T6", "T6-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
]

equivalents = {
    'T5': 'P7', 'P7': 'T5',
    'T6': 'P8', 'P8': 'T6',
    'T3': 'T7', 'T7': 'T3',
    'T4': 'T8', 'T8': 'T4',
}

# -----------------------------------------------------------------------------
# PRIORITY BUCKETS FOR ANNOTATIONS
HIGH   = ["gnsz", "absz", "tnsz", "tcsz", "mysz", "fnsz", "cpsz", "spsz"]
LOW    = ["bckg", "null", "spsw", "gped", "pled", "hphs", "trip", "artf",
          "eybl", "eyem", "chew", "shiv", "musc", "elpp", "elst", "calb",
          "intr", "slow"]

PRIORITY = {lab: 0 for lab in LOW}          # lowest priority
PRIORITY.update({lab: 2 for lab in HIGH})   # highest priority
DEFAULT_RANK = 1                            # middle priority
# -----------------------------------------------------------------------------

# how many missing pairs we're willing to tolerate before skipping the file
MAX_MISSING_ALLOWED = 2

def apply_bipolar_montage_padded(data, ch_names, required_pairs, equivalents_map=None):
    """
    Build a fixed-order bipolar montage. Missing pairs are zero-padded.
    Returns:
        out          : (n_pairs, n_times) float
        names        : list[str] len=n_pairs
        present_mask : (n_pairs,) bool  True where the pair existed in EDF
        missing      : list[str] pairs we had to pad
    """
    equivalents_map = equivalents_map or {}
    simplified = [simplify_ch_name(n) for n in ch_names]
    idx_map = {name: i for i, name in enumerate(simplified)}

    def idx_for(name):
        if name in idx_map:
            return idx_map[name]
        alt = equivalents_map.get(name)
        if alt in idx_map:
            return idx_map[alt]
        return None

    n_times = data.shape[1]
    out = np.zeros((len(required_pairs), n_times), dtype=data.dtype)
    present_mask = np.zeros((len(required_pairs),), dtype=bool)
    missing = []

    for i, pair in enumerate(required_pairs):
        a, b = pair.split("-")
        ai, bi = idx_for(a), idx_for(b)
        if ai is not None and bi is not None:
            out[i] = data[ai] - data[bi]
            present_mask[i] = True
        else:
            missing.append(pair)         # out[i] stays all zeros

    return out, list(required_pairs), present_mask, missing

def simplify_ch_name(raw_name):
    """Strip prefixes/suffixes so e.g. 'EEG F7-REF' → 'F7'."""
    token = raw_name.strip().split()[-1]
    return re.split(r"[-_]", token)[0].upper()

def read_annotations(csv_path):
    """
    Read the annotation CSV, skipping '#' lines, inferring delimiter,
    and extracting start_time, stop_time, label.
    Returns dataframe with lowercase labels.
    """
    df = pd.read_csv(csv_path, comment="#", sep=None, engine="python")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    col_map = {}
    for req in ("start_time", "stop_time", "label"):
        if req in df.columns:
            col_map[req] = req
        else:
            candidates = [c for c in df.columns if req.split("_")[0] in c]
            if len(candidates) == 1:
                col_map[req] = candidates[0]
            else:
                raise ValueError(
                    f"Could not find a unique column for '{req}' in {csv_path}; "
                    f"found {candidates}"
                )

    df = df.rename(columns={v: k for k, v in col_map.items()})
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    return df[["start_time", "stop_time", "label"]]

def clip_ann_to_duration(df, dur_sec):
    df = df.copy()
    df["start_time"] = df["start_time"].clip(lower=0, upper=dur_sec)
    df["stop_time"]  = df["stop_time"].clip(lower=0, upper=dur_sec)
    return df[df["stop_time"] > df["start_time"]]

# -----------------------------------------------------------------------------
# HELPERS FOR WINDOWING + LABELS
# -----------------------------------------------------------------------------
def ensure_volts(x, time_axis=-1, uv_threshold=5.0, v_threshold=5e-4, return_unit=True):
    """
    Ensure an EEG array `x` is in volts (V).

    Heuristic:
      - Typical scalp EEG is ~10–300 µV.
      - If the robust amplitude (median of 95th percentiles across channels)
        is >= uv_threshold (default 5.0), we assume the data is in µV and convert to V.
      - If it's <= v_threshold (default 5e-4), we assume it's already in V.
      - Otherwise it's ambiguous; we default to V (fits MNE's convention).

    Parameters
    ----------
    x : array-like
        EEG data. Works with shapes (..., n_times) or (n_ch, n_times) etc.
    time_axis : int
        Axis corresponding to time samples (default: last axis).
    uv_threshold : float
        Threshold above which data is treated as microvolts (µV).
    v_threshold : float
        Threshold below which data is treated as volts (V).
    return_unit : bool
        If True, return (x_volts, detected_unit, scale_applied).

    Returns
    -------
    x_volts : np.ndarray (float32)
        Data converted (or left) in volts.
    detected_unit : str
        "µV" if it looked like microvolts, "V" if volts, "V?" if ambiguous.
    scale_applied : float
        1e-6 if converted from µV→V, else 1.0.
    """
    x = np.asarray(x)

    # robust per-channel amplitude: 95th percentile of |x|, then median over channels/epochs
    p95 = np.percentile(np.abs(x), 95, axis=time_axis)
    robust_amp = float(np.median(p95))

    # degenerate/empty guard
    if not np.isfinite(robust_amp) or robust_amp == 0.0:
        return (x.astype(np.float32), "V", 1.0) if return_unit else x

    if robust_amp >= uv_threshold:
        # looks like microvolts (values ~10–300)
        unit, scale = "µV", 1e-6
        out = x * scale
    elif robust_amp <= v_threshold:
        # looks like volts (values ~1e-5–3e-4)
        unit, scale = "V", 1.0
        out = x
    else:
        # ambiguous range (e.g., rare mV data) -> default to volts
        unit, scale = "V?", 1.0
        out = x

    return (out, unit, scale) if return_unit else out

def merge_overlapping(intervals):
    """Merge overlapping (start, stop) intervals in seconds."""
    if not intervals:
        return []
    intervals = sorted((float(s), float(e)) for s, e in intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1][1] = max(le, e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]

def overlap_duration(a_start, a_stop, b_start, b_stop):
    """Return overlap duration in seconds between [a_start,a_stop] and [b_start,b_stop]."""
    return max(0.0, min(a_stop, b_stop) - max(a_start, b_start))

def total_overlap_with_list(q_start, q_stop, interval_list):
    """Sum of overlaps (seconds) between [q_start,q_stop] and a list of intervals."""
    total = 0.0
    for s, e in interval_list:
        total += overlap_duration(q_start, q_stop, s, e)
    return total

def meas_date_to_unix(meas_date):
    """
    Convert MNE's meas_date to UNIX epoch seconds (float).
    Returns None if not available.
    """
    if meas_date is None:
        return None
    # mne may store as datetime, or as (sec, usec)
    try:
        # datetime
        return float(meas_date.timestamp())
    except Exception:
        pass
    try:
        # tuple (sec, usec)
        sec, usec = meas_date
        return float(sec) + float(usec) * 1e-6
    except Exception:
        pass
    try:
        # numeric fallback
        return float(meas_date)
    except Exception:
        return None

def build_60s_windows_overlap75(bip_data, sfreq, ann, base_unix=None,
                                theta_win=0.15,  # fraction of 60 s window
                                theta_seiz=0.20  # fraction of seizure length
                                ):
    """
    Tile bip_data into 60 s windows with 75% overlap (15 s stride),
    and label each window using a combined rule:
      label = 1 if overlap >= min(theta_win*60, theta_seiz*seizure_len) for any seizure
            = 0 otherwise
    """
    n_chan, n_times = bip_data.shape
    L60 = int(round(60.0 * sfreq))
    stride = max(1, int(round(0.25 * L60)))

    # collect merged seizure intervals
    lab = ann["label"].astype(str).str.strip().str.lower()
    is_seiz = lab.str.endswith("sz") | lab.isin({"seiz", "seizure"})
    seizure_intervals = list(zip(
        ann.loc[is_seiz, "start_time"].astype(float),
        ann.loc[is_seiz, "stop_time"].astype(float),
    ))
    merged_seizures = merge_overlapping(seizure_intervals)

    windows, labels = [], []
    win_start_sec, win_end_sec = [], []
    win_start_unix, win_end_unix = [], []

    base_unix = None if base_unix is None else float(base_unix)
    WIN_SEC = 60.0
    thr_win_seconds = theta_win * WIN_SEC  # e.g., 9.0 s

    for start_ix in range(0, n_times - L60 + 1, stride):
        end_ix = start_ix + L60
        s_t = start_ix / sfreq
        e_t = end_ix / sfreq

        # compute overlap with each seizure separately
        label = 0
        for s, e in merged_seizures:
            ovl = overlap_duration(s_t, e_t, s, e)
            if ovl <= 0:
                continue
            seiz_len = (e - s)
            # threshold for THIS seizure: min(θ_win*60, θ_seiz*seiz_len)
            thr = min(thr_win_seconds, theta_seiz * seiz_len)
            if ovl >= thr:
                label = 1
                break  # OR logic: any one seizure is enough

        win = bip_data[:, start_ix:end_ix]
        windows.append(win)
        labels.append(label)
        win_start_sec.append(s_t)
        win_end_sec.append(e_t)

        if base_unix is None:
            win_start_unix.append(np.nan)
            win_end_unix.append(np.nan)
        else:
            win_start_unix.append(base_unix + s_t)
            win_end_unix.append(base_unix + e_t)

    if len(windows) == 0:
        return {
            "win60": np.zeros((0, n_chan, L60), dtype=bip_data.dtype),
            "labels": np.zeros((0,), dtype=np.int64),
            "win_start_sec": np.zeros((0,), dtype=np.float64),
            "win_end_sec": np.zeros((0,), dtype=np.float64),
            "win_start_unix": np.zeros((0,), dtype=np.float64),
            "win_end_unix": np.zeros((0,), dtype=np.float64),
        }

    return {
        "win60": np.stack(windows, axis=0).astype(bip_data.dtype),
        "labels": np.asarray(labels, dtype=np.int64),
        "win_start_sec": np.asarray(win_start_sec, dtype=np.float64),
        "win_end_sec": np.asarray(win_end_sec, dtype=np.float64),
        "win_start_unix": np.asarray(win_start_unix, dtype=np.float64),
        "win_end_unix": np.asarray(win_end_unix, dtype=np.float64),
    }


# -----------------------------------------------------------------------------
# IO + MAIN PROCESSING
# -----------------------------------------------------------------------------
def find_edf_csv_pairs(root_dir):
    """
    Walk through root_dir, yield (edf_path, csv_path) pairs.
    We assume for 'xxx.edf' there is a sibling 'xxx.csv'.
    """
    for dp, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".edf"):
                base = os.path.splitext(f)[0]
                edf = os.path.join(dp, f)
                csv = os.path.join(dp, base + ".csv")
                if os.path.isfile(csv):
                    yield edf, csv
                else:
                    print(f"⚠️  WARNING: {edf} has no .csv, skipping.")

# def process_file(edf_path, csv_path, save_dir, root_dir):
def process_file(edf_path, csv_path, save_dir, root_dir, theta_win=0.15, theta_seiz=0.20):
    print(f"\n▶ Processing {edf_path}")

    # --- 1) Read EDF, resample, etc. -----------------------------------------
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.resample(200, npad="auto")          # target fs
    data  = raw.get_data()                   # shape (n_chan, n_times)
    sfreq = float(raw.info["sfreq"])
    chs   = raw.info["ch_names"]

    # unix start of recording if available
    base_unix = meas_date_to_unix(raw.info.get("meas_date", None))
    # --- 2) Bipolar montage (fixed order + padding) ---------------------------
    bip_data, bip_names, present_mask, missing = apply_bipolar_montage_padded(
        data, chs, BIPOLAR_CHANNELS, equivalents_map=equivalents)
    
    if missing:
        print(f"⚠️  Padded missing pairs ({len(missing)}): {missing}")
    
    if (len(BIPOLAR_CHANNELS) - present_mask.sum()) > MAX_MISSING_ALLOWED:
        print(f"⛔ Too many missing pairs ({len(missing)} > {MAX_MISSING_ALLOWED}); skipping {edf_path}")
        return
    
    bip_data, detected_unit, scale = ensure_volts(bip_data, time_axis=1, return_unit=True)
    print(f"Units detected: {detected_unit}  -> converted to volts (scale {scale})")
    # --- 3) Notch @60 Hz -----------------------------------------------------
    q           = 30.0
    notch_freq  = 60.0
    b, a        = signal.iirnotch(notch_freq, q, sfreq)
    bip_data    = signal.filtfilt(b, a, bip_data, axis=1)

    # --- 4) Bandpass shaping: HP 0.5 Hz, LP 35 Hz ----------------------------
    HP_CORNER = 0.5    # Hz
    LP_CORNER = 35.0   # Hz

    sos_hp = signal.butter(N=1, Wn=HP_CORNER, btype='highpass', fs=sfreq, output='sos')
    bip_data = signal.sosfiltfilt(sos_hp, bip_data, axis=1)

    sos_lp_pre = signal.butter(N=4, Wn=LP_CORNER, btype='lowpass', fs=sfreq, output='sos')
    bip_data = signal.sosfiltfilt(sos_lp_pre, bip_data, axis=1)
    
    bip_data = bip_data.astype(np.float32)
    # --- 5) Read annotations -------------------------------------------------
    ann = read_annotations(csv_path)
    
    dur_sec = raw.n_times / float(raw.info["sfreq"])
    ann = clip_ann_to_duration(ann, dur_sec)
    # --- 6) Build 60 s windows w/ 75% overlap + labels -----------------------    
    sample_pack = build_60s_windows_overlap75(
        bip_data, sfreq, ann, base_unix=base_unix,
        theta_win=theta_win, theta_seiz=theta_seiz
    )
    # --- 7) Save as .npz -----------------------------------------------------
    rel          = os.path.relpath(edf_path, root_dir)         # e.g. subj1/sessA/rec.edf
    rel_no_ext   = os.path.splitext(rel)[0]                    # drop ".edf"
    safe_relname = rel_no_ext.replace(os.sep, "_")             # subj1_sessA_rec
    out_path = os.path.join(save_dir, safe_relname + ".npz")

    np.savez_compressed(
        out_path,
        win60         = sample_pack["win60"],          # (N, n_chan, L60)
        labels        = sample_pack["labels"],         # (N,)
        win_start_sec = sample_pack["win_start_sec"],  # (N,)
        win_end_sec   = sample_pack["win_end_sec"],    # (N,)
        win_start_unix= sample_pack["win_start_unix"], # (N,)
        win_end_unix  = sample_pack["win_end_unix"],   # (N,)
        chan_names    = np.array(bip_names),
        sfreq         = sfreq,
    )

    print(f"✔ Saved {out_path}")
    n = sample_pack['labels'].shape[0]
    print(f"   #windows: {n}")
    print(f"   seizure windows (label=1): {(sample_pack['labels'] == 1).sum()}")
    print(f"   nonseizure windows (label=0): {(sample_pack['labels'] == 0).sum()}")

def main():
    p = argparse.ArgumentParser(
        description=(
            "Process EDF+CSV into 60 s windows with 75% overlap.\n"
            "Labels: seizure if overlap with any seizure ≥ min(θ_win·60 s, θ_seiz·seizure_len). "
            "Defaults: θ_win=0.15, θ_seiz=0.20."
        )
    )

    p.add_argument("root_dir", help="root folder containing .edf + .csv pairs")
    p.add_argument("save_dir", help="where to save the output .npz files")
    
    p.add_argument("--theta-win", type=float, default=0.15,
               help="Window-based fraction threshold θ_win (default 0.15 of 60 s).")
    p.add_argument("--workers", type=int, default=1, help="Number of files processed in parallel")
    p.add_argument("--theta-seiz", type=float, default=0.20,
                   help="Seizure-based fraction threshold θ_seiz (default 0.20 of seizure length).")

    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    pairs = list(find_edf_csv_pairs(args.root_dir))
    print(f"{len(pairs)} recordings, {args.workers} in parallel")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_file, edf, csv, args.save_dir, args.root_dir, args.theta_win, args.theta_seiz)
                   for edf, csv in pairs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
