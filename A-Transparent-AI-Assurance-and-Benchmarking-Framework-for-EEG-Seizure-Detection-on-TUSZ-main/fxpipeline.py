# -*- coding: utf-8 -*-
from __future__ import annotations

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

Command to launch:

Detection-on-TUSZ-main % python3 fxpipeline.py \                                    
  --root ./preprocess \
  --pattern "*.npz" \
  --out features/features.parquet \
  --workers 4
"""

import os
import glob
import re
import argparse
import numpy as np
import pandas as pd
from scipy.signal import welch, spectrogram, find_peaks
from scipy.stats import skew, kurtosis
from scipy.signal import butter, sosfiltfilt, coherence
import pywt
import time
from multiprocessing import Pool, cpu_count
from scipy.signal import hilbert

try:
    # new name in recent SciPy
    from scipy.integrate import cumulative_trapezoid as cumtrapz
except Exception:
    # fallback for older SciPy
    from scipy.integrate import cumtrapz


try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None
# -------- Regions (bipolar montage groups) -----------------------------------
LEFT_UP    = np.array(['FP1-F7', 'F7-T3', 'FP1-F3', 'F3-C3'])
RIGHT_UP   = np.array(['FP2-F8', 'F8-T4', 'FP2-F4', 'F4-C4'])
LEFT_POST  = np.array(['T3-T5', 'T5-O1', 'C3-P3', 'P3-O1'])
RIGHT_POST = np.array(['T4-T6', 'T6-O2', 'C4-P4', 'P4-O2'])

# -------- Bands & wavelet params ---------------------------------------------
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
}
WAVELET = 'db4'
W_MODE  = 'periodization'
EPS = 1e-20

HOMOL_POST_PAIRS = [
    ("T3-T5","T4-T6"), ("C3-P3","C4-P4"), ("P3-O1","P4-O2")
]

_TOKEN_ALIASES = {
    "T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6",
    # normalize case for common variants (no change in label)
    "FP1": "FP1", "FP2": "FP2", "F7": "F7", "F8": "F8",
    "F3": "F3", "F4": "F4", "C3": "C3", "C4": "C4",
    "T3": "T3", "T4": "T4", "T5": "T5", "T6": "T6",
    "P3": "P3", "P4": "P4", "O1": "O1", "O2": "O2",
    "FPZ": "FPZ", "FZ": "FZ", "PZ": "PZ"
}

# ============================== helpers ======================================
def _region_med_max_diff(arr, idx):
    """
    Convenience: return (median, max, max - median) for given region indices.
    """
    med = _region_median(arr, idx)
    mx  = _region_max(arr, idx)
    diff = (mx - med) if (np.isfinite(mx) and np.isfinite(med)) else np.nan
    return med, mx, diff

def _region_med_p95_diff(arr, idx, q=95.0):
    """
    Robust alternative to max-based focality:
      return (median, qth percentile, qth - median) for given region.
    """
    med = _region_median(arr, idx)
    if idx.size == 0:
        return med, np.nan, np.nan
    hi = np.nanpercentile(arr[idx], q)
    diff = (hi - med) if (np.isfinite(hi) and np.isfinite(med)) else np.nan
    return med, hi, diff

def _region_max(arr, idx):
    return np.nanmax(arr[idx]) if idx.size else np.nan

def _nan_iqr(x, axis=None):
    q75 = np.nanpercentile(x, 75, axis=axis)
    q25 = np.nanpercentile(x, 25, axis=axis)
    return q75 - q25

def five_sec_subwindow_temporal_features(x, sfreq, regions, nonflat,
                                         bands=None, prefix="sub5_"):
    """
    Within a 60 s window:
      - chop into non-overlapping 5 s subwindows
      - for each subwindow: region bandpowers + region line length + region TKEO
      - summarize their evolution over subwindows with _summarize_ts.

    x: (n_chan, L)  – full 60 s window
    returns: feats (1D np.ndarray), names (list[str])
    """
    if bands is None:
        bands = BANDS

    x = np.asarray(x, float)
    n_chan, L = x.shape
    sub_len = int(round(5.0 * sfreq))
    if sub_len <= 0:
        return np.array([], float), []

    n_sub = L // sub_len
    if n_sub < 2:
        # not enough chunks to compute meaningful temporal stats
        return np.array([], float), []

    # time axis for subwindows (center of each 5 s block)
    t = (np.arange(n_sub, dtype=float) + 0.5) * 5.0

    # containers: dict[(band, reg)] -> list over subwindows
    bp_ts = { (band, reg_name): [] for band in bands for (reg_name, _) in regions }
    ll_ts = { reg_name: [] for (reg_name, _) in regions }
    tke_ts= { reg_name: [] for (reg_name, _) in regions }

    for si in range(n_sub):
        s0 = si * sub_len
        s1 = s0 + sub_len
        seg = x[:, s0:s1]

        # skip if all near-flat
        seg_nonflat = (np.std(seg, axis=1) > 1e-10) & nonflat
        if not np.any(seg_nonflat):
            # fill NaNs to keep alignment
            for band in bands:
                for (reg_name, _) in regions:
                    bp_ts[(band, reg_name)].append(np.nan)
            for (reg_name, _) in regions:
                ll_ts[reg_name].append(np.nan)
                tke_ts[reg_name].append(np.nan)
            continue

        # --- bandpowers for this chunk (per channel) ---
        freqs, psd_seg = welch(seg, fs=sfreq, window="hann",
                               nperseg=sub_len, noverlap=0,
                               detrend="constant", scaling="density",
                               axis=1, average="mean")

        def _bp_band(f_lo, f_hi):
            m = (freqs >= f_lo) & (freqs < f_hi)
            if not m.any():
                return np.full(n_chan, np.nan, float)
            return np.trapezoid(psd_seg[:, m], freqs[m], axis=1)

        bp_per_band = {
            band: _bp_band(*bands[band])
            for band in bands
        }

        # --- line length & TKEO for this chunk (per channel) ---
        ll_per_ch = np.mean(np.abs(np.diff(seg, axis=1)), axis=1)
        # TKEO
        x0 = seg[:, :-2]
        x1 = seg[:, 1:-1]
        x2 = seg[:, 2:]
        tke_per_ch = np.mean(np.abs(x1**2 - x0 * x2), axis=1)

        # mask flat inside this chunk
        for arr in list(bp_per_band.values()) + [ll_per_ch, tke_per_ch]:
            arr[~seg_nonflat] = np.nan

        # --- aggregate per region for this chunk ---
        for (reg_name, idx) in regions:
            if idx.size == 0:
                for band in bands:
                    bp_ts[(band, reg_name)].append(np.nan)
                ll_ts[reg_name].append(np.nan)
                tke_ts[reg_name].append(np.nan)
                continue

            for band in bands:
                bp_reg = _region_median(bp_per_band[band], idx)
                bp_ts[(band, reg_name)].append(bp_reg)

            ll_reg  = _region_median(ll_per_ch, idx)
            tke_reg = _region_median(tke_per_ch, idx)
            ll_ts[reg_name].append(ll_reg)
            tke_ts[reg_name].append(tke_reg)

    # ---- summarize temporal trajectories ----
    feats = []
    names = []
    stat_names = ["mean","cv","slope_per_min","pct_change","auc_norm",
                  "volatility","time_to_peak","n_peaks","dwell_high","half_time"]

    # bandpower temporal stats
    for band in bands:
        for (reg_name, _) in regions:
            ts = np.array(bp_ts[(band, reg_name)], float)
            stats = _summarize_ts(ts, t)
            feats.append(stats)
            names += [f"{prefix}bp_{band}_{reg_name}_{sn}" for sn in stat_names]

    # line length temporal stats
    for (reg_name, _) in regions:
        ts = np.array(ll_ts[reg_name], float)
        stats = _summarize_ts(ts, t)
        feats.append(stats)
        names += [f"{prefix}ll_{reg_name}_{sn}" for sn in stat_names]

    # TKEO temporal stats
    for (reg_name, _) in regions:
        ts = np.array(tke_ts[reg_name], float)
        stats = _summarize_ts(ts, t)
        feats.append(stats)
        names += [f"{prefix}tke_{reg_name}_{sn}" for sn in stat_names]

    if feats:
        feats = np.concatenate(feats, axis=0)
    else:
        feats = np.array([], float)

    return feats, names

def _swi_3hz(sig, fs, spike_q=0.995, spike_maxw=0.07, wave_minw=0.10, wave_maxw=0.30):
    """
    Simple SW detector in 2–7 Hz: spike by high derivative/amp, followed by wave trough.
    Returns (rate_per_min, median_spike_width_s, median_wave_width_s).
    """
    y = _butter_band(sig, fs, 2.0, 7.0)
    dy = np.diff(y)
    thr = np.quantile(np.abs(dy), spike_q)  # robust spike candidate threshold
    cand = np.where(np.abs(dy) > thr)[0]
    if cand.size == 0: return 0.0, np.nan, np.nan

    spikes_w, waves_w, n = [], [], 0
    for k in cand:
        # spike width: contiguous above-thr derivative cluster
        i0 = k
        while i0 > 0 and np.abs(dy[i0-1]) > thr: i0 -= 1
        i1 = k
        while i1 < dy.size-1 and np.abs(dy[i1+1]) > thr: i1 += 1
        sw = (i1 - i0 + 1) / fs
        if sw > spike_maxw: continue
        # find following negative wave trough 0.10–0.30 s later
        p_lo = int(min(len(y)-1, round((k+1) + wave_minw*fs)))
        p_hi = int(min(len(y)-1, round((k+1) + wave_maxw*fs)))
        if p_hi <= p_lo: continue
        j = p_lo + int(np.argmin(y[p_lo:p_hi]))
        ww = (j - (k+1)) / fs
        if wave_minw <= ww <= wave_maxw:
            spikes_w.append(sw); waves_w.append(ww); n += 1
    dur_min = (len(y)/fs) / 60.0
    rate = (n / dur_min) if dur_min > 0 else 0.0
    return rate, (np.median(spikes_w) if spikes_w else np.nan), (np.median(waves_w) if waves_w else np.nan)

def _plv_matrix(x_band):  # x_band: (n_chan, L), already bandpassed
    # phases
    pha = np.angle(hilbert(x_band, axis=1))
    n = x_band.shape[0]
    M = np.full((n, n), np.nan, float)
    for i in range(n):
        for j in range(i+1, n):
            dphi = pha[i] - pha[j]
            M[i, j] = M[j, i] = np.abs(np.mean(np.exp(1j * dphi)))
    return M

def _band_global_plv_features(x, fs, lo, hi, regions, nonflat):
    xb = _butter_band(x, fs, lo, hi)
    xb = xb[nonflat]  # keep valid channels only
    if xb.shape[0] < 2:  # need ≥2 channels
        return { "mean_plv_all": np.nan, "eig_plv_all": np.nan,
                 "mean_plv_lu": np.nan, "mean_plv_ru": np.nan,
                 "mean_plv_lp": np.nan, "mean_plv_rp": np.nan }
    M = _plv_matrix(xb)
    # mean PLV across pairs
    mean_plv_all = np.nanmean(M[np.triu_indices_from(M, k=1)])
    
    M_eig = np.nan_to_num(M, nan=0.0).copy()
    np.fill_diagonal(M_eig, 1.0)
    w = np.linalg.eigvalsh(M_eig)
    eig_plv_all = float(np.nanmax(w)) if w.size else np.nan


    # per-region mean PLV using only channels from that region
    out = {"mean_plv_all": mean_plv_all, "eig_plv_all": eig_plv_all}
    # map original indices -> compact indices after nonflat filter
    keep_idx = np.where(nonflat)[0]
    for reg_name, reg_idx in regions:
        sub = np.intersect1d(np.arange(x.shape[0]), reg_idx)
        sub = np.intersect1d(sub, keep_idx, assume_unique=False)
        if sub.size >= 2:
            # indices in the compact matrix
            pos = [np.where(keep_idx == s)[0][0] for s in sub]
            Mr = M[np.ix_(pos, pos)]
            out[f"mean_plv_{reg_name}"] = np.nanmean(Mr[np.triu_indices_from(Mr, k=1)])
        else:
            out[f"mean_plv_{reg_name}"] = np.nan
    return out

def band_plv(xa, xb, fs, lo, hi):
    ya=_butter_band(xa, fs, lo, hi); yb=_butter_band(xb, fs, lo, hi)
    pa=np.angle(hilbert(ya)); pb=np.angle(hilbert(yb))
    return np.abs(np.mean(np.exp(1j*(pa-pb))))

def spectral_entropy(psd, freqs, f1=1.0, f2=35.0):
    m = (freqs >= f1) & (freqs <= f2)
    if not np.any(m): return np.full(psd.shape[0], np.nan, float)
    f = freqs[m]
    P = psd[:, m]
    # bin widths
    df = np.diff(f); df = np.r_[df, df[-1]]
    W = P * df  # power (not density)
    W = W / (np.sum(W, axis=1, keepdims=True) + EPS)
    return -np.sum(W * np.log2(W + EPS), axis=1)

def spectral_slope_intercept(psd, freqs, f1=2.0, f2=35.0):
    m=(freqs>=f1)&(freqs<=f2); x=np.log10(freqs[m]); Y=np.log10(psd[:,m]+EPS)
    # robust linear fit per channel
    A = np.vstack([x, np.ones_like(x)]).T
    coef = np.linalg.lstsq(A, Y.T, rcond=None)[0].T  # (n_chan, 2)
    return coef[:,0], coef[:,1]  # slope, intercept

def spectral_median_edge(psd, freqs, edge=0.95, f1=1.0, f2=35.0):
    m = (freqs >= f1) & (freqs <= f2)
    f = freqs[m]; P = psd[:, m]
    if f.size == 0 or P.size == 0:
        n = psd.shape[0]; return (np.full(n, np.nan), np.full(n, np.nan))
    # cumulative *integral*
    area = cumtrapz(P, f, axis=1, initial=0.0)

    tot = area[:, -1] + EPS
    def _interp_row(i, frac):
        return float(np.interp(frac * tot[i], area[i], f)) if np.isfinite(tot[i]) else np.nan
    n = P.shape[0]
    medf = np.array([_interp_row(i, 0.5)  for i in range(n)], float)
    edgf = np.array([_interp_row(i, edge) for i in range(n)], float)
    return medf, edgf

def sharpness_asymmetry(sig: np.ndarray) -> float:
    if sig.size < 3: return np.nan
    d1 = np.diff(sig)
    d2 = np.diff(d1)  # curvature proxy
    pk = int(np.argmax(sig)); tr = int(np.argmin(sig))
    if 1 <= pk < sig.size-1 and 1 <= tr < sig.size-1:
        curv_pk = -float(d2[pk-1])   # negative at a peak
        curv_tr =  float(d2[tr-1])   # positive at a trough
        return (curv_pk - curv_tr) / (abs(curv_pk) + abs(curv_tr) + EPS)
    return np.nan

def _moving_avg_1d(y, win):
    win = int(max(1, win))
    if win % 2 == 0:
        win += 1
    k = np.ones(win, float) / win
    return np.convolve(y, k, mode="same")

def _dominant_from_psd(freqs, psd_row, fmin=1.0, fmax=15.0):
    """Return (f0, bandwidth, Q) from a single-channel PSD using half-power width."""
    f = np.asarray(freqs, float)
    p = np.asarray(psd_row, float)
    m = (f >= fmin) & (f <= fmax) & np.isfinite(p)
    if not m.any():
        return np.nan, np.nan, np.nan
    f = f[m]; p = p[m]
    if f.size < 5 or np.nanmax(p) <= 0:
        return np.nan, np.nan, np.nan
    # smooth ~0.5 Hz worth of bins
    df = np.median(np.diff(f))
    w  = max(3, int(round(0.5 / max(df, 1e-6))))
    ps = _moving_avg_1d(np.nan_to_num(p, nan=0.0), w)
    i0 = int(np.argmax(ps))
    f0 = float(f[i0]); p0 = float(ps[i0])
    if p0 <= 0:
        return f0, np.nan, np.nan
    half = p0 / 2.0
    # search left
    il = i0
    while il > 0 and ps[il] > half:
        il -= 1
    # linear edge interpolate if possible
    fL = float(f[il]) if il == i0 else float(f[il] + (f[il+1]-f[il]) * (half - ps[il]) / max(ps[il+1]-ps[il], 1e-12))
    # search right
    ir = i0
    while ir < ps.size - 1 and ps[ir] > half:
        ir += 1
    fR = float(f[ir]) if ir == i0 else float(f[ir-1] + (f[ir]-f[ir-1]) * (half - ps[ir-1]) / max(ps[ir]-ps[ir-1], 1e-12))
    bw = max(0.0, fR - fL)
    Q  = (f0 / bw) if bw > 0 else np.nan
    return f0, bw, Q

def _dominant_track_stats(sig, fs, fmin=1.0, fmax=15.0, seg_sec=4.0, overlap=0.5):
    """
    Track dominant frequency over time from a spectrogram and summarize stability.
    Returns (std_hz, cv, slope_hz_per_min).
    """
    if np.std(sig) <= 1e-10:
        return np.nan, np.nan, np.nan
    nperseg = max(128, int(round(seg_sec * fs)))
    noverlap = int(round(nperseg * overlap))
    f, t, S = spectrogram(sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                          detrend="constant", scaling="density", mode="psd")
    m = (f >= fmin) & (f <= fmax)
    if not m.any() or S.shape[1] < 2:
        return np.nan, np.nan, np.nan
    f = f[m]; P = S[m, :]
    # per time slice, pick argmax
    idx = np.argmax(P, axis=0)
    f_t = f[idx]  # (T,)
    mu  = float(np.nanmean(f_t))
    std = float(np.nanstd(f_t))
    cv  = (std / mu) if mu > 0 else np.nan
    # slope (Hz per minute)
    try:
        slope_sec = np.polyfit(t, f_t, 1)[0]
        slope_min = float(slope_sec * 60.0)
    except Exception:
        slope_min = np.nan
    return std, cv, slope_min

def _norm_token(tok: str) -> str:
    t = tok.strip().upper()
    # sometimes people write Fp1, fp1, etc.
    return _TOKEN_ALIASES.get(t, t)

_HYPHEN_RX = re.compile(r"\s*[-–—]\s*")

def normalize_bipolar_name(name: str) -> str:
    """Return canonical bipolar name like 'F7-T3' (T7/T8/P7/P8 mapped)."""
    parts = _HYPHEN_RX.split(str(name).strip())
    if len(parts) != 2:
        return str(name).strip().upper().replace("–", "-").replace("—", "-")
    a, b = _norm_token(parts[0]), _norm_token(parts[1])
    return f"{a}-{b}"

def normalize_bipolar_names_array(names) -> np.ndarray:
    return np.array([normalize_bipolar_name(n) for n in names], dtype=str)

def _butter_band(sig, fs, lo, hi, order=4):
    sos = butter(order, [lo, hi], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, sig, axis=-1)

def _next_pow2(n: int) -> int:
    return 1 << (int(n - 1).bit_length())

def _rhythmicity_idx(sig: np.ndarray, fs: float, f_lo: float = 4.0, f_hi: float = 8.0,
                     target_hz: int = 100) -> np.ndarray:
    """
    Fast per-channel rhythmicity index in [f_lo,f_hi]:
      1) bandpass (sosfiltfilt),
      2) (optional) downsample to ~target_hz,
      3) FFT-based autocorrelation (linear, unbiased),
      4) max normalized AC in lags for 2–8 Hz periods (0.125–0.5 s).

    sig: (n_chan, L)
    returns: (n_chan,)
    """
    x = _butter_band(sig, fs, f_lo, f_hi)              # (n_chan, L)
    # center
    x = x - np.nanmean(x, axis=-1, keepdims=True)

    # Downsample (after bandpass) to reduce N; keep Nyquist well above 8 Hz
    step = max(1, int(round(fs / target_hz)))
    if step > 1:
        x = x[:, ::step]
        fs_ds = fs / step
    else:
        fs_ds = fs

    n_chan, n = x.shape
    if n < 8:
        return np.full((n_chan,), np.nan, float)

    # FFT-based linear autocorrelation (same for all channels)
    nfft = _next_pow2(2 * n - 1)
    X = np.fft.rfft(x, n=nfft, axis=1)
    S = X * np.conj(X)
    ac_full = np.fft.irfft(S, n=nfft, axis=1)          # shape (n_chan, nfft)
    ac = ac_full[:, :n]                                 # lags 0..n-1

    # Unbiased normalization (divide by number of overlapping samples)
    denom = (n - np.arange(n)).astype(float)
    ac = ac / (denom[None, :] + EPS)

    # Normalize by lag-0 energy
    ac0 = ac[:, 0:1] + EPS
    ac_norm = ac / ac0

    # lag range for 2–8 Hz periods
    lag_lo = int(max(1, round(0.125 * fs_ds)))
    lag_hi = int(min(n - 1, round(0.5 * fs_ds)))
    if lag_hi <= lag_lo:
        return np.full((n_chan,), np.nan, float)

    # max in the band-lag range
    out = np.nanmax(ac_norm[:, lag_lo:lag_hi + 1], axis=1)
    return out

def _spec_shape(band_mask, psd_chxf):
    band_psd = psd_chxf[:, band_mask]  # (n_chan, n_fband)
    # geometric mean (avoid zeros)
    gm = np.exp(np.nanmean(np.log(band_psd + 1e-20), axis=1))
    am = np.nanmean(band_psd, axis=1)
    flatness = gm / (am + 1e-20)
    crest = (np.nanmax(band_psd, axis=1) + 1e-20) / (am + 1e-20)
    return flatness, crest  # (n_chan,), (n_chan,)

def _safe_ratio(a, b):
    return (a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else np.nan

def _safe_ai(a, b):
    s = a + b
    return ((a - b) / s) if (np.isfinite(a) and np.isfinite(b) and s > 0) else np.nan

def _safe_logratio(a, b):
    return (np.log10(a + EPS) - np.log10(b + EPS)) if (np.isfinite(a) and np.isfinite(b)) else np.nan

def _region_median(arr, idx):
    return np.nanmedian(arr[idx]) if idx.size else np.nan

def _region_median_ts(mat, idx):
    if idx.size == 0 or mat.size == 0:
        return np.full((mat.shape[1] if mat.ndim == 2 else 0,), np.nan, float)
    return np.nanmedian(mat[idx, :], axis=0)

def _summarize_ts(ts, t):
    """Return 10 stats: mean, cv, slope/min, pct_change, auc_norm, volatility, time_to_peak, n_peaks, dwell_high, half_time."""
    ts = np.asarray(ts, float)
    t  = np.asarray(t,  float)
    if ts.size == 0 or t.size == 0 or np.all(~np.isfinite(ts)):
        return np.array([np.nan]*10, float)

    mu = np.nanmean(ts)
    sd = np.nanstd(ts)
    cv = sd / (mu + EPS)

    finite = np.isfinite(ts)
    if finite.sum() >= 2:
        slope_sec = np.polyfit(t[finite], ts[finite], 1)[0]
        slope_min = slope_sec * 60.0
        first = ts[np.where(finite)[0][0]]
        last  = ts[np.where(finite)[0][-1]]
        pct_change = (last - first) / (first + EPS)
    else:
        slope_min, pct_change = np.nan, np.nan

    if t.size >= 2:
        auc = np.trapezoid(np.nan_to_num(ts, nan=mu), t) / (t[-1] - t[0])

    else:
        auc = mu

    vol = np.nanstd(np.diff(ts)) / (mu + EPS) if ts.size >= 2 else np.nan
    t2p = t[np.nanargmax(ts)] if np.isfinite(ts).any() else np.nan

    thr = np.nanmedian(ts) + 0.5*np.nanstd(ts)
    peaks, _ = find_peaks(np.nan_to_num(ts, nan=np.nanmedian(ts)), height=thr)
    n_peaks = float(peaks.size)
    dwell_high = float(np.nanmean(ts > np.nanmedian(ts)))

    if t.size >= 2:
        seg_areas = 0.5*(ts[:-1] + ts[1:]) * np.diff(t)
        csum = np.cumsum(np.nan_to_num(seg_areas, nan=0.0))
        t_half = t[min(np.searchsorted(csum, 0.5*csum[-1]) + 1, t.size-1)] if (csum.size and csum[-1] > 0) else np.nan
    else:
        t_half = np.nan

    return np.array([mu, cv, slope_min, pct_change, auc, vol, t2p, n_peaks, dwell_high, t_half], float)

def _overlap(a1, a2, b1, b2):
    return max(0.0, min(a2, b2) - max(a1, b1))

def _band_edges_dwt(fs, J):
    """Detail Dj ~ [fs/2^(j+1), fs/2^j), J>=1. AJ ~ [0, fs/2^(J+1))."""
    detail_edges = [(fs / (2**(j+1)), fs / (2**j)) for j in range(1, J + 1)]
    A_edge = (0.0, fs / (2**(J + 1)))
    return detail_edges, A_edge

def _choose_level(fs, L, wavelet_name='db4', target_A_high=1.0, cap=10):
    """Pick J so AJ's high-edge <= target_A_high (e.g., ~1 Hz)."""
    w = pywt.Wavelet(wavelet_name)
    Jmax = min(pywt.dwt_max_level(L, w.dec_len), cap)
    J = 1
    for j in range(1, Jmax + 1):
        if fs / (2**(j + 1)) <= target_A_high:
            J = j
    return J

def bandpower_temporal_features(x, sfreq, ind_lu, ind_ru, ind_lp, ind_rp,
                                seg_sec=4.0, overlap=0.5, bands=None, prefix="ts_",
                                return_names=False):
    """Short-time bandpower evolution stats per region."""
    if bands is None:
        bands = BANDS

    x = np.asarray(x, np.float32)
    n_chan, L = x.shape
    nperseg = max(128, min(L, int(round(seg_sec * sfreq))))
    noverlap = int(round(nperseg * overlap))

    # time grid from first non-flat channel
    t = None
    for ch in range(n_chan):
        if np.std(x[ch]) > 1e-10:
            f, t, _ = spectrogram(x[ch], fs=sfreq, window="hann",
                                  nperseg=nperseg, noverlap=noverlap,
                                  detrend="constant", scaling="density", mode="psd")
            break

    names, feats = [], []
    if t is None:
        # all flat
        for band in bands:
            for reg in ("lu","ru","lp","rp"):
                names += [f"{prefix}{band}_{reg}_{nm}" for nm in
                          ["mean","cv","slope_per_min","pct_change","auc_norm",
                           "volatility","time_to_peak","n_peaks","dwell_high","half_time"]]
        feats = np.array([np.nan]*len(names), float)
        return (feats, names) if return_names else feats

    # compute per-channel bandpower time series
    T = t.size
    BP = {band: np.full((n_chan, T), np.nan, float) for band in bands}
    for ch in range(n_chan):
        if np.std(x[ch]) <= 1e-10:
            continue
        _, _, Sxx = spectrogram(x[ch], fs=sfreq, window="hann",
                                nperseg=nperseg, noverlap=noverlap,
                                detrend="constant", scaling="density", mode="psd")
        for band, (flo, fhi) in bands.items():
            mask = (f >= flo) & (f < fhi)
            if mask.any():
                # BP[band][ch, :] = np.trapz(Sxx[mask, :], f[mask], axis=0)
                BP[band][ch, :] = np.trapezoid(Sxx[mask, :], f[mask], axis=0)


    reg_idx = {"lu": ind_lu, "ru": ind_ru, "lp": ind_lp, "rp": ind_rp}
    for band in bands:
        for reg_name, idx in reg_idx.items():
            ts = _region_median_ts(BP[band], idx)
            stats = _summarize_ts(ts, t)
            feats.append(stats)
            names += [f"{prefix}{band}_{reg_name}_{nm}" for nm in
                      ["mean","cv","slope_per_min","pct_change","auc_norm",
                       "volatility","time_to_peak","n_peaks","dwell_high","half_time"]]
    feats = np.concatenate(feats, axis=0)
    return (feats, names) if return_names else feats

def hjorth_params(x: np.ndarray, axis: int = -1):
    """
    Return per-channel Hjorth activity, mobility, complexity.
    x: (n_chan, L)
    """
    x = np.asarray(x, float)
    var0 = np.var(x, axis=axis)
    dx   = np.diff(x, axis=axis)
    var1 = np.var(dx, axis=axis)
    ddx  = np.diff(dx, axis=axis)
    var2 = np.var(ddx, axis=axis)

    activity   = var0
    mobility   = np.sqrt((var1 + EPS) / (var0 + EPS))
    complexity = np.sqrt((var2 + EPS) / (var1 + EPS)) / (mobility + EPS)
    return activity, mobility, complexity  # each shape: (n_chan,)

def teager_energy_mean(x: np.ndarray, axis: int = -1):
    """
    Per-channel mean absolute TKEO.
    x: (n_chan, L) -> returns (n_chan,)
    """
    x = np.asarray(x, float)
    # roll-based vectorization along last axis
    x0 = np.take(x, indices=range(0, x.shape[axis]-2), axis=axis)
    x1 = np.take(x, indices=range(1, x.shape[axis]-1), axis=axis)
    x2 = np.take(x, indices=range(2, x.shape[axis]   ), axis=axis)
    tke = x1**2 - x0 * x2
    return np.mean(np.abs(tke), axis=axis)

def robust_amp_stats(x: np.ndarray, axis: int = -1):
    """
    Per-channel robust amplitude stats.
    Returns: mad, iqr, ptp, p95  (each shape: (n_chan,))
    """
    x = np.asarray(x, float)
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis)

    q75 = np.percentile(x, 75, axis=axis)
    q25 = np.percentile(x, 25, axis=axis)
    iqr = q75 - q25

    ptp = np.max(x, axis=axis) - np.min(x, axis=axis)
    p95 = np.percentile(x, 95, axis=axis)
    return mad, iqr, ptp, p95

def skew_kurtosis(x: np.ndarray, axis: int = -1):
    """
    Per-channel skewness and excess kurtosis (Fisher).
    """
    x = np.asarray(x, float)
    sk = skew(x, axis=axis, bias=False, nan_policy="omit")
    ku = kurtosis(x, axis=axis, fisher=True, bias=False, nan_policy="omit")
    return sk, ku

def band_ratios_per_region(delta: float, theta: float, alpha: float, beta: float):
    """
    Compute θ/δ, β/θ, (α+β)/(δ+θ) from *linear* band powers for one region.
    Returns: th_by_de, be_by_th, high_by_low
    """
    th_by_de   = (theta / delta) if (np.isfinite(theta) and np.isfinite(delta) and delta > 0) else np.nan
    be_by_th   = (beta  / theta) if (np.isfinite(beta)  and np.isfinite(theta) and theta > 0) else np.nan
    high_by_low= ((alpha + beta) / (delta + theta)) if (np.isfinite(alpha) and np.isfinite(beta)
                                                       and (delta + theta) > 0) else np.nan
    return th_by_de, be_by_th, high_by_low

def check_window_quality(win: np.ndarray,
                         var_thresh: float = 1e-12,
                         max_bad_ch_frac: float = 0.3):
    """
    QC for a (n_chan, L) EEG window.

    Logic:
      - Mark channels bad if they have any NaN/Inf OR variance < var_thresh.
      - If too many channels are bad, reject the whole window.
      - Otherwise return indices of good channels so we can drop only those.

    Returns:
        ok    : bool
        info  : dict
            if ok:
                {
                    "reason": "ok",
                    "good_idx": np.ndarray[int],
                    "bad_idx": np.ndarray[int],
                }
            else:
                { "reason": "...", ... }
    """
    win = np.asarray(win)
    if win.ndim != 2:
        return False, {"reason": "bad_shape", "shape": win.shape}

    n_chan, L = win.shape

    # Per-channel non-finite check
    finite = np.isfinite(win)
    bad_nan = ~np.all(finite, axis=1)

    # Per-channel variance (ignoring NaNs)
    var_per_ch = np.nanvar(win, axis=1, dtype=np.float64)
    bad_lowvar = var_per_ch < var_thresh

    # Any bad criterion -> bad channel
    bad_ch = bad_nan | bad_lowvar
    bad_idx = np.where(bad_ch)[0]
    good_idx = np.where(~bad_ch)[0]

    n_bad = int(bad_idx.size)
    bad_frac = n_bad / max(n_chan, 1)

    if good_idx.size == 0:
        return False, {
            "reason": "no_good_channels",
            "n_chan": int(n_chan),
            "var_thresh": var_thresh,
        }

    # If too many channels are garbage, drop whole window
    if bad_frac > max_bad_ch_frac:
        return False, {
            "reason": "too_many_bad_channels",
            "n_bad": n_bad,
            "n_chan": int(n_chan),
            "bad_indices": bad_idx.tolist(),
            "var_thresh": var_thresh,
            "max_bad_ch_frac": max_bad_ch_frac,
        }

    # Otherwise: window is OK, but we will ignore bad_idx downstream
    return True, {
        "reason": "ok",
        "good_idx": good_idx,
        "bad_idx": bad_idx,
    }

# -----------------------------------------------------------------------------
# 1) Load a saved .npz sample file
# -----------------------------------------------------------------------------
def load_sample_npz(npz_path: str) -> dict:
    """
    Load one of the .npz files produced by the pipeline.

    Returns a dict with:
        win60         : (N, n_chan, L) float32   – 60 s windows
        labels        : (N,) int64               – 0/1
        win_start_sec : (N,) float64
        win_end_sec   : (N,) float64
        win_start_unix: (N,) float64 (NaN if unknown)
        win_end_unix  : (N,) float64 (NaN if unknown)
        chan_names    : (n_chan,) <U
        sfreq         : float
        file_id       : str (basename without extension)
    """
    with np.load(npz_path, allow_pickle=False) as npz:
        sample = {
            "win60": npz["win60"],
            "labels": npz["labels"],
            "win_start_sec": npz["win_start_sec"],
            "win_end_sec": npz["win_end_sec"],
            "win_start_unix": npz["win_start_unix"],
            "win_end_unix": npz["win_end_unix"],
            "chan_names": npz["chan_names"].astype(str),
            "sfreq": float(npz["sfreq"]),
        }
    sample["file_id"] = os.path.splitext(os.path.basename(npz_path))[0]
    return sample

# -----------------------------------------------------------------------------
# 2) Iterate windows (yields data + metadata per window)
# -----------------------------------------------------------------------------
def iter_windows(sample: dict):
    """
    Yield (win_idx, win, label, meta) for each 60 s window in a loaded sample.
        win      : (n_chan, L) float32
        label    : int
        meta     : dict with start/end (sec & unix), sfreq, chan_names, file_id
    """
    X = sample["win60"]
    y = sample["labels"]
    N = int(X.shape[0])
    for i in range(N):
        win = X[i]
        meta = {
            "file_id": sample["file_id"],
            "win_idx": i,
            "start_sec": float(sample["win_start_sec"][i]),
            "end_sec": float(sample["win_end_sec"][i]),
            "start_unix": float(sample["win_start_unix"][i]),
            "end_unix": float(sample["win_end_unix"][i]),
            "sfreq": sample["sfreq"],
            "chan_names": sample["chan_names"],
        }
        yield i, win, int(y[i]), meta

# -----------------------------------------------------------------------------
# 3) Feature extraction
# -----------------------------------------------------------------------------
def extract_features(win: np.ndarray,
                                 sfreq: float,
                                 chan_names: np.ndarray | list[str],
                                 return_names: bool = False):
    """
    Compute per-region time-domain, Welch-PSD, wavelet, temporal-evolution, and
    additional morphology features (Hjorth, TKEO, robust stats, skew/kurtosis, extra ratios).

    Returns:
        feat  : np.ndarray, shape (n_features,)
        names : list[str] (when return_names=True)
    """
    # ---------- regions ------------------------------------------------------
    chan_names = normalize_bipolar_names_array(np.asarray(chan_names, dtype=str))

    ind_lu = np.where(np.isin(chan_names, LEFT_UP   ))[0]
    ind_ru = np.where(np.isin(chan_names, RIGHT_UP  ))[0]
    ind_lp = np.where(np.isin(chan_names, LEFT_POST ))[0]
    ind_rp = np.where(np.isin(chan_names, RIGHT_POST))[0]
    regions = [("lu", ind_lu), ("ru", ind_ru), ("lp", ind_lp), ("rp", ind_rp)]

    # ---------- window prep --------------------------------------------------
    x = np.asarray(win, dtype=np.float32)          # (n_chan, L)
    n_chan, L = x.shape
    nonflat = np.std(x, axis=1) > 1e-10

    names: list[str] = []
    feats: list[float] = []
    
    # ---- Global PLV features (2–30 Hz; no >35 Hz) ---------------------------
    for (blo, bhi, tag) in [(2.0, 4.0, "24"), (4.0, 8.0, "48"), (8.0, 13.0, "813"), (13.0, 30.0, "1330")]:
        g = _band_global_plv_features(x, sfreq, blo, bhi, regions, nonflat)
        feats += [g["mean_plv_all"], g["eig_plv_all"],
                  g["mean_plv_lu"], g["mean_plv_ru"], g["mean_plv_lp"], g["mean_plv_rp"]]
        names += [f"plv_mean_all_{tag}", f"plv_leading_eig_{tag}",
                  f"plv_mean_lu_{tag}", f"plv_mean_ru_{tag}", f"plv_mean_lp_{tag}", f"plv_mean_rp_{tag}"]
    
    # -------------------------------------------------------------------------
    for reg, idx in regions:
        vals = [ _swi_3hz(x[i], sfreq) for i in idx if nonflat[i] ]
        if vals:
            r = np.nanmedian([v[0] for v in vals]); sw = np.nanmedian([v[1] for v in vals]); ww = np.nanmedian([v[2] for v in vals])
        else:
            r = sw = ww = np.nan
        feats += [r, sw, ww]
        names += [f"swi3_rate_per_min_{reg}", f"swi3_spike_width_med_{reg}", f"swi3_wave_width_med_{reg}"]
    # ---------- time-domain (per region) -------------------------------------
    rms_per_ch = np.sqrt((x * x).mean(axis=1) + 1e-12)
    ll_per_ch  = np.mean(np.abs(np.diff(x, axis=1)), axis=1)
    zc_per_ch  = (np.sum((x[:, 1:] * x[:, :-1]) < 0.0, axis=1) * sfreq / max(1, L - 1))
    # ignore flat channels in medians
    rms_per_ch[~nonflat] = np.nan
    ll_per_ch[~nonflat]  = np.nan
    zc_per_ch[~nonflat]  = np.nan
    # -------------------------------------------------------------------------
    for reg, idx in regions:
        # RMS
        rms_med, rms_p95, rms_diff = _region_med_p95_diff(rms_per_ch, idx)
        # Line length
        ll_med, ll_p95, ll_diff = _region_med_p95_diff(ll_per_ch, idx)
        # Zero-cross rate
        zc_med, zc_p95, zc_diff = _region_med_p95_diff(zc_per_ch, idx)
    
        feats += [rms_med, rms_p95, rms_diff,
                  ll_med,  ll_p95,  ll_diff,
                  zc_med,  zc_p95,  zc_diff]
    
        names += [f"td_rms_{reg}_med", f"td_rms_{reg}_p95", f"td_rms_{reg}_p95_minus_med",
                  f"td_linelen_{reg}_med", f"td_linelen_{reg}_p95", f"td_linelen_{reg}_p95_minus_med",
                  f"td_zero_cross_rate_{reg}_med", f"td_zero_cross_rate_{reg}_p95", f"td_zero_cross_rate_{reg}_p95_minus_med"]
    # -------------------------------------------------------------------------
    spike_band = _butter_band(x, sfreq, 3.0, 20.0)
    
    sa = np.array([sharpness_asymmetry(spike_band[ch]) if nonflat[ch] else np.nan
               for ch in range(n_chan)])

    for reg, idx in regions:
        med, hi, diff = _region_med_p95_diff(sa, idx)
        feats += [med, hi, diff]
        names += [
            f"sharpness_asymmetry_3_20Hz_{reg}_med",
            f"sharpness_asymmetry_3_20Hz_{reg}_p95",
            f"sharpness_asymmetry_3_20Hz_{reg}_p95_minus_med",
        ]
    # ---------- Welch PSD ----------------------------------------------------
    nperseg = max(256, min(L, int(round(4 * sfreq))))
    noverlap = nperseg // 2
    freqs, psd = welch(x, fs=sfreq, window="hann",
                       nperseg=nperseg, noverlap=noverlap,
                       detrend="constant", return_onesided=True,
                       scaling="density", axis=1, average="mean")

    def bandpower(f_lo, f_hi):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not mask.any():
            return np.full(n_chan, np.nan, np.float32)
        return np.trapezoid(psd[:, mask], freqs[mask], axis=1).astype(np.float32)    
    # -------------------------------------------------------------------------
    bp_delta = bandpower(*BANDS["delta"])
    bp_theta = bandpower(*BANDS["theta"])
    bp_alpha = bandpower(*BANDS["alpha"])
    bp_beta  = bandpower(*BANDS["beta"])
    for arr in (bp_delta, bp_theta, bp_alpha, bp_beta):
        arr[~nonflat] = np.nan
    
    band_stats = {}  # store stats for asymmetry later
    
    for reg, idx in (("lu", ind_lu), ("ru", ind_ru), ("lp", ind_lp), ("rp", ind_rp)):
        d_med, d_p95, d_diff = _region_med_p95_diff(bp_delta, idx)
        t_med, t_p95, t_diff = _region_med_p95_diff(bp_theta, idx)
        a_med, a_p95, a_diff = _region_med_p95_diff(bp_alpha, idx)
        b_med, b_p95, b_diff = _region_med_p95_diff(bp_beta,  idx)
    
        band_stats[reg] = dict(
            d=(d_med, d_p95, d_diff),
            t=(t_med, t_p95, t_diff),
            a=(a_med, a_p95, a_diff),
            b=(b_med, b_p95, b_diff),
        )
    
        # log-median powers + ADR based on medians
        feats += [
            np.log10(d_med + EPS),
            np.log10(t_med + EPS),
            np.log10(a_med + EPS),
            np.log10(b_med + EPS),
            _safe_ratio(a_med, d_med),
        ]
        names += [
            f"welch_log_delta_{reg}_med",
            f"welch_log_theta_{reg}_med",
            f"welch_log_alpha_{reg}_med",
            f"welch_log_beta_{reg}_med",
            f"welch_adr_alpha_over_delta_{reg}_med",
        ]
        # ---------------------------------------------------------------------
        # focality (robust): p95 & (p95 - median)
        feats += [d_p95, d_diff, t_p95, t_diff, a_p95, a_diff, b_p95, b_diff]
        names += [
            f"welch_delta_{reg}_p95", f"welch_delta_{reg}_p95_minus_med",
            f"welch_theta_{reg}_p95", f"welch_theta_{reg}_p95_minus_med",
            f"welch_alpha_{reg}_p95", f"welch_alpha_{reg}_p95_minus_med",
            f"welch_beta_{reg}_p95",  f"welch_beta_{reg}_p95_minus_med",
        ]
        # ---------------------------------------------------------------------
        # Relative Welch band powers (based on medians)
        total_bp = d_med + t_med + a_med + b_med
        feats += [
            _safe_ratio(d_med, total_bp),
            _safe_ratio(t_med, total_bp),
            _safe_ratio(a_med, total_bp),
            _safe_ratio(b_med, total_bp),
        ]
        names += [
            f"welch_rel_delta_{reg}",
            f"welch_rel_theta_{reg}",
            f"welch_rel_alpha_{reg}",
            f"welch_rel_beta_{reg}",
        ]
    # -------------------------------------------------------------------------
    # retrieve medians for asymmetry / A-P gradients
    d_lu = band_stats["lu"]["d"][0]; d_ru = band_stats["ru"]["d"][0]
    d_lp = band_stats["lp"]["d"][0]; d_rp = band_stats["rp"]["d"][0]
    t_lu = band_stats["lu"]["t"][0]; t_ru = band_stats["ru"]["t"][0]
    t_lp = band_stats["lp"]["t"][0]; t_rp = band_stats["rp"]["t"][0]
    a_lu = band_stats["lu"]["a"][0]; a_ru = band_stats["ru"]["a"][0]
    a_lp = band_stats["lp"]["a"][0]; a_rp = band_stats["rp"]["a"][0]
    b_lu = band_stats["lu"]["b"][0]; b_ru = band_stats["ru"]["b"][0]
    b_lp = band_stats["lp"]["b"][0]; b_rp = band_stats["rp"]["b"][0]

    # asymmetry & A-P gradients
    # delta
    feats += [_safe_logratio(d_lu,d_ru), _safe_ai(d_lu,d_ru), _safe_logratio(d_lp,d_rp), _safe_ai(d_lp,d_rp),
              _safe_logratio(d_lu,d_lp), _safe_ai(d_lu,d_lp), _safe_logratio(d_ru,d_rp), _safe_ai(d_ru,d_rp),
              _safe_logratio(np.nanmedian([d_lu,d_ru]), np.nanmedian([d_lp,d_rp])),
              _safe_ai(np.nanmedian([d_lu,d_ru]), np.nanmedian([d_lp,d_rp]))]
    names += ["welch_delta_hemi_logratio_up","welch_delta_hemi_ai_up","welch_delta_hemi_logratio_post","welch_delta_hemi_ai_post",
              "welch_delta_ap_logratio_left","welch_delta_ap_ai_left","welch_delta_ap_logratio_right","welch_delta_ap_ai_right",
              "welch_delta_ap_logratio_global","welch_delta_ap_ai_global"]
    # -------------------------------------------------------------------------
    # theta
    feats += [_safe_logratio(t_lu,t_ru), _safe_ai(t_lu,t_ru), _safe_logratio(t_lp,t_rp), _safe_ai(t_lp,t_rp),
              _safe_logratio(t_lu,t_lp), _safe_ai(t_lu,t_lp), _safe_logratio(t_ru,t_rp), _safe_ai(t_ru,t_rp),
              _safe_logratio(np.nanmedian([t_lu,t_ru]), np.nanmedian([t_lp,t_rp])),
              _safe_ai(np.nanmedian([t_lu,t_ru]), np.nanmedian([t_lp,t_rp]))]
    names += ["welch_theta_hemi_logratio_up","welch_theta_hemi_ai_up","welch_theta_hemi_logratio_post","welch_theta_hemi_ai_post",
              "welch_theta_ap_logratio_left","welch_theta_ap_ai_left","welch_theta_ap_logratio_right","welch_theta_ap_ai_right",
              "welch_theta_ap_logratio_global","welch_theta_ap_ai_global"]
    # -------------------------------------------------------------------------
    # alpha
    feats += [_safe_logratio(a_lu,a_ru), _safe_ai(a_lu,a_ru), _safe_logratio(a_lp,a_rp), _safe_ai(a_lp,a_rp),
              _safe_logratio(a_lu,a_lp), _safe_ai(a_lu,a_lp), _safe_logratio(a_ru,a_rp), _safe_ai(a_ru,a_rp),
              _safe_logratio(np.nanmedian([a_lu,a_ru]), np.nanmedian([a_lp,a_rp])),
              _safe_ai(np.nanmedian([a_lu,a_ru]), np.nanmedian([a_lp,a_rp]))]
    names += ["welch_alpha_hemi_logratio_up","welch_alpha_hemi_ai_up","welch_alpha_hemi_logratio_post","welch_alpha_hemi_ai_post",
              "welch_alpha_ap_logratio_left","welch_alpha_ap_ai_left","welch_alpha_ap_logratio_right","welch_alpha_ap_ai_right",
              "welch_alpha_ap_logratio_global","welch_alpha_ap_ai_global"]
    # -------------------------------------------------------------------------
    # beta
    feats += [_safe_logratio(b_lu,b_ru), _safe_ai(b_lu,b_ru), _safe_logratio(b_lp,b_rp), _safe_ai(b_lp,b_rp),
              _safe_logratio(b_lu,b_lp), _safe_ai(b_lu,b_lp), _safe_logratio(b_ru,b_rp), _safe_ai(b_ru,b_rp),
              _safe_logratio(np.nanmedian([b_lu,b_ru]), np.nanmedian([b_lp,b_rp])),
              _safe_ai(np.nanmedian([b_lu,b_ru]), np.nanmedian([b_lp,b_rp]))]
    names += ["welch_beta_hemi_logratio_up","welch_beta_hemi_ai_up","welch_beta_hemi_logratio_post","welch_beta_hemi_ai_post",
              "welch_beta_ap_logratio_left","welch_beta_ap_ai_left","welch_beta_ap_logratio_right","welch_beta_ap_ai_right",
              "welch_beta_ap_logratio_global","welch_beta_ap_ai_global"]
    # -------------------------------------------------------------------------
    # Alpha peak frequency (8–13 Hz) per region
    alpha_pk = np.full(n_chan, np.nan, float)
    for ch in range(n_chan):
        if not nonflat[ch]:
            continue
        f0, _, _ = _dominant_from_psd(freqs, psd[ch, :], fmin=8.0, fmax=13.0)
        alpha_pk[ch] = f0
    
    alpha_pk[~nonflat] = np.nan
    for reg, idx in regions:
        feats.append(_region_median(alpha_pk, idx))
        names.append(f"alpha_peak_hz_{reg}")
    # ---------- Band-limited amplitude envelope stats  -----------------------
    for (blo, bhi, tag) in [(4.0, 30.0, "4_30"), (8.0, 30.0, "8_30")]:
        xb = _butter_band(x, sfreq, blo, bhi)
        env = np.abs(hilbert(xb, axis=1))
        # ignore flat channels
        env[~nonflat, :] = np.nan
    
        env_mean = np.nanmean(env, axis=1)
        env_std  = np.nanstd(env, axis=1)
        env_cv   = env_std / (env_mean + EPS)
    
        for reg, idx in regions:
            feats += [
                _region_median(env_mean, idx),
                _region_median(env_cv,   idx),
            ]
            names += [
                f"env_mean_{tag}_{reg}",
                f"env_cv_{tag}_{reg}",
            ]
    # -------------------------------------------------------------------------
    # Alpha burstiness: fraction of time alpha envelope is high
    xb_al = _butter_band(x, sfreq, *BANDS["alpha"])
    env_al = np.abs(hilbert(xb_al, axis=1))
    env_al[~nonflat, :] = np.nan
    
    # robust high-threshold per channel: median + 1 * MAD (cheap, stable)
    med_al = np.nanmedian(env_al, axis=1, keepdims=True)
    mad_al = np.nanmedian(np.abs(env_al - med_al), axis=1, keepdims=True) + EPS
    thr_al = med_al + 1.0 * mad_al
    
    high_frac_al = np.nanmean(env_al > thr_al, axis=1)
    high_frac_al[~nonflat] = np.nan
    
    for reg, idx in regions:
        feats.append(_region_median(high_frac_al, idx))
        names.append(f"alpha_burst_highfrac_{reg}")
    # -------------------------------------------------------------------------
    # Spectral shape (flatness, crest) in delta/theta/alpha/beta (0–35 Hz)
    mask_de = (freqs >= BANDS["delta"][0]) & (freqs < BANDS["delta"][1])
    mask_th = (freqs >= BANDS["theta"][0]) & (freqs < BANDS["theta"][1])
    mask_al = (freqs >= BANDS["alpha"][0]) & (freqs < BANDS["alpha"][1])
    mask_be = (freqs >= BANDS["beta"][0])  & (freqs < min(35.0, BANDS["beta"][1]))
    
    flat_de, crest_de = _spec_shape(mask_de, psd)
    flat_th, crest_th = _spec_shape(mask_th, psd)
    flat_al, crest_al = _spec_shape(mask_al, psd)
    flat_be, crest_be = _spec_shape(mask_be, psd)
    
    for arr in (flat_de, crest_de,
                flat_th, crest_th,
                flat_al, crest_al,
                flat_be, crest_be):
        arr[~nonflat] = np.nan
    
    for reg, idx in regions:
        feats += [
            _region_median(flat_de, idx), _region_median(crest_de, idx),
            _region_median(flat_th, idx), _region_median(crest_th, idx),
            _region_median(flat_al, idx), _region_median(crest_al, idx),
            _region_median(flat_be, idx), _region_median(crest_be, idx),
        ]
        names += [
            f"shape_flatness_delta_{reg}", f"shape_crest_delta_{reg}",
            f"shape_flatness_theta_{reg}", f"shape_crest_theta_{reg}",
            f"shape_flatness_alpha_{reg}", f"shape_crest_alpha_{reg}",
            f"shape_flatness_beta_{reg}",  f"shape_crest_beta_{reg}",
        ]
    # -------------------------------------------------------------------------
    rh_th = _rhythmicity_idx(x, sfreq)  # x is (n_chan, L)
    rh_th[~nonflat] = np.nan
    for reg, idx in regions:
        feats.append(_region_median(rh_th, idx))
        names.append(f"theta_rhythmicity_autocorr_{reg}")
    # -------------------------------------------------------------------------
    name_to_idx = {n:i for i,n in enumerate(chan_names.tolist())}
    def _median_band_coh(pairs, f_lo, f_hi):
        values = []
        for a,b in pairs:
            ia, ib = name_to_idx.get(a), name_to_idx.get(b)
            if ia is None or ib is None: continue
            if np.std(x[ia]) < 1e-10 or np.std(x[ib]) < 1e-10: continue
            f, Cxy = coherence(x[ia], x[ib], fs=sfreq, nperseg=max(256, int(2*sfreq)))
            m = (f >= f_lo) & (f < f_hi)
            if m.any():
                values.append(np.nanmedian(Cxy[m]))
        return (np.nanmedian(values) if values else np.nan)
    coh_theta_post = _median_band_coh(HOMOL_POST_PAIRS, *BANDS["theta"])
    coh_alpha_post = _median_band_coh(HOMOL_POST_PAIRS, *BANDS["alpha"])
    feats += [coh_theta_post, coh_alpha_post]
    names += ["coh_theta_posterior_LR_median", "coh_alpha_posterior_LR_median"]
    # --- Dominant frequency / bandwidth (1–15 Hz) per channel ----------------
    dom_f   = np.full(n_chan, np.nan, float)
    dom_bw  = np.full(n_chan, np.nan, float)
    dom_Q   = np.full(n_chan, np.nan, float)
    dom_std = np.full(n_chan, np.nan, float)   # temporal stability (std over time)
    dom_cv  = np.full(n_chan, np.nan, float)   # temporal stability (CV)
    dom_slp = np.full(n_chan, np.nan, float)   # slope Hz/min over the window
    
    for ch in range(n_chan):
        if not nonflat[ch]:
            continue
        f0, bw, Q = _dominant_from_psd(freqs, psd[ch, :], fmin=1.0, fmax=15.0)
        dom_f[ch], dom_bw[ch], dom_Q[ch] = f0, bw, Q
        s_std, s_cv, s_slope = _dominant_track_stats(x[ch, :], sfreq, fmin=1.0, fmax=15.0,
                                                     seg_sec=4.0, overlap=0.5)
        dom_std[ch], dom_cv[ch], dom_slp[ch] = s_std, s_cv, s_slope
    
    # aggregate to regions (medians)
    for reg, idx in regions:
        feats += [
            _region_median(dom_f,   idx),
            _region_median(dom_bw,  idx),
            _region_median(dom_Q,   idx),
            _region_median(dom_std, idx),
            _region_median(dom_cv,  idx),
            _region_median(dom_slp, idx),
        ]
        names += [
            f"domfreq_hz_{reg}",
            f"domfreq_bw_hz_{reg}",
            f"domfreq_Q_{reg}",
            f"domfreq_std_over_time_hz_{reg}",
            f"domfreq_cv_over_time_{reg}",
            f"domfreq_slope_hz_per_min_{reg}",
        ]
    # -------------------------------------------------------------------------
    H = spectral_entropy(psd, freqs)
    slope, _ = spectral_slope_intercept(psd, freqs)
    mf, sef95 = spectral_median_edge(psd, freqs, edge=0.95)
    
    for arr, base_name in (
        (H,     "spec_entropy_1_35"),
        (slope, "spec_slope_2_35"),
        (mf,    "spec_medianfreq_1_35"),
        (sef95, "spec_edge95_1_35"),
    ):
        arr[~nonflat] = np.nan
        for reg, idx in (("lu", ind_lu), ("ru", ind_ru), ("lp", ind_lp), ("rp", ind_rp)):
            med, hi, diff = _region_med_p95_diff(arr, idx)
            feats += [med, hi, diff]
            names += [
                f"{base_name}_{reg}_med",
                f"{base_name}_{reg}_p95",
                f"{base_name}_{reg}_p95_minus_med",
            ]
    # -------------------------------------------------------------------------
    def _median_band_plv(pairs, lo, hi):
        vals=[]
        for a,b in pairs:
            ia,ib = name_to_idx.get(a), name_to_idx.get(b)
            if ia is None or ib is None or (not nonflat[ia]) or (not nonflat[ib]): continue
            vals.append(band_plv(x[ia], x[ib], sfreq, lo, hi))
        return np.nanmedian(vals) if vals else np.nan
        
    plv_th = _median_band_plv(HOMOL_POST_PAIRS, *BANDS["theta"])
    plv_al = _median_band_plv(HOMOL_POST_PAIRS, *BANDS["alpha"])
    plv_be = _median_band_plv(HOMOL_POST_PAIRS, *BANDS["beta"])    
    
    feats += [plv_th, plv_al, plv_be]
    names += ["plv_theta_postLR", "plv_alpha_postLR", "plv_beta_postLR"]
    # ---------- Wavelet features ---------------------------------------------
    J = _choose_level(sfreq, L, wavelet_name=WAVELET, target_A_high=1.0, cap=10)
    detail_edges, A_edge = _band_edges_dwt(sfreq, J)

    SWE   = np.full(n_chan, np.nan, float)
    E_del = np.full(n_chan, np.nan, float)
    E_the = np.full(n_chan, np.nan, float)
    E_alp = np.full(n_chan, np.nan, float)
    E_bet = np.full(n_chan, np.nan, float)

    for ch in range(n_chan):
        if not nonflat[ch]:
            continue
        sig = x[ch]
        coeffs = pywt.wavedec(sig, WAVELET, mode=W_MODE, level=J)  # [A_J, D_J, ..., D_1]
        cA, cDs = coeffs[0], coeffs[1:]
        E_A = float(np.sum(cA * cA))
        E_DJ_to_D1 = [float(np.sum(c * c)) for c in cDs]
        E_D1_to_DJ = E_DJ_to_D1[::-1]

        E_all = np.array(E_D1_to_DJ + [E_A], float)
        p = E_all / (E_all.sum() + EPS)
        SWE[ch] = -np.sum(p * np.log2(p + EPS))

        def eeg_band_energy(f1, f2):
            total = 0.0
            for E_sub, (lo, hi) in zip(E_D1_to_DJ, detail_edges):
                total += E_sub * (_overlap(lo, hi, f1, f2) / max(hi - lo, EPS))
            loA, hiA = A_edge
            total += E_A * (_overlap(loA, hiA, f1, f2) / max(hiA - loA, EPS))
            return total

        E_del[ch] = eeg_band_energy(*BANDS["delta"])
        E_the[ch] = eeg_band_energy(*BANDS["theta"])
        E_alp[ch] = eeg_band_energy(*BANDS["alpha"])
        E_bet[ch] = eeg_band_energy(*BANDS["beta"])
    # -------------------------------------------------------------------------
    for reg, idx in regions:
        swe_med, swe_p95, swe_diff = _region_med_p95_diff(SWE, idx)
        d_med,  d_p95,  d_diff  = _region_med_p95_diff(E_del, idx)
        t_med,  t_p95,  t_diff  = _region_med_p95_diff(E_the, idx)
        a_med,  a_p95,  a_diff  = _region_med_p95_diff(E_alp, idx)
        b_med,  b_p95,  b_diff  = _region_med_p95_diff(E_bet, idx)
    
        # SWE + log-energies from medians
        feats += [
            swe_med,
            np.log10(d_med + EPS),
            np.log10(t_med + EPS),
            np.log10(a_med + EPS),
            np.log10(b_med + EPS),
            _safe_ratio(a_med, d_med),
        ]
        names += [
            f"wav_swe_{reg}_med",
            f"wav_log_delta_{reg}_med",
            f"wav_log_theta_{reg}_med",
            f"wav_log_alpha_{reg}_med",
            f"wav_log_beta_{reg}_med",
            f"wav_adr_alpha_over_delta_{reg}_med",
        ]
        # ---------------------------------------------------------------------
        # focality (robust)
        feats += [
            swe_p95, swe_diff,
            d_p95,   d_diff,
            t_p95,   t_diff,
            a_p95,   a_diff,
            b_p95,   b_diff,
        ]
        names += [
            f"wav_swe_{reg}_p95", f"wav_swe_{reg}_p95_minus_med",
            f"wav_delta_{reg}_p95", f"wav_delta_{reg}_p95_minus_med",
            f"wav_theta_{reg}_p95", f"wav_theta_{reg}_p95_minus_med",
            f"wav_alpha_{reg}_p95", f"wav_alpha_{reg}_p95_minus_med",
            f"wav_beta_{reg}_p95",  f"wav_beta_{reg}_p95_minus_med",
        ]
        # ---------------------------------------------------------------------
        # relative band energies from medians (unchanged)
        S = d_med + t_med + a_med + b_med
        feats += [
            _safe_ratio(d_med, S),
            _safe_ratio(t_med, S),
            _safe_ratio(a_med, S),
            _safe_ratio(b_med, S),
        ]
        names += [
            f"wav_rel_delta_{reg}",
            f"wav_rel_theta_{reg}",
            f"wav_rel_alpha_{reg}",
            f"wav_rel_beta_{reg}",
        ]
    # ---------- Temporal evolution (spectrogram-based) -----------------------
    ts_feats, ts_names = bandpower_temporal_features(x, sfreq, ind_lu, ind_ru, ind_lp, ind_rp,
                                                     seg_sec=4.0, overlap=0.5, bands=BANDS,
                                                     prefix="ts_", return_names=True)
    feats += ts_feats.tolist()
    names += ts_names
    # ---------- EXTRA: Hjorth, TKEO, robust stats, skew/kurtosis, extra ratios
    act, mob, comp = hjorth_params(x, axis=1)
    tke = teager_energy_mean(x, axis=1)
    mad, iqr, ptp, p95 = robust_amp_stats(x, axis=1)
    sk, ku = skew_kurtosis(x, axis=1)
    # ignore flat in per-channel metrics
    for arr in (act, mob, comp, tke, mad, iqr, ptp, p95, sk, ku):
        arr[~nonflat] = np.nan

    for tag, arr in (("hjorth_activity", act),
                     ("hjorth_mobility",  mob),
                     ("hjorth_complexity",comp),
                     ("tke_mean",         tke),
                     ("amp_mad",          mad),
                     ("amp_iqr",          iqr),
                     ("amp_ptp",          ptp),
                     ("amp_p95",          p95),
                     ("skew",             sk),
                     ("kurtosis_excess",  ku)):
        for reg, idx in regions:
            med, hi, diff = _region_med_p95_diff(arr, idx)
            feats += [med, hi, diff]
            names += [
                f"{tag}_{reg}_med",
                f"{tag}_{reg}_p95",
                f"{tag}_{reg}_p95_minus_med",
            ]
    # -------------------------------------------------------------------------
    for reg, (d, t, a, b) in {
        "lu": (d_lu, t_lu, a_lu, b_lu),
        "ru": (d_ru, t_ru, a_ru, b_ru),
        "lp": (d_lp, t_lp, a_lp, b_lp),
        "rp": (d_rp, t_rp, a_rp, b_rp),
    }.items():
        th_de, be_th, hi_lo = band_ratios_per_region(d, t, a, b)
        feats += [th_de, be_th, hi_lo]
        names += [f"ratio_theta_over_delta_{reg}",
                  f"ratio_beta_over_theta_{reg}",
                  f"ratio_(alpha+beta)_over_(delta+theta)_{reg}"]
    # ---------- 5 s subwindow temporal features (bandpower, LL, TKEO) --------
    sub5_feats, sub5_names = five_sec_subwindow_temporal_features(
        x, sfreq, regions, nonflat,
        bands=BANDS,
        prefix="sub5_"
    )
    if sub5_feats.size > 0:
        feats += sub5_feats.tolist()
        names += sub5_names
    # ---------- finalize -----------------------------------------------------
    feats_arr = np.asarray(feats, dtype=np.float32)
    return (feats_arr, names) if return_names else feats_arr

# -----------------------------------------------------------------------
# 4) Convenience: build a per-window feature table from one or many .npz
# -----------------------------------------------------------------------
def features_from_npz(npz_path: str) -> pd.DataFrame:
    """
    Produce a pandas DataFrame with one row per window for a single .npz.
    Columns: file_id, win_idx, start_sec, end_sec, label, <features...>
    """
    sample = load_sample_npz(npz_path)

    # Early exit if no windows
    if sample["win60"].shape[0] == 0:
        return pd.DataFrame()

    # Get feature names once (discard the feature values)
    _, names = extract_features(
        sample["win60"][0], sample["sfreq"], sample["chan_names"], return_names=True
    )

    rows = []
    for win_idx, win, label, meta in iter_windows(sample):
        ok, info = check_window_quality(win, var_thresh=1e-12)
    
        if not ok:
            # Too many bad channels or irrecoverable -> keep row with NaNs
            feats = np.full(len(names), np.nan, dtype=np.float32)
        else:
            good_idx = info.get("good_idx", None)
            if good_idx is not None:
                win_use = win[good_idx, :]
                chan_use = meta["chan_names"][good_idx]
            else:
                # Fallback (shouldn't normally happen): use all channels
                win_use = win
                chan_use = meta["chan_names"]
        
            feats = extract_features(
                win_use,
                meta["sfreq"],
                chan_use,
                return_names=False
            )

        row = {
            "file_id": meta["file_id"],
            "win_idx": win_idx,
            "start_sec": meta["start_sec"],
            "end_sec": meta["end_sec"],
            "label": label,
        }
        row.update({k: v for k, v in zip(names, feats)})
        rows.append(row)

    return pd.DataFrame(rows)

def _one_path_to_df(p: str) -> pd.DataFrame:
    try:
        df = features_from_npz(p)
        # tag with the source filename so the parent can print a clear status
        if not df.empty and "__file__" not in df.columns:
            df["__file__"] = os.path.basename(p)
        return df
    except Exception as e:
        # Keep going on errors, but surface a message
        return pd.DataFrame({"__error__": [str(e)], "__file__": [os.path.basename(p)]})

def features_from_dir(npz_dir: str,
                      pattern: str = "*.npz",
                      workers: int | None = None,
                      show_progress: bool = True,
                      chunksize: int = 2) -> pd.DataFrame:
    """
    Parallel scan of a directory for .npz samples and concatenation of feature tables.
    """
    paths = sorted(glob.glob(os.path.join(npz_dir, pattern)))
    if not paths:
        return pd.DataFrame()

    if workers is None:
        workers = max(1, cpu_count() - 1)

    use_bar = show_progress and (tqdm is not None)

    t0 = time.perf_counter()
    dfs = []
    err_count = 0

    if workers == 1:
        iterator = paths if not use_bar else tqdm(paths, desc="Extracting", unit="file", dynamic_ncols=True, leave=False)
        for p in iterator:
            df = _one_path_to_df(p)
            if "__error__" in df.columns:
                print(f"ERROR {df['__file__'].iloc[0]}: {df['__error__'].iloc[0]}")
            elif df.empty:
                print(f"EMPTY {os.path.basename(p)} (no windows)")
            else:
                print(f"OK    {df['__file__'].iloc[0]} -> {len(df)} rows")
                dfs.append(df)
    else:
        # Parallel branch
        with Pool(processes=workers) as pool:
            if use_bar:
                with tqdm(total=len(paths), desc=f"Extracting ({workers} workers)",
                          unit="file", dynamic_ncols=True, leave=False) as bar:
                    for df in pool.imap_unordered(_one_path_to_df, paths, chunksize=chunksize):
                        if "__error__" in df.columns:
                            err_count += 1
                            print(f"ERROR {df['__file__'].iloc[0]}: {df['__error__'].iloc[0]}")
                        elif df.empty:
                            print("EMPTY (no windows)")  # filename not present if df empty
                        else:
                            print(f"OK    {df['__file__'].iloc[0]} -> {len(df)} rows")
                            dfs.append(df)
                        bar.update(1)
            else:
                for df in pool.imap_unordered(_one_path_to_df, paths, chunksize=chunksize):
                    if "__error__" in df.columns:
                        err_count += 1
                        print(f"ERROR {df['__file__'].iloc[0]}: {df['__error__'].iloc[0]}")
                    elif df.empty:
                        print("EMPTY (no windows)")
                    else:
                        print(f"OK    {df['__file__'].iloc[0]} -> {len(df)} rows")
                        dfs.append(df)


    if not dfs:
        print("No feature rows extracted.")
        return pd.DataFrame()

    out = pd.concat(dfs, ignore_index=True)
    # Sort for reproducibility
    if "file_id" in out.columns and "win_idx" in out.columns:
        out = out.sort_values(["file_id", "win_idx"], kind="mergesort").reset_index(drop=True)

    dt = time.perf_counter() - t0
    n_files = len(paths)
    print(f"Extracted {len(out):,} rows from {n_files} files in {dt:.1f}s "
          f"({workers} worker(s); {err_count} files with errors).")
    return out

def robust_filewise_normalize(df: pd.DataFrame,
                              group_col: str = "file_id") -> pd.DataFrame:
    """
    Label-free robust normalization for train/test/inference.

    For each recording (group_col), compute feature-wise:
        median, IQR (Q75-Q25) over ALL windows in that group
    Then transform:
        z = (feat - median) / IQR

    No use of labels anywhere. Safe to apply identically at test time.
    """
    df = df.copy()

    # Columns that are NOT features
    exclude = {
        group_col,
        "label",          # explicitly ignored; no logic depends on it
        "win_idx",
        "start_sec",
        "end_sec",
        "win_start_unix",
        "win_end_unix",
        "__file__",
    }

    # Numeric feature columns only, excluding metadata
    feature_cols = [
        c for c in df.columns
        if c not in exclude and np.issubdtype(df[c].dtype, np.number)
    ]

    if not feature_cols:
        return df

    # Per-file robust normalization
    for fid, g in df.groupby(group_col):
        base = g[feature_cols]
        if base.empty:
            continue

        med = base.median(axis=0)
        q75 = base.quantile(0.75)
        q25 = base.quantile(0.25)
        iqr = (q75 - q25).replace(0.0, np.nan)

        idx = g.index
        df.loc[idx, feature_cols] = (df.loc[idx, feature_cols] - med) / iqr

    # Handle zero-IQR or all-NaN: set to 0 after normalization
    df[feature_cols] = df[feature_cols].fillna(0.0)

    return df

# -----------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="EEG feature extraction from NPZ windows (parallel).")
    parser.add_argument("--root", required=True, help="Folder containing .npz files")
    parser.add_argument("--pattern", default="*.npz", help="Glob pattern (default: *.npz)")
    parser.add_argument("--out", required=True, help="Output filepath (parquet/csv/feather/pkl chosen by extension)")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count()-1), help="Number of parallel workers")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar")
    parser.add_argument("--chunksize", type=int, default=2, help="Multiprocessing chunksize")
    args = parser.parse_args()

    df_all = features_from_dir(
        args.root,
        pattern=args.pattern,
        workers=max(1, args.workers),
        show_progress=not args.no_progress,
        chunksize=max(1, args.chunksize),
    )

    if df_all.empty:
        print("Nothing to save (empty DataFrame).")
        raise SystemExit(0)
    
    # --- Per-record robust normalization (median / IQR) ---
    # df_all = robust_filewise_normalize(df_all,
                                   # group_col="file_id")

    # Save based on extension
    out_ext = os.path.splitext(args.out)[-1].lower()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if out_ext in (".parquet", ".pq"):
        df_all.to_parquet(args.out, index=False)
    elif out_ext == ".csv":
        df_all.to_csv(args.out, index=False)
    elif out_ext == ".feather":
        df_all.reset_index(drop=True).to_feather(args.out)  # feather needs RangeIndex
    elif out_ext in (".pkl", ".pickle"):
        df_all.to_pickle(args.out)
    else:
        raise ValueError(f"Unsupported output extension: {out_ext}")

    print(f"Saved {len(df_all):,} rows to {args.out}")
