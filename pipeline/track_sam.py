#!/usr/bin/env python3
"""Track Sam (cycle-1 downbeat) timestamps from the tabla in work/no_vocals.wav.

Supports two modes per section (defined in data/<slug>/taal.json):
1. Seeded mode (best accuracy): uses listener taps from data/<slug>/sam_taps.json
   as hard anchors, learns this tabla player's exact [bayan, dayan] theka template
   from the tapped cycle(s), and propagates forward/backward across smooth tempo drift.
2. Zero-tap prototype mode: estimates the smooth cycle-period curve T(t) via HPSS
   percussive autocorrelation within taal.json's cycle_s_approx range, picks the
   initial Sam phase via canonical Khali/Bhari bayan contrast, and tracks cycles
   across the section.

Writes data/<slug>/sam.json (read automatically by player/index.html).

    .venv/bin/python -m pipeline.track_sam yaman-madhav-umdekar
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import librosa
import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
import soundfile as sf

from .run import DATA

# Canonical Khali/Bhari bayan weights per matra (0-indexed; matra 0 = Sam).
# Positive = strong bayan (bhari / sam); negative = khali (no bayan).
TAAL_BAYAN_PROFILE: dict[str, list[float]] = {
    "teentaal": [1.5, 0.8, 0.8, 0.6, 1.0, 0.8, 0.8, 0.6, 0.3, -1.2, -1.2, -1.0, -0.6, 0.8, 0.8, 0.6],
    "ektaal":   [1.5, 0.8, 0.8, 0.4, -1.2, -1.0, -0.8, -0.8, 1.0, 0.4, 1.0, 0.4],
    "jhaptaal": [1.5, 0.6, 1.0, 0.8, 0.6, -1.2, -1.0, 1.0, 0.8, 0.6],
    "rupak":    [-0.8, -1.0, -0.8, 1.2, 0.6, 1.0, 0.6],
    # Jhoomra 3+4+3+4: Dhin -Dha Tirakita | Dhin Dhin Dhage Tirakita | Tin -Ta Tirakita | Dhin Dhin Dhage Tirakita
    "jhoomra":  [1.5, 0.6, 0.6, 1.0, 0.8, 0.8, 0.6, -1.2, -1.0, -0.8, 1.0, 0.8, 0.8, 0.6],
    "dadra":    [1.5, 0.8, 0.4, -1.2, -1.0, -0.6],
    "keherwa":  [1.5, 0.8, 0.4, 0.4, -1.2, -1.0, -0.6, 0.6],
}


def extract_tabla_features(no_vocals_wav: Path, hop_s: float = 0.02) -> dict:
    """Extract HPSS-separated bayan (low) and dayan (high) percussive streams at ~50 Hz."""
    y, sr = sf.read(str(no_vocals_wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    dur = len(y) / sr
    dec = max(1, sr // 11025)
    if dec > 1:
        y = sig.decimate(y, dec).astype(np.float32)
        sr = sr // dec
    hop = max(1, int(round(sr * hop_s)))
    fps = sr / hop
    n_fft = 1024
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    _, P = librosa.decompose.hpss(S, margin=2.0)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bayan_e = P[(freqs >= 60) & (freqs <= 220)].mean(axis=0).astype(np.float64)
    dayan_e = P[(freqs >= 250) & (freqs <= 2500)].mean(axis=0).astype(np.float64)

    def onset_flux(x: np.ndarray) -> np.ndarray:
        logx = np.log1p(x * 20.0)
        d = np.maximum(0.0, np.diff(logx, prepend=logx[0]))
        return d / (np.std(d) + 1e-9)

    bayan_f = onset_flux(bayan_e)
    dayan_f = onset_flux(dayan_e)
    # Forward ~240 ms bayan resonance: separates booming Dha/Dhin from dry Tin/Ta/Kat pickups.
    res_w = max(1, int(round(0.24 * fps)))
    csum = np.concatenate([[0.0], np.cumsum(bayan_e)])
    end_idx = np.minimum(len(bayan_e), np.arange(len(bayan_e)) + res_w)
    start_idx = np.arange(len(bayan_e))
    bayan_res = (csum[end_idx] - csum[start_idx]) / np.maximum(1, end_idx - start_idx)
    bayan_res = bayan_res / (np.percentile(bayan_res, 95) + 1e-9)
    dha_score = bayan_f * (0.35 + 0.65 * np.clip(bayan_res, 0.0, 2.0)) + 0.35 * dayan_f
    bayan_z = (np.log1p(bayan_e * 20.0) - np.median(np.log1p(bayan_e * 20.0))) / (
        np.std(np.log1p(bayan_e * 20.0)) + 1e-9
    )
    return {
        "fps": fps,
        "dur": dur,
        "bayan_f": bayan_f,
        "dayan_f": dayan_f,
        "bayan_z": bayan_z,
        "dha": dha_score,
        "perc_e": bayan_e + dayan_e,
        "comb": bayan_f + 0.7 * dayan_f,
        "wav_path": str(no_vocals_wav),
    }


def estimate_period_curve(
    feats: dict,
    start: float,
    end: float,
    approx_range: list[float] | tuple[float, float],
    matras: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth cycle period T(t) across [start, end] via windowed autocorrelation.

    For madhya/drut taals (matra <= 0.75s), estimates the local matra period in short
    18s windows with Viterbi lag tracking, refines to sub-sample / direct cycle-lag
    precision (eliminating 20 ms * matras quantization bias), and scales by `matras`.
    Falls back to cycle-lag autocorrelation for vilambit taals or weak matra pulse.
    """
    fps = feats["fps"]
    p_hi, p_lo = max(approx_range), min(approx_range)
    lag_lo = max(1.0, p_lo * (0.92 if p_hi >= 20.0 else 0.85))
    lag_hi = p_hi * 1.15

    if matras and matras >= 4 and (p_hi / matras) <= 0.75:
        m_ker = np.exp(-0.5 * (np.arange(-2, 3) / 1.1) ** 2)
        m_ker /= m_ker.sum()
        m_comb = np.convolve(feats["comb"], m_ker, mode="same")
        mlo = max(0.14, (p_lo / matras) * 0.82)
        mhi = min(0.90, (p_hi / matras) * 1.18)
        m_win = 18.0
        m_hop = 4.0
        mts, ac_slices, ac_fulls, mconfs = [], [], [], []
        i0_lag, i1_lag = int(mlo * fps), int(mhi * fps)
        t = start
        while t < end - 8.0:
            w0 = int(round(t * fps))
            w1 = min(len(m_comb), int(round(min(end, t + m_win) * fps)))
            if w1 - w0 < int(8.0 * fps):
                break
            seg = m_comb[w0:w1] - np.mean(m_comb[w0:w1])
            ac = sig.correlate(seg, seg, mode="full")[len(seg) - 1 :]
            ac /= ac[0] + 1e-9
            hi_lim = min(len(ac) - 1, i1_lag)
            if hi_lim <= i0_lag:
                break
            sl = ac[i0_lag:hi_lim].astype(np.float64)
            mts.append(0.5 * (t + min(end, t + m_win)))
            ac_slices.append(sl)
            ac_fulls.append(ac)
            mconfs.append(float(np.max(sl)))
            t += m_hop
        if len(mts) >= 4 and float(np.median(mconfs)) >= 0.14:
            # Smooth Viterbi DP across windowed matra AC prevents 1.5x/2x harmonic detours
            # during tabla solos/tihais while still following real tempo accelerations.
            min_len = min(len(s) for s in ac_slices)
            mat = np.vstack([s[:min_len] for s in ac_slices])
            lags_s = (i0_lag + np.arange(min_len, dtype=np.float64)) / fps
            n_w, n_l = mat.shape
            dp = np.full((n_w, n_l), -1e9, dtype=np.float64)
            back = np.zeros((n_w, n_l), dtype=np.int32)
            dp[0] = mat[0]
            rel_diff = (lags_s[:, None] - lags_s[None, :]) / np.maximum(1e-6, lags_s[None, :])
            # Mildly stricter penalty on sudden slowdowns (upward harmonic jumps) than accelerations.
            trans_pen = np.where(rel_diff > 0, 8.0, 5.0) * (rel_diff ** 2)
            for w in range(1, n_w):
                scores = dp[w - 1][None, :] - trans_pen
                best_prev = np.argmax(scores, axis=1)
                back[w] = best_prev
                dp[w] = mat[w] + scores[np.arange(n_l), best_prev]
            path = np.zeros(n_w, dtype=np.int32)
            path[-1] = int(np.argmax(dp[-1]))
            for w in range(n_w - 2, -1, -1):
                path[w] = back[w + 1, path[w + 1]]
            # Parabolic sub-sample peak + direct cycle-lag refinement (avoids 20ms * matras step quantization).
            ps_arr = np.zeros(n_w, dtype=np.float64)
            for w in range(n_w):
                ac_f = ac_fulls[w]
                k_lag = i0_lag + int(path[w])
                best_p = (k_lag / fps) * matras
                if 0 < k_lag < len(ac_f) - 1:
                    y0, y1, y2 = float(ac_f[k_lag - 1]), float(ac_f[k_lag]), float(ac_f[k_lag + 1])
                    denom = y0 - 2.0 * y1 + y2
                    if denom < -1e-9:
                        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                        best_p = ((k_lag + delta) / fps) * matras
                c_est = int(round(best_p * fps))
                rad = max(2, int(round(0.06 * best_p * fps)))
                if c_est - rad > 0 and c_est + rad < len(ac_f):
                    sub = ac_f[c_est - rad : c_est + rad + 1]
                    ci = int(np.argmax(sub))
                    if float(sub[ci]) >= 0.12:
                        kc = c_est - rad + ci
                        if 0 < kc < len(ac_f) - 1:
                            y0, y1, y2 = float(ac_f[kc - 1]), float(ac_f[kc]), float(ac_f[kc + 1])
                            denom = y0 - 2.0 * y1 + y2
                            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if denom < -1e-9 else 0.0
                            best_p = (kc + delta) / fps
                ps_arr[w] = best_p
            ts_arr = np.array(mts, dtype=np.float64)
            k = min(5, len(ps_arr) if len(ps_arr) % 2 == 1 else len(ps_arr) - 1)
            med = ndi.median_filter(ps_arr, size=k, mode="nearest") if k >= 3 else ps_arr
            sm = np.convolve(np.pad(med, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            return ts_arr, np.clip(sm, lag_lo, lag_hi)

    # Light ~80 ms Gaussian smoothing so +/-40 ms laya jitter doesn't miss the true cycle peak.
    ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.8) ** 2)
    ker /= ker.sum()
    comb = np.convolve(feats["comb"], ker, mode="same")
    win_s = max(35.0, min(260.0, lag_hi * 4.5))
    hop_s = max(12.0, win_s / 3.0)

    ts, ps, confs = [], [], []
    t = start
    while t < end - lag_hi * 1.5:
        w0 = int(round(t * fps))
        w1 = min(len(comb), int(round(min(end, t + win_s) * fps)))
        if w1 - w0 < int(lag_hi * 2.1 * fps):
            break
        seg = comb[w0:w1] - np.mean(comb[w0:w1])
        ac = sig.correlate(seg, seg, mode="full")[len(seg) - 1 :]
        ac /= ac[0] + 1e-9
        i0, i1 = int(lag_lo * fps), min(len(ac) - 1, int(lag_hi * fps))
        if i1 <= i0:
            break
        best = i0 + int(np.argmax(ac[i0:i1]))
        ts.append(0.5 * (t + min(end, t + win_s)))
        ps.append(best / fps)
        confs.append(float(ac[best]))
        t += hop_s

    if not ts:
        mid_p = 0.5 * (p_lo + p_hi)
        return np.array([start, end]), np.array([mid_p, mid_p])

    ts_arr = np.array(ts, dtype=np.float64)
    ps_arr = np.array(ps, dtype=np.float64)
    w_arr = np.maximum(0.01, np.array(confs, dtype=np.float64))
    # Robust monotonic/smooth trend (nearest-padded median avoids edge zero-drop; degree 1..3 weighted fit).
    if len(ts_arr) >= 4:
        k = min(5, len(ts_arr) if len(ts_arr) % 2 == 1 else len(ts_arr) - 1)
        med = ndi.median_filter(ps_arr, size=k, mode="nearest") if k >= 3 else ps_arr
        deg = 3 if len(ts_arr) >= 12 else (2 if len(ts_arr) >= 6 else 1)
        coef = np.polyfit(ts_arr, med, deg=deg, w=w_arr)
        smooth = np.clip(np.polyval(coef, ts_arr), lag_lo, lag_hi)
    elif len(ts_arr) >= 2:
        coef = np.polyfit(ts_arr, ps_arr, deg=1, w=w_arr)
        smooth = np.clip(np.polyval(coef, ts_arr), lag_lo, lag_hi)
    else:
        smooth = ps_arr
    return ts_arr, smooth


def _interp_period(t: float, ts: np.ndarray, ps: np.ndarray) -> float:
    return float(np.interp(t, ts, ps))


def _resample_cycle(feats: dict, t0: float, t1: float, bins: int = 64) -> np.ndarray:
    """Resample [bayan_f, dayan_f] over [t0, t1] into a fixed-length normalized template."""
    fps = feats["fps"]
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(len(feats["bayan_f"]), int(round(t1 * fps)))
    if i1 - i0 < 4:
        return np.zeros((2, bins), dtype=np.float64)
    xs = np.linspace(0.0, 1.0, i1 - i0)
    grid = np.linspace(0.0, 1.0, bins)
    b = np.interp(grid, xs, feats["bayan_f"][i0:i1])
    d = np.interp(grid, xs, feats["dayan_f"][i0:i1])
    # Mild Gaussian smoothing (~1 bin) so small timing jitter doesn't break correlation.
    ker = np.array([0.2, 0.6, 0.2])
    b = np.convolve(b, ker, mode="same")
    d = np.convolve(d, ker, mode="same")
    vec = np.vstack([b, d])
    vec -= vec.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-9 else vec


def _snap_to_onset(feats: dict, t: float, half_win: float = 0.25) -> tuple[float, float]:
    """Snap a predicted Sam timestamp to the sharpest nearby resonant Dha/Dhin stroke."""
    fps = feats["fps"]
    c = feats.get("dha", feats["comb"])
    center = int(round(t * fps))
    rad = max(1, int(round(half_win * fps)))
    i0, i1 = max(0, center - rad), min(len(c), center + rad + 1)
    if i1 <= i0:
        return t, 0.0
    # Slight Gaussian preference for staying close to predicted center.
    idx = np.arange(i0, i1)
    prior = np.exp(-0.5 * ((idx - center) / max(1.0, rad * 0.75)) ** 2)
    scored = c[i0:i1] * (0.45 + 0.55 * prior)
    best = i0 + int(np.argmax(scored))
    return best / fps, float(c[best])


def _pick_auto_seed(
    feats: dict,
    start: float,
    end: float,
    taal: str,
    matras: int,
    p_ts: np.ndarray,
    p_vals: np.ndarray,
) -> tuple[float, float]:
    """Zero-tap Sam phase finder using canonical Khali/Bhari bayan contrast."""
    fps = feats["fps"]
    # Pick a clean 3-cycle window ~15% into the section (after initial settling).
    t_base = start + min(30.0, 0.12 * (end - start))
    T = _interp_period(t_base, p_ts, p_vals)
    n_cycles = max(2, min(4, int((end - t_base) // T)))
    bins_per_matra = 8
    total_bins = matras * bins_per_matra
    fold_b = np.zeros(total_bins, dtype=np.float64)
    fold_c = np.zeros(total_bins, dtype=np.float64)

    for k in range(n_cycles):
        a = t_base + k * T
        b = a + T
        i0, i1 = int(round(a * fps)), min(len(feats["bayan_z"]), int(round(b * fps)))
        if i1 - i0 < total_bins // 2:
            continue
        xs = np.linspace(0.0, 1.0, i1 - i0)
        grid = np.linspace(0.0, 1.0, total_bins)
        fold_b += np.interp(grid, xs, feats["bayan_z"][i0:i1])
        fold_c += np.interp(grid, xs, feats["comb"][i0:i1])
    fold_b /= max(1, n_cycles)
    fold_c /= max(1, n_cycles)

    prof = TAAL_BAYAN_PROFILE.get(taal.lower())
    if prof and len(prof) == matras:
        # Expand matra profile to total_bins and circularly correlate.
        tmpl = np.repeat(np.array(prof, dtype=np.float64), bins_per_matra)
        tmpl -= tmpl.mean()
        scores = np.array([
            float(np.dot(np.roll(fold_b, -shift), tmpl)) + 0.35 * float(fold_c[shift])
            for shift in range(total_bins)
        ])
        best_shift = int(np.argmax(scores))
    else:
        best_shift = int(np.argmax(fold_c))

    t_seed = t_base + (best_shift / total_bins) * T
    t_snapped, _ = _snap_to_onset(feats, t_seed, half_win=min(0.25, T / matras * 0.35))
    return t_snapped, T


def _step_cycle(
    feats: dict,
    t_cur: float,
    period_est: float,
    direction: int,
    template: np.ndarray,
    drift_frac: float = 0.055,
    onset_weight: float = 0.30,
) -> tuple[float, float, float]:
    """Find the next (or previous) Sam from t_cur given period_est and theka template."""
    fps = feats["fps"]
    comb = feats.get("dha", feats["comb"])
    step = 0.04  # 40 ms coarse search grid
    lo = period_est * (1.0 - drift_frac)
    hi = period_est * (1.0 + drift_frac)
    cands = np.arange(lo, hi + step * 0.5, step)

    best_t = t_cur + direction * period_est
    best_score = -1e9
    best_corr = 0.0
    for dt in cands:
        t_cand = t_cur + direction * float(dt)
        if t_cand < 0.0 or t_cand >= feats["dur"]:
            continue
        a, b = (t_cur, t_cand) if direction > 0 else (t_cand, t_cur)
        vec = _resample_cycle(feats, a, b, bins=template.shape[1])
        corr = float(np.sum(vec * template))
        idx = min(len(comb) - 1, max(0, int(round(t_cand * fps))))
        # Local onset prominence around candidate Sam
        onset = float(np.max(comb[max(0, idx - 2) : min(len(comb), idx + 3)]))
        # Smooth tempo prior centered on period_est
        pen = 1.8 * ((dt - period_est) / period_est) ** 2
        sc = corr + onset_weight * math.tanh(onset / 2.5) - pen
        if sc > best_score:
            best_score = sc
            best_t = t_cand
            best_corr = corr

    snapped, _ = _snap_to_onset(feats, best_t, half_win=min(0.35, max(0.14, period_est * 0.008)))
    return snapped, abs(snapped - t_cur), best_corr


def _cycle_integral(a: float, b: float, p_ts: np.ndarray, p_vals: np.ndarray) -> float:
    """Estimate number of cycles elapsed in [a, b] by integrating 1 / T(t)."""
    if b <= a:
        return 0.0
    grid = np.linspace(a, b, max(2, int((b - a) / 1.5) + 1))
    inv_p = 1.0 / np.maximum(1e-6, np.interp(grid, p_ts, p_vals))
    return float(np.trapezoid(inv_p, grid))


def filter_outlier_anchors(
    anchors: list[float],
    p_ts: np.ndarray,
    p_vals: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Keep the largest phase-consistent chain of anchors, dropping off-beat outliers.

    Two anchors (a, b) are phase-consistent when the cycle-period integral across [a, b]
    is close to a positive integer k (rejecting e.g. a 4-matra shift or khali tap while
    tolerating normal rubato and sub-second human tap jitter).
    """
    pts = sorted(anchors)
    n = len(pts)
    if n < 3:
        return pts, []

    dp = [1.0] * n
    prev = [-1] * n
    for j in range(n):
        for i in range(j):
            k_est = _cycle_integral(pts[i], pts[j], p_ts, p_vals)
            k = int(round(k_est))
            if k < 1:
                continue
            err = abs(k_est - k)
            # Tight for nearby cycles (~0.16..0.28 cycle) so off-beat taps (e.g. 4-matra / khali)
            # are rejected. Over very long gaps (k > 20), even a 0.5% period_curve bias integrates
            # past 0.25 cycles, so allow bridging distant clusters as long as mean tempo agrees.
            tol = 0.50 if k > 20 else min(0.28, 0.16 + 0.012 * (k - 1))
            # Also require average cycle length in [a, b] to stay within 15% of local period curve.
            mean_p = (pts[j] - pts[i]) / max(1e-6, k_est)
            obs_p = (pts[j] - pts[i]) / k
            if err <= tol and 0.85 * mean_p <= obs_p <= 1.15 * mean_p:
                # Prefer longer chains; break ties by smaller phase error.
                cand = dp[i] + 1.0 - 0.15 * err
                if cand > dp[j]:
                    dp[j] = cand
                    prev[j] = i

    best_end = int(np.argmax(dp))
    kept_idx: set[int] = set()
    cur = best_end
    while cur != -1:
        kept_idx.add(cur)
        cur = prev[cur]
    # Also rescue a single leading/trailing intro anchor (like first cycle of a new bandish)
    # only if its spacing is within 25% of an integer cycle AND no other anchor precedes/follows it.
    kept = [pts[i] for i in range(n) if i in kept_idx]
    rejected = [pts[i] for i in range(n) if i not in kept_idx]
    return kept, rejected


def _resample_3ch(
    bf_sm: np.ndarray,
    df_sm: np.ndarray,
    bz_sm: np.ndarray,
    fps: float,
    t0: float,
    t1: float,
    bins: int = 64,
) -> np.ndarray:
    """Resample [bayan_f, dayan_f, bayan_z] over [t0, t1] into per-channel unit-norm template."""
    n_tot = len(bf_sm)
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(n_tot, int(round(t1 * fps)))
    if i1 - i0 < 4:
        return np.zeros((3, bins), dtype=np.float64)
    xs = np.linspace(0.0, 1.0, i1 - i0)
    grid = np.linspace(0.0, 1.0, bins)
    v = np.vstack([
        np.interp(grid, xs, bf_sm[i0:i1]),
        np.interp(grid, xs, df_sm[i0:i1]),
        np.interp(grid, xs, bz_sm[i0:i1]),
    ])
    v -= v.mean(axis=1, keepdims=True)
    for c in range(3):
        v[c] /= np.linalg.norm(v[c]) + 1e-9
    return v


def _extract_local_signature(
    bf_s: np.ndarray,
    df_s: np.ndarray,
    bz_s: np.ndarray,
    fps: float,
    t_sam: float,
    n_pre: int,
    n_post: int,
) -> np.ndarray:
    """Extract normalized 3-channel local Sam-neighborhood signature around t_sam."""
    n_tot = len(bf_s)
    c = int(round(t_sam * fps))
    idx = np.clip(np.arange(c - n_pre, c + n_post + 1), 0, n_tot - 1)
    v = np.vstack([bf_s[idx], df_s[idx], bz_s[idx]])
    v -= v.mean(axis=1, keepdims=True)
    for ch in range(3):
        v[ch] /= np.linalg.norm(v[ch]) + 1e-9
    return v


def _local_signature_corr(
    bf_s: np.ndarray,
    df_s: np.ndarray,
    bz_s: np.ndarray,
    tmpl: np.ndarray,
    n_pre: int,
) -> np.ndarray:
    """Normalized 3-channel cross-correlation of a Sam-neighborhood template over the full track."""
    win_l = tmpl.shape[1]
    n_tot = len(bf_s)
    k0 = win_l - 1 - n_pre
    ones = np.ones(win_l, dtype=np.float64)
    out = np.zeros(n_tot, dtype=np.float64)
    for ch, (arr, w) in enumerate(((bf_s, 1.0), (df_s, 0.7), (bz_s, 0.8))):
        t_ch = tmpl[ch]
        raw = sig.correlate(arr, t_ch, mode="full")[k0 : k0 + n_tot]
        s1 = sig.correlate(arr, ones, mode="full")[k0 : k0 + n_tot]
        s2 = sig.correlate(arr * arr, ones, mode="full")[k0 : k0 + n_tot]
        var = np.maximum(1e-6, s2 - (s1 * s1) / win_l)
        out += w * (raw / (np.sqrt(var) * (np.linalg.norm(t_ch) + 1e-9)))
    return out / (1.0 + 0.7 + 0.8)


def _trim_trailing_silence(
    feats: dict, sams: list[float], start: float, end: float, min_keep_t: float
) -> list[float]:
    """Drop only trailing post-performance silence/applause cycles (never mid-section quiet pauses)."""
    perc_e = feats.get("perc_e")
    if perc_e is None:
        perc_e = feats.get("comb")
    if perc_e is None or len(sams) < 2:
        return sams
    fps = feats["fps"]
    s0, s1 = max(0, int(round(start * fps))), min(len(perc_e), int(round(end * fps)))
    if s1 <= s0:
        return sams
    sec_ref = float(np.percentile(perc_e[s0:s1], 75))
    out = list(sams)
    while len(out) >= 2 and out[-1] > min_keep_t + 0.5 and sec_ref > 1e-6:
        a, b = out[-2], out[-1]
        e0, e1 = max(0, int(round(a * fps))), min(len(perc_e), int(round(b * fps)))
        if e1 > e0 and float(np.mean(perc_e[e0:e1])) < 0.25 * sec_ref:
            out.pop()
        else:
            break
    return out


def _comb_matra_curve_feats(
    comb: np.ndarray,
    fps: float,
    start: float,
    end: float,
    lo: float,
    hi: float,
    win: float = 12.0,
    step: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic-comb (L + 0.5*2L + 0.5*4L) matra period curve on `feats['comb']`.

    Resists 1.5x / 2x harmonic locks during fast-laya accelerations.
    """
    i0_s = max(0, int(round(start * fps)))
    i1_s = min(len(comb), int(round(end * fps)))
    on = comb[i0_s:i1_s].astype(np.float64)
    t0 = i0_s / fps
    h = 1.0 / fps
    T = len(on) * h
    lags = np.arange(max(2, int(round(lo / h))), max(3, int(round(hi / h))) + 1)
    centers = np.arange(min(win / 2, T / 2), max(T - win / 2, T / 2) + 1e-9, step)
    if len(centers) == 0 or len(lags) == 0:
        return np.array([start, end]), np.array([0.5 * (lo + hi)] * 2)
    S = np.zeros((len(centers), len(lags)), dtype=np.float64)
    for ci, c in enumerate(centers):
        a = int(max(0.0, c - win / 2) / h)
        b = int(min(T, c + win / 2) / h)
        o = on[a:b] - np.mean(on[a:b])
        if len(o) < 8:
            continue
        spec = np.fft.rfft(o, 2 * len(o))
        ac = np.fft.irfft(spec * np.conj(spec))[: len(o)]
        ac /= ac[0] + 1e-9
        n_ac = len(ac)
        for li, L in enumerate(lags):
            v = float(ac[L]) if L < n_ac else 0.0
            if 2 * L < n_ac:
                v += 0.5 * float(ac[2 * L])
            if 4 * L < n_ac:
                v += 0.5 * float(ac[4 * L])
            S[ci, li] = v
    n_w, n_l = S.shape
    D = S[0].copy()
    back = np.zeros((n_w, n_l), dtype=int)
    for i in range(1, n_w):
        nd = np.full(n_l, -1e9)
        for j in range(n_l):
            k = np.arange(max(0, j - 2), min(n_l, j + 3))
            v = D[k] - 0.25 * np.abs(k - j)
            b = int(np.argmax(v))
            nd[j], back[i, j] = v[b] + S[i, j], k[b]
        D = nd
    path = [int(np.argmax(D))]
    for i in range(n_w - 1, 0, -1):
        path.append(back[i, path[-1]])
    path = path[::-1]
    ps = np.empty(n_w, dtype=np.float64)
    for i in range(n_w):
        j = path[i]
        L = float(lags[j])
        if 0 < j < n_l - 1:
            y0, y1, y2 = S[i, j - 1], S[i, j], S[i, j + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-9:
                L += max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
        ps[i] = L * h
    return centers + t0, ps


def _khali_cycle_score(
    bayan_z: np.ndarray, fps: float, sams_t: list[float], taal: str, matras: int
) -> float:
    """Mean cosine correlation of predicted cycles' matra-level bayan with TAAL_BAYAN_PROFILE."""
    prof = TAAL_BAYAN_PROFILE.get(taal.lower())
    if not prof or len(prof) != matras or len(sams_t) < 2:
        return 0.0
    w = np.asarray(prof, dtype=np.float64)
    w = w - w.mean()
    wn = w / (np.linalg.norm(w) + 1e-9)
    n_tot = len(bayan_z)
    cs: list[float] = []
    for a, b in zip(sams_t, sams_t[1:]):
        if b - a < 0.5:
            continue
        vals = np.empty(matras, dtype=np.float64)
        for k in range(matras):
            tk0 = a + (b - a) * (k / matras)
            tk1 = a + (b - a) * ((k + 0.65) / matras)
            i0 = int(np.clip(round(tk0 * fps), 0, n_tot - 1))
            i1 = int(np.clip(round(tk1 * fps), i0 + 1, n_tot))
            vals[k] = float(bayan_z[i0:i1].max())
        vals -= vals.mean()
        nm = float(np.linalg.norm(vals))
        if nm > 1e-6:
            cs.append(float(np.dot(vals / nm, wn)))
    return float(np.mean(cs)) if cs else 0.0


def _fast_khali_rescue(
    feats: dict,
    section: dict,
    sec_taps: list[float],
    cand_a: list[dict],
) -> list[dict] | None:
    """Rescue fast-laya sections where cycle-level Viterbi suffered a harmonic lock or missed a
    large tempo acceleration, using the beat-grid + empirical Khali-phase Viterbi from propagate_taps.

    Only activates when Candidate A's cycle durations diverge by >= 8% from the independent
    harmonic-comb matra period curve AND the beat-grid Khali tracker achieves clearly stronger
    Khali/Bhari phase alignment. Leaves all well-tracked sections untouched.
    """
    taal = str(section.get("taal", "teentaal"))
    matras = int(section.get("matras", 16))
    approx = section.get("cycle_s_approx") or [6.0, 4.0]
    if taal.lower() not in TAAL_BAYAN_PROFILE or len(TAAL_BAYAN_PROFILE[taal.lower()]) != matras:
        return None
    if len(cand_a) < 4:
        return None
    wav_str = feats.get("wav_path")
    if not wav_str or not Path(wav_str).is_file():
        return None

    fps = float(feats["fps"])
    start = float(section.get("start", 0.0))
    end = float(section.get("end") or feats["dur"])
    lo = max(0.10, 0.80 * min(approx) / matras)
    hi = min(0.95, 1.25 * max(approx) / matras)
    c_ts, c_ps = _comb_matra_curve_feats(
        feats["comb"], fps, max(0.0, start - 6.0), min(float(feats["dur"]), end + 6.0), lo, hi
    )
    ts_a = [float(s["t"]) for s in cand_a]
    dts_a = np.diff(ts_a)
    mids_a = 0.5 * (np.asarray(ts_a[:-1]) + np.asarray(ts_a[1:]))
    exp_a = np.interp(mids_a, c_ts, c_ps) * matras
    perr_a = float(np.mean(np.abs(dts_a - exp_a) / np.maximum(1.0, exp_a)))
    if perr_a < 0.08:
        return None

    from .propagate_taps import _FastGrid

    fg = _FastGrid(Path(wav_str), start, end, section)
    raw_b = fg.solve(sec_taps)
    raw_b = [t for t in raw_b if start - 0.5 <= t <= end + 0.5]
    if len(raw_b) < 3:
        return None
    min_keep = max(sec_taps) if sec_taps else start
    raw_b = _trim_trailing_silence(feats, sorted(raw_b), start, end, min_keep)
    if len(raw_b) < 3:
        return None

    hw = min(0.14, 0.35 * (min(approx) / matras))
    out: list[dict] = []
    for t in raw_b:
        if sec_taps and min(abs(t - a) for a in sec_taps) < 0.4:
            a = min(sec_taps, key=lambda x: abs(x - t))
            out.append({"t": round(a, 3), "taal": taal, "source": "tap", "corr": 1.0})
        else:
            sn, _ = _snap_to_onset(feats, t, half_win=hw)
            out.append({"t": round(sn, 3), "taal": taal, "source": "seeded" if sec_taps else "auto", "corr": 0.5})
    out.sort(key=lambda x: x["t"])
    dedup: list[dict] = []
    min_gap = 0.4 * min(approx)
    for s in out:
        if dedup and s["t"] - dedup[-1]["t"] < min_gap:
            if s["source"] == "tap":
                dedup[-1] = s
            continue
        dedup.append(s)
    for i, s in enumerate(dedup):
        s["cycle_s"] = round(
            (dedup[i + 1]["t"] - s["t"]) if i + 1 < len(dedup) else (s["t"] - dedup[i - 1]["t"]) if i else 0.0,
            2,
        )

    ts_b = [float(s["t"]) for s in dedup]
    kb_a = _khali_cycle_score(feats["bayan_z"], fps, ts_a, taal, matras)
    kb_b = _khali_cycle_score(feats["bayan_z"], fps, ts_b, taal, matras)
    if kb_b >= 0.25 and kb_b >= kb_a + 0.05:
        return dedup
    return None


def track_section(
    feats: dict,
    section: dict,
    taps: list[float],
    return_anchor_audit: bool = False,
    perf: dict | None = None,
    pitch_grid: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict] | tuple[list[dict], list[float], list[float]]:
    """Track all Sams within one taal section (seeded by taps if present, else zero-tap)."""
    start = float(section.get("start", 0.0))
    end = float(section.get("end") or feats["dur"])
    taal = str(section.get("taal", "teentaal"))
    matras = int(section.get("matras", 16))
    approx = section.get("cycle_s_approx") or [8.0, 6.0]

    p_ts, p_vals = estimate_period_curve(feats, start, end, approx, matras=matras)
    raw_taps = sorted(t for t in taps if start - 2.0 <= t <= end + 2.0)
    sec_taps, rejected_taps = filter_outlier_anchors(raw_taps, p_ts, p_vals)
    # Scale template bins with cycle length (~4 bins/sec, clamped 64..256) so 55s vilambit cycles stay sharp.
    tmpl_bins = min(256, max(64, int(round(max(approx) * 4.0))))

    fps = feats["fps"]
    n_tot = len(feats["bayan_f"])
    p_ref = float(np.median(p_vals))
    is_slow = (p_ref / max(1, matras)) >= 0.78
    dp_bins = 96 if is_slow else 64

    # Build initial 2-ch theka template (for bridge_anchors) + anchor(s)
    seeded_period: float | None = None
    if len(sec_taps) >= 2:
        tmpl_vecs = []
        tap_dts = []
        for a, b in zip(sec_taps, sec_taps[1:]):
            p_exp = _interp_period(0.5 * (a + b), p_ts, p_vals)
            k = max(1, int(round(_cycle_integral(a, b, p_ts, p_vals))))
            sub_p = (b - a) / k
            if k <= 8 and 0.75 * p_exp <= sub_p <= 1.30 * p_exp:
                tap_dts.append(sub_p)
                for j in range(k):
                    tmpl_vecs.append(_resample_cycle(feats, a + j * sub_p, a + (j + 1) * sub_p, bins=tmpl_bins))
        if tmpl_vecs:
            tmpl = np.mean(tmpl_vecs, axis=0)
            tmpl /= np.linalg.norm(tmpl) + 1e-9
            seeded_period = float(tap_dts[-1])
        else:
            p0 = _interp_period(sec_taps[0], p_ts, p_vals)
            tmpl = _resample_cycle(feats, sec_taps[0], sec_taps[0] + p0, bins=tmpl_bins)
        anchors = sec_taps
        source = "seeded"
    elif len(sec_taps) == 1:
        t0 = sec_taps[0]
        p0 = _interp_period(t0, p_ts, p_vals)
        tmpl = _resample_cycle(feats, t0, min(end, t0 + p0), bins=tmpl_bins)
        anchors = [t0]
        source = "single-tap"
    else:
        t0, p0 = _pick_auto_seed(feats, start, end, taal, matras, p_ts, p_vals)
        tmpl = _resample_cycle(feats, t0, min(end, t0 + p0), bins=tmpl_bins)
        anchors = [t0]
        source = "auto"

    # Pre-smoothed 3-channel features for fast vectorized Viterbi DP propagation
    sig_b = min(4.0, max(0.8, (p_ref / dp_bins) * fps * 0.4))
    bf_sm = ndi.gaussian_filter1d(feats["bayan_f"], sigma=sig_b)
    df_sm = ndi.gaussian_filter1d(feats["dayan_f"], sigma=sig_b)
    bz_sm = ndi.gaussian_filter1d(feats["bayan_z"], sigma=min(8.0, sig_b * 2.0))
    bf_loc = ndi.gaussian_filter1d(feats["bayan_f"], sigma=1.0)
    df_loc = ndi.gaussian_filter1d(feats["dayan_f"], sigma=1.0)
    bz_loc = ndi.gaussian_filter1d(feats["bayan_z"], sigma=2.0)
    dha_arr = feats.get("dha", feats["comb"])
    dha_max = ndi.maximum_filter1d(dha_arr, size=3)
    comb_sm = np.tanh(ndi.gaussian_filter1d(feats["comb"], sigma=0.9) / 2.2)

    prof = TAAL_BAYAN_PROFILE.get(taal.lower())
    if prof and len(prof) == matras:
        kb_vec: np.ndarray | None = np.interp(np.linspace(0, 1, dp_bins), np.linspace(0, 1, len(prof)), prof)
        kb_vec = kb_vec - kb_vec.mean()
        kb_vec = kb_vec / (np.linalg.norm(kb_vec) + 1e-9)
    else:
        kb_vec = None

    w_pre = min(4.0, 0.35 * p_ref)
    w_post = min(1.5, 0.15 * p_ref)
    n_pre = max(2, int(round(w_pre * fps)))
    n_post = max(2, int(round(w_post * fps)))

    # Initial 3-channel seed templates from adjacent anchors
    seed_3ch_vecs: list[np.ndarray] = []
    for a, b in zip(anchors, anchors[1:]):
        k_ab = max(1, int(round(_cycle_integral(a, b, p_ts, p_vals))))
        sub_p = (b - a) / k_ab
        p_exp = _interp_period(0.5 * (a + b), p_ts, p_vals)
        if k_ab <= 8 and 0.75 * p_exp <= sub_p <= 1.30 * p_exp:
            for j in range(k_ab):
                seed_3ch_vecs.append(_resample_3ch(bf_sm, df_sm, bz_sm, fps, a + j * sub_p, a + (j + 1) * sub_p, bins=dp_bins))
    if not seed_3ch_vecs:
        p0 = _interp_period(anchors[0], p_ts, p_vals)
        seed_3ch_vecs.append(_resample_3ch(bf_sm, df_sm, bz_sm, fps, anchors[0], min(end, anchors[0] + p0), bins=dp_bins))
    t_seed = np.mean(seed_3ch_vecs, axis=0)
    for ch in range(3):
        t_seed[ch] /= np.linalg.norm(t_seed[ch]) + 1e-9

    t_loc_seed = np.mean([_extract_local_signature(bf_loc, df_loc, bz_loc, fps, a, n_pre, n_post) for a in anchors], axis=0)
    for ch in range(3):
        t_loc_seed[ch] /= np.linalg.norm(t_loc_seed[ch]) + 1e-9

    # Optional vocal mukhda contour + high-precision seed-aligned mukhda anchors (soft Viterbi magnets)
    cents_v: np.ndarray | None = None
    voiced_v: np.ndarray | None = None
    muk_anchors: list[float] = []
    if pitch_grid is not None:
        cents_v, voiced_v = pitch_grid
    elif perf is not None:
        from . import find_mukhda

        cents_v, voiced_v = find_mukhda.build_pitch_grid(perf, dt=0.1)
    if cents_v is not None and voiced_v is not None and len(cents_v) >= 20 and sec_taps:
        from . import find_mukhda

        muk_anchors, _ = find_mukhda.discover_seed_aligned_anchors(
            cents_v, voiced_v, feats, section, sec_taps, dt=0.1
        )
    muk_anc_arr = np.asarray(muk_anchors, dtype=np.float64) if muk_anchors else None
    muk_anc_sig = min(0.25, max(0.08, 0.015 * p_ref))

    def viterbi_dir(
        t_start: float,
        t_limit: float,
        direction: int,
        t_cyc: np.ndarray,
        t_loc: np.ndarray,
        init_period: float | None,
        *,
        w_cyc: float,
        w_loc: float,
        w_dha: float,
        w_kb: float,
        w_mg: float,
        w_muk: float,
        w_manc: float,
        lam_ac: float,
        lam_sm: float,
        max_drift: float,
        muk_refs: list[float] | None = None,
        p_ov: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[list[float], dict[float, float]]:
        """Exact global Viterbi DP propagation with multi-scale 3-ch theka & vocal mukhda scoring."""
        span = abs(t_limit - t_start)
        if span < 0.65 * min(approx):
            return [], {}
        grid_step = 0.02 if p_ref < 8.0 else (0.04 if p_ref < 18.0 else 0.08)
        m_pts = int(span / grid_step) + 1
        if m_pts < 2:
            return [], {}
        grid_t = t_start + direction * np.arange(m_pts, dtype=np.float64) * grid_step
        p0_eff = init_period if init_period is not None else _interp_period(t_start, p_ts, p_vals)
        if p_ov is not None:
            p_grid = np.interp(grid_t, p_ov[0], p_ov[1])
        else:
            p_grid = np.interp(grid_t, p_ts, p_vals)
            if abs(p0_eff - p_grid[0]) / max(1e-6, p0_eff) > 0.08:
                decay = np.exp(-np.abs(grid_t - t_start) / (3.0 * p0_eff))
                p_grid = decay * p0_eff + (1.0 - decay) * p_grid

        g_idx = np.clip(np.round(grid_t * fps).astype(np.int32), 0, n_tot - 1)
        dha_n = np.tanh(dha_max[g_idx] / 2.5)
        offsets = np.linspace(0.0, 1.0, dp_bins)[None, :]

        def _corr_at(p_vec: np.ndarray):
            t_arr = grid_t[:, None] - p_vec[:, None] * (1.0 - offsets)
            idx_arr = np.clip(np.round(t_arr * fps).astype(np.int32), 0, n_tot - 1)
            va = grid_t - p_vec >= 0.0
            t_dep = grid_t[:, None] + p_vec[:, None] * offsets
            idx_dep = np.clip(np.round(t_dep * fps).astype(np.int32), 0, n_tot - 1)
            vd = grid_t + p_vec <= feats["dur"]

            def _one(idx_m: np.ndarray) -> np.ndarray:
                acc = np.zeros(m_pts, dtype=np.float64)
                for ch, (arr, w) in enumerate(((bf_sm, 1.0), (df_sm, 0.8), (bz_sm, 0.85))):
                    mat = arr[idx_m]
                    mat = mat - mat.mean(axis=1, keepdims=True)
                    nrm = np.linalg.norm(mat, axis=1) + 1e-9
                    tc = t_cyc[ch]
                    acc += w * ((mat @ tc) / (nrm * (np.linalg.norm(tc) + 1e-9)))
                return acc / (1.0 + 0.8 + 0.85)

            c_val = np.where(
                va & vd,
                0.5 * (_one(idx_arr) + _one(idx_dep)),
                np.where(va, _one(idx_arr), _one(idx_dep)),
            )
            return c_val, idx_arr, idx_dep, va, vd

        c0, idx_arr, idx_dep, va, vd = _corr_at(p_grid)
        c_lo, *_ = _corr_at(p_grid * 0.975)
        c_hi, *_ = _corr_at(p_grid * 1.025)
        cyc_n = np.maximum(c0, np.maximum(c_lo, c_hi))

        if kb_vec is not None:
            def _c_kb(idx_m: np.ndarray) -> np.ndarray:
                mat = bz_sm[idx_m]
                mat = mat - mat.mean(axis=1, keepdims=True)
                return (mat @ kb_vec) / (np.linalg.norm(mat, axis=1) + 1e-9)
            kb_n = np.where(
                va & vd,
                0.5 * (_c_kb(idx_arr) + _c_kb(idx_dep)),
                np.where(va, _c_kb(idx_arr), _c_kb(idx_dep)),
            )
        else:
            kb_n = np.zeros(m_pts, dtype=np.float64)

        loc_n = _local_signature_corr(bf_loc, df_loc, bz_loc, t_loc, n_pre)[g_idx]

        if not is_slow and (p_ref / max(1, matras)) <= 1.2:
            m_on = (np.arange(matras) / matras)[None, :]
            m_off = ((np.arange(matras) + 0.5) / matras)[None, :]
            io_a = np.clip(np.round((grid_t[:, None] - p_grid[:, None] * (1.0 - m_on)) * fps).astype(np.int32), 0, n_tot - 1)
            if_a = np.clip(np.round((grid_t[:, None] - p_grid[:, None] * (1.0 - m_off)) * fps).astype(np.int32), 0, n_tot - 1)
            mg_n = comb_sm[io_a].mean(axis=1) - comb_sm[if_a].mean(axis=1)
        else:
            mg_n = np.zeros(m_pts, dtype=np.float64)

        if cents_v is not None and voiced_v is not None and w_muk > 0 and muk_refs:
            from . import find_mukhda

            muk_n = find_mukhda.build_vocal_mukhda_curve(
                cents_v, voiced_v, 0.1, grid_t, p_grid, muk_refs, p_ref, is_slow
            )
        else:
            muk_n = np.zeros(m_pts, dtype=np.float64)

        if muk_anc_arr is not None and w_manc > 0:
            # Soft Gaussian magnet around each high-precision seed-aligned mukhda anchor
            dists = np.min(np.abs(grid_t[:, None] - muk_anc_arr[None, :]), axis=1)
            manc_n = np.exp(-0.5 * (dists / muk_anc_sig) ** 2)
        else:
            manc_n = np.zeros(m_pts, dtype=np.float64)

        raw = (
            w_cyc * cyc_n
            + w_loc * loc_n
            + w_dha * dha_n
            + w_kb * kb_n
            + w_mg * mg_n
            + w_muk * muk_n
            + w_manc * manc_n
        )
        node = raw - float(np.median(raw))

        dp = np.full(m_pts, -1e12, dtype=np.float64)
        back = np.full(m_pts, -1, dtype=np.int32)
        prev_dt = np.zeros(m_pts, dtype=np.float64)
        dp[0] = 0.0
        prev_dt[0] = p0_eff

        for k in range(1, m_pts):
            pk = p_grid[k]
            d_lo = max(1, int(round(pk * (1.0 - max_drift) / grid_step)))
            d_hi = max(d_lo + 1, int(round(pk * (1.0 + max_drift) / grid_step)))
            j0 = max(0, k - d_hi)
            j1 = k - d_lo
            if j1 < 0:
                continue
            pv = dp[j0 : j1 + 1]
            if float(np.max(pv)) < -1e11:
                continue
            dts = (k - np.arange(j0, j1 + 1, dtype=np.float64)) * grid_step
            pen_ac = lam_ac * ((dts - pk) / pk) ** 2
            pen_sm = lam_sm * ((dts - prev_dt[j0 : j1 + 1]) / pk) ** 2
            w_dt = dts / pk
            sc = pv + w_dt * node[k] - pen_ac - pen_sm
            bi = int(np.argmax(sc))
            best_sc = float(sc[bi])
            if best_sc > -1e11:
                bj = j0 + bi
                dp[k] = best_sc
                back[k] = bj
                prev_dt[k] = 0.60 * prev_dt[bj] + 0.40 * float(dts[bi])

        tail_lo = max(1, m_pts - 1 - int(round(1.25 * p_grid[-1] / grid_step)))
        valid_end = np.where(dp[tail_lo:] > -1e11)[0]
        if len(valid_end) == 0:
            reach = np.where(dp > -1e11)[0]
            if len(reach) <= 1:
                return [], {}
            end_k = int(reach[-1])
        else:
            end_k = int(tail_lo + valid_end[int(np.argmax(dp[tail_lo + valid_end]))])

        out_ts: list[float] = []
        score_map: dict[float, float] = {}
        cur = end_k
        while cur > 0:
            t_v = float(grid_t[cur])
            out_ts.append(t_v)
            score_map[round(t_v, 3)] = float(cyc_n[cur] + 0.4 * dha_n[cur] + 0.6 * muk_n[cur] + 0.6 * manc_n[cur])
            cur = int(back[cur])
        out_ts.reverse()
        return out_ts, score_map

    def bridge_anchors(
        a: float, b: float, init_tmpl: np.ndarray
    ) -> tuple[list[dict], float]:
        """Place k-1 intermediate Sams cleanly between [a, b], shaped by the p_ac tempo curve."""
        k_est = _cycle_integral(a, b, p_ts, p_vals)
        k0 = max(1, int(round(k_est)))
        if k0 <= 1:
            return [], (b - a)

        def _run_bridge(k: int) -> tuple[list[dict], float, float]:
            out: list[dict] = []
            t_cur = a
            cur_tmpl = init_tmpl.copy()
            scores: list[float] = []
            for step_idx in range(1, k):
                rem = k - step_idx + 1
                rem_avg = (b - t_cur) / rem
                raw_ps = [_interp_period(t_cur + (r + 0.5) * rem_avg, p_ts, p_vals) for r in range(rem)]
                p_target = (b - t_cur) * (raw_ps[0] / max(1e-6, sum(raw_ps)))
                t_next, dt, corr = _step_cycle(feats, t_cur, p_target, +1, cur_tmpl, drift_frac=0.04)
                rem_after = sum(raw_ps[1:]) * ((b - t_cur) / max(1e-6, sum(raw_ps)))
                min_t = b - rem_after * 1.10
                max_t = b - rem_after * 0.90
                if not (min_t <= t_next <= max_t):
                    t_next, _ = _snap_to_onset(feats, t_cur + p_target, half_win=0.18)
                    dt = t_next - t_cur
                vec = _resample_cycle(feats, t_cur, t_next, bins=init_tmpl.shape[1])
                scores.append(float(np.sum(vec * init_tmpl)))
                out.append({
                    "t": round(t_next, 3),
                    "cycle_s": round(dt, 2),
                    "corr": round(corr, 3),
                    "taal": taal,
                    "source": "seeded",
                })
                if corr > 0.25:
                    cur_tmpl = 0.85 * cur_tmpl + 0.15 * vec
                    cur_tmpl /= np.linalg.norm(cur_tmpl) + 1e-9
                t_cur = t_next
            vec_last = _resample_cycle(feats, t_cur, b, bins=init_tmpl.shape[1])
            scores.append(float(np.sum(vec_last * init_tmpl)))
            return out, (b - t_cur), float(np.mean(scores))

        cands = [k0]
        if k0 >= 8:
            dks = (-2, -1, 1, 2) if k0 >= 40 else (-1, 1)
            for dk in dks:
                kc = k0 + dk
                if kc >= 2 and 0.85 * k_est <= kc <= 1.15 * k_est:
                    cands.append(kc)
        best_out, best_end_p, best_score = _run_bridge(k0)
        for kc in cands[1:]:
            o, ep, sc = _run_bridge(kc)
            if sc > best_score + 0.02:
                best_out, best_end_p, best_score = o, ep, sc
        return best_out, best_end_p

    # Estimate local cycle period at first and last anchors
    first_period: float | None = None
    last_period: float | None = None
    if len(anchors) >= 2:
        k0 = max(1, int(round(_cycle_integral(anchors[0], anchors[1], p_ts, p_vals))))
        first_period = (anchors[1] - anchors[0]) / k0
        k1 = max(1, int(round(_cycle_integral(anchors[-2], anchors[-1], p_ts, p_vals))))
        last_period = (anchors[-1] - anchors[-2]) / k1
    else:
        first_period = last_period = seeded_period

    # Collect anchors + bridged interior Sams first
    interior_sams: list[dict] = []
    for idx, a in enumerate(anchors):
        local_p = first_period if idx == 0 else _interp_period(a, p_ts, p_vals)
        interior_sams.append({
            "t": round(a, 3),
            "cycle_s": round(local_p or _interp_period(a, p_ts, p_vals), 2),
            "corr": 1.0,
            "taal": taal,
            "source": "tap" if sec_taps else "auto-seed",
        })
        if idx + 1 < len(anchors):
            b = anchors[idx + 1]
            mid, end_p = bridge_anchors(a, b, tmpl)
            interior_sams.extend(mid)
            if idx + 1 == len(anchors) - 1:
                last_period = end_p
    interior_ts = sorted(float(s["t"]) for s in interior_sams)

    # Multi-pass EM Viterbi DP propagation backward from anchors[0] and forward from anchors[-1]
    if is_slow:
        p1_kw = dict(w_cyc=1.40, w_loc=0.90, w_dha=0.35, w_kb=0.40, w_mg=0.0, w_muk=1.40, w_manc=2.20, lam_ac=8.0, lam_sm=65.0, max_drift=0.105)
        p2_kw = dict(w_cyc=1.70, w_loc=1.00, w_dha=0.35, w_kb=0.35, w_mg=0.0, w_muk=1.50, w_manc=2.20, lam_ac=8.0, lam_sm=65.0, max_drift=0.105)
        seed_blend = 0.35
    else:
        p1_kw = dict(w_cyc=0.35, w_loc=0.25, w_dha=1.10, w_kb=0.45, w_mg=0.90, w_muk=1.20, w_manc=1.80, lam_ac=10.0, lam_sm=80.0, max_drift=0.095)
        p2_kw = dict(w_cyc=1.45, w_loc=0.65, w_dha=0.80, w_kb=0.30, w_mg=0.65, w_muk=1.30, w_manc=1.80, lam_ac=10.0, lam_sm=80.0, max_drift=0.095)
        seed_blend = 0.0

    bwd_ts, bwd_sc = viterbi_dir(anchors[0], start, -1, t_seed, t_loc_seed, first_period, muk_refs=anchors, **p1_kw)
    fwd_ts, fwd_sc = viterbi_dir(anchors[-1], end, +1, t_seed, t_loc_seed, last_period, muk_refs=anchors, **p1_kw)
    score_map = {**bwd_sc, **fwd_sc}
    all_ts = _trim_trailing_silence(feats, sorted(bwd_ts + interior_ts + fwd_ts), start, end, anchors[-1])

    def _build_em(ts_list: list[float], sc_map: dict[float, float], blend: float) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(sc_map.get(round(b, 3), 0.5), a, b) for a, b in zip(ts_list, ts_list[1:])]
        if (is_slow and len(pairs) >= 6) or (not is_slow and len(pairs) >= 12):
            pairs.sort(key=lambda x: x[0], reverse=True)
            keep_frac = 0.55 if is_slow else 0.65
            pairs = pairs[: max(5, int(round(keep_frac * len(pairs))))]
        c_vecs = [_resample_3ch(bf_sm, df_sm, bz_sm, fps, a, b, bins=dp_bins) for _, a, b in pairs]
        t_st = np.mean(c_vecs, axis=0)
        for ch in range(3):
            t_st[ch] /= np.linalg.norm(t_st[ch]) + 1e-9
        if blend > 0:
            t_st = blend * t_seed + (1.0 - blend) * t_st
            for ch in range(3):
                t_st[ch] /= np.linalg.norm(t_st[ch]) + 1e-9
        l_sams = [b for _, _, b in pairs] + list(anchors)
        l_vecs = [_extract_local_signature(bf_loc, df_loc, bz_loc, fps, s, n_pre, n_post) for s in l_sams]
        tl_st = np.mean(l_vecs, axis=0)
        for ch in range(3):
            tl_st[ch] /= np.linalg.norm(tl_st[ch]) + 1e-9
        if blend > 0:
            tl_st = blend * t_loc_seed + (1.0 - blend) * tl_st
            for ch in range(3):
                tl_st[ch] /= np.linalg.norm(tl_st[ch]) + 1e-9
        return t_st, tl_st

    if len(all_ts) >= 4:
        t_end_act = min(end, all_ts[-1] + 1.5 * p_ref)
        for pass_idx, blend_w in enumerate((seed_blend, seed_blend * 0.5)):
            t_st, tl_st = _build_em(all_ts, score_map, blend_w)
            c_mids = 0.5 * (np.array(all_ts[:-1]) + np.array(all_ts[1:]))
            c_dts = np.diff(all_ts)
            p_ov = (
                (c_mids, ndi.median_filter(c_dts, size=min(5, len(c_dts)), mode="nearest"))
                if len(c_dts) >= 5
                else None
            )
            bwd_ts, bwd_sc = viterbi_dir(anchors[0], start, -1, t_st, tl_st, first_period, muk_refs=all_ts, p_ov=p_ov, **p2_kw)
            fwd_ts, fwd_sc = viterbi_dir(anchors[-1], t_end_act, +1, t_st, tl_st, last_period, muk_refs=all_ts, p_ov=p_ov, **p2_kw)
            score_map = {**bwd_sc, **fwd_sc}
            all_ts = _trim_trailing_silence(feats, sorted(bwd_ts + interior_ts + fwd_ts), start, end, anchors[-1])
            if pass_idx == 0 and len(all_ts) < 6:
                break

    # Snap propagated Sams onto exact nearby Dha onset (leaving anchor/bridged Sams untouched)
    hw = min(0.20, max(0.06, p_ref * 0.008))
    bwd_snapped: list[dict] = []
    prev_t = anchors[0]
    for raw_t in sorted(bwd_ts, reverse=True):
        if raw_t < start - 0.5:
            continue
        sn, _ = _snap_to_onset(feats, raw_t, half_win=hw)
        bwd_snapped.append({
            "t": round(sn, 3),
            "cycle_s": round(abs(prev_t - sn), 2),
            "corr": round(score_map.get(round(raw_t, 3), 0.0), 3),
            "taal": taal,
            "source": source,
        })
        prev_t = sn
    bwd_snapped.reverse()

    max_fwd_t = all_ts[-1] + 0.5 if all_ts else end
    fwd_snapped: list[dict] = []
    prev_t = anchors[-1]
    for raw_t in sorted(fwd_ts):
        if raw_t > max_fwd_t:
            break
        sn, _ = _snap_to_onset(feats, raw_t, half_win=hw)
        fwd_snapped.append({
            "t": round(sn, 3),
            "cycle_s": round(abs(sn - prev_t), 2),
            "corr": round(score_map.get(round(raw_t, 3), 0.0), 3),
            "taal": taal,
            "source": source,
        })
        prev_t = sn

    sams: list[dict] = bwd_snapped + interior_sams + fwd_snapped

    # Deduplicate any sams closer than 40% of min cycle
    sams.sort(key=lambda x: x["t"])
    dedup: list[dict] = []
    min_gap = 0.4 * min(approx)
    for s in sams:
        if dedup and s["t"] - dedup[-1]["t"] < min_gap:
            if s["source"] == "tap":
                dedup[-1] = s
            continue
        dedup.append(s)

    if not is_slow:
        rescued = _fast_khali_rescue(feats, section, sec_taps, dedup)
        if rescued is not None:
            dedup = rescued

    if return_anchor_audit:
        return dedup, sec_taps, rejected_taps
    return dedup


def _snap_tap(
    feats: dict,
    t: float,
    back_s: float = 0.25,
    fwd_s: float = 0.20,
) -> float:
    """Snap a human tap onto the exact nearby resonant tabla Dha stroke (accounting for reaction lag)."""
    fps = feats["fps"]
    c = feats.get("dha", feats["comb"])
    center = int(round(t * fps))
    i0 = max(0, int(round((t - back_s) * fps)))
    i1 = min(len(c), int(round((t + fwd_s) * fps)) + 1)
    if i1 <= i0:
        return t
    idx = np.arange(i0, i1)
    # Preference for staying within sub-second tap neighborhood while locking onto a strong Dha peak
    sigma = max(1.0, 0.14 * fps)
    prior = np.exp(-0.5 * ((idx - center) / sigma) ** 2)
    scored = c[i0:i1] * (0.40 + 0.60 * prior)
    best = i0 + int(np.argmax(scored))
    return round(best / fps, 3)


def _merge_anchors(old_anchors: list[float], new_taps: list[float], tol_s: float = 2.0) -> list[float]:
    """Combine prior confirmed anchors with new manual taps; new taps override nearby old ones."""
    # Collapse duplicate new taps within tol_s (keeping the mean/latest representative)
    merged: list[float] = []
    for t in sorted(new_taps):
        if merged and abs(t - merged[-1]) <= tol_s:
            merged[-1] = t
        else:
            merged.append(t)
    # Add old anchors only if no new tap is within tol_s
    for a in sorted(old_anchors):
        if not any(abs(a - m) <= tol_s for m in merged):
            merged.append(a)
    return sorted(merged)


def track_recording(slug: str, extra_taps: list[float] | None = None, merge_tol: float = 2.0) -> dict:
    d = DATA / slug
    wav = d / "work" / "no_vocals.wav"
    if not wav.exists():
        raise FileNotFoundError(f"Missing {wav}")
    taal_path = d / "taal.json"
    if not taal_path.exists():
        raise FileNotFoundError(f"Missing {taal_path} (needs sections with start, end, taal, matras, cycle_s_approx)")
    taal_cfg = json.loads(taal_path.read_text())
    taps_path = d / "sam_taps.json"
    sam_path = d / "sam.json"

    manual_taps = json.loads(taps_path.read_text()) if taps_path.exists() else []
    prev_anchors: list[float] = []
    if sam_path.exists():
        prev_data = json.loads(sam_path.read_text())
        prev_anchors = list(prev_data.get("anchors") or [])
    new_inputs = list(manual_taps) + list(extra_taps or [])
    combined = _merge_anchors(prev_anchors, new_inputs, tol_s=merge_tol)

    feats = extract_tabla_features(wav)
    # Snap newly added manual taps onto the exact nearby tabla stroke; keep already-snapped anchors as-is.
    snapped_anchors: list[float] = []
    for t in combined:
        is_new = any(abs(t - nt) < 1e-4 for nt in new_inputs)
        snapped_anchors.append(_snap_tap(feats, t) if is_new else round(t, 3))
    snapped_anchors = _merge_anchors([], snapped_anchors, tol_s=merge_tol)

    perf_path = d / "performance.json"
    perf_data = json.loads(perf_path.read_text()) if perf_path.exists() else None
    pitch_grid = None
    if perf_data is not None:
        from . import find_mukhda

        pitch_grid = find_mukhda.build_pitch_grid(perf_data, dt=0.1)

    all_sams: list[dict] = []
    kept_anchors: list[float] = []
    rejected_anchors: list[float] = []
    sec_summaries = []
    for sec in taal_cfg.get("sections", []):
        sec_end = float(sec["end"]) if sec.get("end") is not None else float(feats["dur"])
        sec_in = [a for a in snapped_anchors if float(sec["start"]) - 1.0 <= a <= sec_end + 1.0]
        if len(sec_in) < 2 and perf_data is not None:
            from . import find_mukhda
            mk = find_mukhda.discover_section_anchors(perf_data, feats, sec, taps=sec_in)
            if mk.get("anchors"):
                sec_in = _merge_anchors(mk["anchors"], sec_in, tol_s=merge_tol)
        found, sec_kept, sec_rej = track_section(
            feats, sec, sec_in, return_anchor_audit=True, pitch_grid=pitch_grid
        )
        all_sams.extend(found)
        kept_anchors.extend(sec_kept)
        rejected_anchors.extend(sec_rej)
        cycs = [x["cycle_s"] for x in found if "cycle_s" in x]
        corrs = [x["corr"] for x in found if x["source"] not in ("tap", "auto-seed")]
        sec_summaries.append({
            "taal": sec.get("taal"),
            "laya": sec.get("laya"),
            "start": sec.get("start"),
            "end": sec.get("end"),
            "count": len(found),
            "cycle_s_range": [round(min(cycs), 2), round(max(cycs), 2)] if cycs else None,
            "median_corr": round(float(np.median(corrs)), 3) if corrs else None,
            "mode": found[0]["source"] if found else "none",
            "rejected_anchors": sec_rej,
        })

    all_sams.sort(key=lambda x: x["t"])
    kept_anchors = sorted(set(round(a, 3) for a in kept_anchors))
    rejected_anchors = sorted(set(round(a, 3) for a in rejected_anchors))
    # Prune manual taps that were processed in this run and are now either covered by a
    # regenerated Sam or explicitly rejected as off-phase. Re-read taps_path first so any
    # new taps added by the listener while track_sam was running are never overwritten.
    if taps_path.exists():
        current_disk_taps = json.loads(taps_path.read_text())
        processed = set(round(float(x), 3) for x in manual_taps)
        to_prune = {
            round(float(t), 3)
            for t in manual_taps
            if (
                any(abs(t - s["t"]) <= merge_tol for s in all_sams)
                or any(abs(t - r) <= 0.6 for r in rejected_anchors)
            )
        }
        remaining_taps = [
            t for t in current_disk_taps
            if not (round(float(t), 3) in processed and round(float(t), 3) in to_prune)
        ]
        pruned_count = len(current_disk_taps) - len(remaining_taps)
        if pruned_count > 0:
            taps_path.write_text(json.dumps(remaining_taps, indent=1) + "\n")
    else:
        pruned_count = 0

    payload = {
        "slug": slug,
        "taps_used": len(kept_anchors),
        "pruned_manual_taps": pruned_count,
        "rejected_anchors": rejected_anchors,
        "anchors": kept_anchors,
        "sections": sec_summaries,
        "sams": all_sams,
    }
    sam_path.write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("slugs", nargs="*")
    p.add_argument("--seed", default=None, help="Comma-separated seed Sam times in seconds (e.g. 128.6,157.4,186.1)")
    p.add_argument("--no-refine", action="store_true",
                   help="skip pipeline.refine_sam (Sams onto the Dha onset at 1 ms)")
    args = p.parse_args()
    extra = [float(x) for x in args.seed.split(",") if x.strip()] if args.seed else None
    slugs = args.slugs or sorted(d.name for d in DATA.iterdir() if (d / "taal.json").exists())
    for slug in slugs:
        res = track_recording(slug, extra_taps=extra)
        if not args.no_refine:
            from .refine_sam import refine_recording
            ref = refine_recording(slug)
            res["sams"] = ref["sams"]
            n_ch = sum(1 for s in ref["sams"] if "t_tracked" in s)
            n_mv = sum(1 for s in ref["sams"] if s.get("refine") == "stroke")
            print(f"  refined {n_ch} Sams onto the Dha onset ({n_mv} moved to another stroke)")
        pruned = res.get("pruned_manual_taps", 0)
        rej = res.get("rejected_anchors") or []
        extra_msg = f", pruned {pruned} manual taps" if pruned else ""
        if rej:
            extra_msg += f", rejected {len(rej)} off-phase: {rej}"
        print(f"=== {slug}: {len(res['sams'])} sams (anchors: {res['taps_used']}{extra_msg}) ===")
        for s in res["sections"]:
            print(f"  {s['laya'] or ''} {s['taal']}: {s['count']} sams · cycle {s['cycle_s_range']}s · med corr {s['median_corr']} · mode={s['mode']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
