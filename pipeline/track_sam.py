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
    18s windows and scales by `matras`, which tracks rapid tabla-solo accelerations
    without global polynomial smearing. Falls back to cycle-lag autocorrelation for
    vilambit taals or weak matra pulse.
    """
    fps = feats["fps"]
    p_hi, p_lo = max(approx_range), min(approx_range)
    lag_lo = max(1.0, p_lo * 0.85)
    lag_hi = p_hi * 1.15

    if matras and matras >= 4 and (p_hi / matras) <= 0.75:
        m_ker = np.exp(-0.5 * (np.arange(-2, 3) / 1.1) ** 2)
        m_ker /= m_ker.sum()
        m_comb = np.convolve(feats["comb"], m_ker, mode="same")
        mlo = max(0.14, (p_lo / matras) * 0.82)
        mhi = min(0.90, (p_hi / matras) * 1.18)
        m_win = 18.0
        m_hop = 4.0
        mts, ac_slices, mconfs = [], [], []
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
            ts_arr = np.array(mts, dtype=np.float64)
            ps_arr = lags_s[path] * matras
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


def track_section(
    feats: dict,
    section: dict,
    taps: list[float],
    return_anchor_audit: bool = False,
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

    # Section mean percussive energy (used to stop propagating into post-performance applause/silence).
    fps = feats["fps"]
    perc_e = feats.get("perc_e")
    sec_perc_mean: float | None = None
    if perc_e is not None:
        s0 = max(0, int(round(start * fps)))
        s1 = min(len(perc_e), int(round(end * fps)))
        if s1 > s0:
            sec_perc_mean = float(np.mean(perc_e[s0:s1]))

    # Build initial theka template + anchor(s)
    seeded_period: float | None = None
    if len(sec_taps) >= 2:
        # Build a clean averaged theka template from nearby pairs of anchors (k <= 8 so tempo drift
        # across 10-minute gaps doesn't blur the template).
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

    sams: list[dict] = []

    def propagate(
        t_start: float,
        t_limit: float,
        direction: int,
        init_tmpl: np.ndarray,
        init_period: float | None = None,
    ) -> list[dict]:
        out: list[dict] = []
        t_cur = t_start
        p_cur = init_period if init_period is not None else _interp_period(t_cur, p_ts, p_vals)
        cur_tmpl = init_tmpl.copy()
        ac_w = 0.25 if init_period is not None else 0.35
        step_drift = 0.045 if (len(p_ts) >= 6 and p_cur < 15.0) else 0.055
        while True:
            p_ac = _interp_period(t_cur, p_ts, p_vals)
            p_est = (1.0 - ac_w) * p_cur + ac_w * p_ac
            # On long sections (>=6 AC windows), prevent period from wandering >10% off the AC curve.
            if len(p_ts) >= 6:
                p_est = max(p_ac * 0.90, min(p_ac * 1.10, p_est))
            t_next, dt, corr = _step_cycle(feats, t_cur, p_est, direction, cur_tmpl, drift_frac=step_drift)
            if direction > 0 and t_next > t_limit:
                break
            if direction < 0 and t_next < t_limit:
                break
            if dt < 0.65 * min(approx):
                break
            # Stop propagating into post-performance silence/applause when tabla drops out.
            if perc_e is not None and sec_perc_mean and sec_perc_mean > 1e-6:
                a_e, b_e = (t_cur, t_next) if direction > 0 else (t_next, t_cur)
                e0, e1 = max(0, int(round(a_e * fps))), min(len(perc_e), int(round(b_e * fps)))
                if e1 > e0 and float(np.mean(perc_e[e0:e1])) < 0.35 * sec_perc_mean:
                    break
            out.append({
                "t": round(t_next, 3),
                "cycle_s": round(dt, 2),
                "corr": round(corr, 3),
                "taal": taal,
                "source": source,
            })
            # Slowly adapt theka template when match is strong
            if corr > 0.25:
                a, b = (t_cur, t_next) if direction > 0 else (t_next, t_cur)
                vec = _resample_cycle(feats, a, b, bins=cur_tmpl.shape[1])
                cur_tmpl = 0.85 * cur_tmpl + 0.15 * vec
                cur_tmpl /= np.linalg.norm(cur_tmpl) + 1e-9
            p_cur = 0.35 * p_cur + 0.65 * dt
            t_cur = t_next
        return out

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
                # Weight this cycle's duration proportionally to the local tempo curve p_ac(t)
                rem_avg = (b - t_cur) / rem
                raw_ps = [_interp_period(t_cur + (r + 0.5) * rem_avg, p_ts, p_vals) for r in range(rem)]
                p_target = (b - t_cur) * (raw_ps[0] / max(1e-6, sum(raw_ps)))
                t_next, dt, corr = _step_cycle(feats, t_cur, p_target, +1, cur_tmpl, drift_frac=0.04)
                # Keep remaining time feasible relative to expected remaining curve duration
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

        # On long bridges (k >= 8), a tiny 1-2% bias in p_ac can flip round(k_est) by +/-1 cycle,
        # causing a half-cycle phase wrap in the middle. Score k0-1, k0, k0+1 against the fixed
        # theka template and pick the cycle count that stays locked in phase throughout.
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

    # Estimate local cycle period at first and last anchors (not globally from anchors[0..1]!).
    first_period: float | None = None
    last_period: float | None = None
    if len(anchors) >= 2:
        k0 = max(1, int(round(_cycle_integral(anchors[0], anchors[1], p_ts, p_vals))))
        first_period = (anchors[1] - anchors[0]) / k0
        k1 = max(1, int(round(_cycle_integral(anchors[-2], anchors[-1], p_ts, p_vals))))
        last_period = (anchors[-1] - anchors[-2]) / k1
    else:
        first_period = last_period = seeded_period

    # Propagate backward from first anchor to section start
    sams.extend(reversed(propagate(anchors[0], start, -1, tmpl, first_period)))

    # Add anchors and bridge any multi-cycle gaps between consecutive anchors
    for idx, a in enumerate(anchors):
        local_p = first_period if idx == 0 else _interp_period(a, p_ts, p_vals)
        sams.append({"t": round(a, 3), "cycle_s": round(local_p or _interp_period(a, p_ts, p_vals), 2),
                     "corr": 1.0, "taal": taal, "source": "tap" if sec_taps else "auto-seed"})
        if idx + 1 < len(anchors):
            b = anchors[idx + 1]
            mid, end_p = bridge_anchors(a, b, tmpl)
            sams.extend(mid)
            if idx + 1 == len(anchors) - 1:
                last_period = end_p

    # Propagate forward from last anchor to section end using the local period at anchors[-1]
    sams.extend(propagate(anchors[-1], end, +1, tmpl, last_period))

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
        found, sec_kept, sec_rej = track_section(feats, sec, sec_in, return_anchor_audit=True)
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
