#!/usr/bin/env python3
"""Blind vocal-mukhda + tabla-theka anchor discovery for Sam tracking.

Finds the recurring melodic mukhda phrase in a khayal section from the pitch
contour in performance.json, estimates the avartan cycle period from pairwise
mukhda intervals, and snaps the mukhda returns to Beat 1 (Sam) using stacked
tabla bayan+dayan strokes (and Khali bayan dropout) — or locks all mukhda
anchors to an exact phase offset from a single seed tap.

Usage:
    python3 -m pipeline.find_mukhda <slug>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

from . import track_sam

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def build_pitch_grid(perf: dict, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Sample performance.json pitch contour onto a uniform dt-second grid."""
    contour = perf.get("contour") or {}
    step = float(contour.get("step") or 0.01)
    runs = contour.get("runs") or []
    if not runs:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=bool)
    max_t = max(t0 + len(arr) * step for t0, arr in runs) + 1.0
    n = int(math.ceil(max_t / dt))
    sums = np.zeros(n, dtype=np.float64)
    cnts = np.zeros(n, dtype=np.int32)
    for t0, arr in runs:
        a = np.asarray(arr, dtype=np.float64)
        ts = t0 + np.arange(len(a)) * step
        idx = np.clip((ts / dt).astype(int), 0, n - 1)
        np.add.at(sums, idx, a)
        np.add.at(cnts, idx, 1)
    voiced = cnts > 0
    cents = np.where(voiced, sums / np.maximum(cnts, 1), np.nan)
    return cents, voiced


def find_mukhda_matches(
    cents: np.ndarray,
    voiced: np.ndarray,
    dt: float,
    sec_start: float,
    sec_end: float,
    *,
    win_s: float = 7.0,
    min_sep_s: float = 18.0,
    search_intro_s: float = 240.0,
    max_err: float = 80.0,
) -> dict | None:
    """Discover the strongest repeating vocal mukhda motif inside [sec_start, sec_end]."""
    i0 = max(0, int(sec_start / dt))
    i1 = min(len(cents), int(sec_end / dt))
    W = max(5, int(round(win_s / dt)))
    if i1 - i0 < 3 * W:
        return None
    seg_c = cents[i0:i1]
    seg_v = voiced[i0:i1]
    C_win = sliding_window_view(np.nan_to_num(seg_c, nan=0.0), W)
    V_win = sliding_window_view(seg_v.astype(np.float32), W)

    intro_n = min(len(C_win), int(search_intro_s / dt))
    stride = max(1, int(round(0.5 / dt)))
    best = None
    for k in range(0, intro_n, stride):
        tv = seg_v[k : k + W]
        if tv.mean() < 0.58:
            continue
        if np.std(seg_c[k : k + W][tv]) < 130.0:
            continue
        tc = np.nan_to_num(seg_c[k : k + W], nan=0.0)
        both = V_win * tv[None, :]
        ov = both.sum(axis=1)
        min_ov = max(8.0, 0.55 * tv.sum())
        err = np.where(
            ov >= min_ov,
            (np.abs(C_win - tc[None, :]) * both).sum(axis=1) / np.maximum(ov, 1.0),
            999.0,
        )
        sim = np.maximum(0.0, max_err - err)
        peaks, _ = find_peaks(sim, height=10.0, distance=max(1, int(min_sep_s / dt)))
        if len(peaks) < 3:
            continue
        span_frac = float((peaks[-1] - peaks[0]) / max(1, len(C_win)))
        mean_e = float(np.mean(err[peaks]))
        score = len(peaks) * (max_err - mean_e) * (0.4 + 0.6 * span_frac)
        if best is None or score > best["score"]:
            mts = [round(sec_start + float(p) * dt, 2) for p in peaks]
            best = {
                "score": round(score, 2),
                "template_t": round(sec_start + float(k) * dt, 2),
                "win_s": win_s,
                "mean_err_cents": round(mean_e, 1),
                "matches": mts,
            }
    return best


def estimate_cycle_period(
    match_ts: list[float], p_min: float = 4.0, p_max: float = 65.0
) -> float:
    """Estimate fundamental avartan duration T from pairwise mukhda intervals."""
    diffs = [
        match_ts[j] - match_ts[i]
        for i in range(len(match_ts))
        for j in range(i + 1, min(i + 5, len(match_ts)))
        if p_min <= (match_ts[j] - match_ts[i]) <= p_max * 2.5
    ]
    if not diffs:
        return round(0.5 * (p_min + p_max), 2)
    arr = np.array(diffs, dtype=np.float64)
    best_T, best_s = p_min, -1.0
    for T in np.arange(p_min, p_max, 0.1):
        k = np.maximum(1.0, np.round(arr / T))
        rel = np.abs(arr - k * T) / T
        s = float(np.sum(np.exp(-0.5 * (rel / 0.025) ** 2) * (rel < 0.07) / np.sqrt(k)))
        if s > best_s:
            best_s, best_T = s, float(T)
    return round(best_T, 2)


def snap_mukhda_to_sam(
    match_ts: list[float],
    feats: dict,
    win_s: float,
    est_period: float,
    *,
    seed_tap: float | None = None,
) -> tuple[float, list[float]]:
    """Map mukhda start times to Beat-1 (Sam) timestamps.

    If `seed_tap` is given, pins the constant offset delta from the closest
    mukhda match to `seed_tap`. Otherwise picks delta blindly by maximizing
    stacked tabla Dha (bayan + dayan) minus Khali half-cycle bayan energy.
    """
    fps = float(feats["fps"])
    bayan_z = np.asarray(feats["bayan_z"], dtype=np.float64)
    comb = np.asarray(feats["comb"], dtype=np.float64)
    n = len(comb)
    ker = np.hanning(7)
    ker /= ker.sum()
    dha = np.convolve(np.maximum(0.0, bayan_z) + 0.8 * comb, ker, mode="same")
    bayan_s = np.convolve(np.maximum(0.0, bayan_z), np.ones(15) / 15.0, mode="same")

    if seed_tap is not None and match_ts:
        nearest = min(match_ts, key=lambda m: abs(m - seed_tap))
        best_d = float(seed_tap - nearest)
    else:
        deltas = np.arange(-1.5, win_s + 1.5, 0.04)
        best_d, best_sc = 0.0, -1e9
        for d in deltas:
            vals = []
            for m in match_ts:
                idx = int(round((m + d) * fps))
                if 0 <= idx < n:
                    v = float(dha[idx])
                    kidx = int(round((m + d + 0.5 * est_period) * fps))
                    if 0 <= kidx < n:
                        v -= 0.35 * float(bayan_s[kidx])
                    vals.append(v)
            if vals:
                sc = float(np.mean(vals))
                if sc > best_sc:
                    best_sc, best_d = sc, float(d)

    rad = int(round(0.35 * fps))
    snapped: list[float] = []
    for m in match_ts:
        c = int(round((m + best_d) * fps))
        lo, hi = max(0, c - rad), min(n, c + rad + 1)
        if hi > lo:
            pk = lo + int(np.argmax(dha[lo:hi]))
            snapped.append(round(pk / fps, 2))
    return round(best_d, 2), snapped


def discover_section_anchors(
    perf: dict,
    feats: dict,
    sec: dict,
    *,
    taps: list[float] | None = None,
) -> dict:
    """Discover mukhda-based Sam anchors for one taal.json section."""
    s0 = float(sec["start"])
    s1 = float(sec["end"]) if sec.get("end") is not None else float(feats["dur"])
    p_lo, p_hi = sorted(float(x) for x in sec["cycle_s_approx"])
    is_vilambit = p_hi >= 18.0
    win_s = 7.0 if is_vilambit else 2.5
    min_sep = max(3.5, 0.55 * p_lo)
    cents, voiced = build_pitch_grid(perf, dt=0.1)
    found = find_mukhda_matches(
        cents, voiced, 0.1, s0, s1, win_s=win_s, min_sep_s=min_sep
    )
    if not found:
        return {"anchors": [], "mukhda": None}
    est_T = estimate_cycle_period(found["matches"], p_lo * 0.75, p_hi * 1.25)
    sec_taps = [t for t in (taps or []) if s0 - 1.0 <= t <= s1 + 1.0]
    seed_tap = sec_taps[0] if sec_taps else None
    delta, snapped = snap_mukhda_to_sam(
        found["matches"], feats, win_s, est_T, seed_tap=seed_tap
    )
    return {
        "anchors": snapped,
        "est_period_s": est_T,
        "phase_delta_s": delta,
        "phase_source": "seed_tap" if seed_tap is not None else "blind_tabla",
        "mukhda": found,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 -m pipeline.find_mukhda <slug>")
        return 1
    slug = sys.argv[1]
    d = DATA / slug
    perf = json.loads((d / "performance.json").read_text())
    taal = json.loads((d / "taal.json").read_text())
    taps_p = d / "sam_taps.json"
    taps = json.loads(taps_p.read_text()).get("taps", []) if taps_p.exists() else []
    feats = track_sam.extract_tabla_features(d / "work" / "no_vocals.wav")
    for sec in taal["sections"]:
        res = discover_section_anchors(perf, feats, sec, taps=taps)
        print(
            f"{sec.get('name', sec['taal'])}: {len(res['anchors'])} anchors "
            f"(T~{res.get('est_period_s')}s, delta={res.get('phase_delta_s')}s, {res.get('phase_source')})"
        )
        print("  first 10:", res["anchors"][:10])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
