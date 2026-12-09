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

    best_d: float | None = None
    if seed_tap is not None and match_ts:
        # Only pin directly when a mukhda match actually overlaps seed_tap (avoids huge multi-cycle offsets).
        overlaps = [float(seed_tap - m) for m in match_ts if -1.5 <= (seed_tap - m) <= win_s + 1.5]
        if overlaps:
            best_d = min(overlaps, key=lambda d: abs(d - 0.7 * win_s))
    if best_d is None:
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


def discover_seed_aligned_anchors(
    cents: np.ndarray,
    voiced: np.ndarray,
    feats: dict,
    sec: dict,
    seeds: list[float],
    *,
    dt: float = 0.1,
) -> tuple[list[float], float | None]:
    """Return high-precision vocal-mukhda Sam anchors pinned directly by overlapping seeds.

    Requires:
      1) >= 4 repeating mukhda matches in the section,
      2) direct overlap between at least one seed Sam and a mukhda match (so delta is
         unambiguously pinned without blind phase guessing; multiple overlaps must agree
         within 0.50 s),
      3) strong periodicity: >= 60% of consecutive match gaps are near integer multiples
         of the estimated cycle period est_T (rejecting non-periodic vocal fragments).
    """
    if not seeds or len(cents) < 20:
        return [], None
    s0 = float(sec.get("start", 0.0))
    s1 = float(sec["end"]) if sec.get("end") is not None else float(feats["dur"])
    p_lo, p_hi = sorted(float(x) for x in (sec.get("cycle_s_approx") or [6.0, 8.0]))
    win_s = 7.0 if p_hi >= 18.0 else 2.5
    min_sep = max(3.5, 0.55 * p_lo)
    found = find_mukhda_matches(cents, voiced, dt, s0, s1, win_s=win_s, min_sep_s=min_sep)
    if not found or len(found["matches"]) < 4:
        return [], None
    matches = found["matches"]

    overlaps = [float(st - m) for st in seeds for m in matches if -1.5 <= (st - m) <= win_s + 1.5]
    if not overlaps:
        return [], None
    if len(overlaps) >= 2 and (max(overlaps) - min(overlaps)) > 0.50:
        return [], None
    best_d = float(np.median(overlaps))

    est_T = estimate_cycle_period(matches, p_lo * 0.78, p_hi * 1.22)
    gaps = [b - a for a, b in zip(matches, matches[1:])]
    if not gaps:
        return [], None
    periodic_hits = sum(
        1
        for g in gaps
        if g >= 0.75 * est_T and abs((g / est_T) - round(g / est_T)) <= 0.14
    )
    if periodic_hits / len(gaps) < 0.60:
        return [], None

    fps = float(feats["fps"])
    bayan_z = np.asarray(feats["bayan_z"], dtype=np.float64)
    comb = np.asarray(feats["comb"], dtype=np.float64)
    n = len(comb)
    ker = np.hanning(7)
    ker /= ker.sum()
    dha = np.convolve(np.maximum(0.0, bayan_z) + 0.8 * comb, ker, mode="same")
    rad = int(round(0.35 * fps))
    snapped: list[float] = []
    for m in matches:
        c = int(round((m + best_d) * fps))
        lo, hi = max(0, c - rad), min(n, c + rad + 1)
        if hi > lo:
            pk = lo + int(np.argmax(dha[lo:hi]))
            snapped.append(round(pk / fps, 3))
    return snapped, est_T


def build_vocal_mukhda_curve(
    cents: np.ndarray,
    voiced: np.ndarray,
    dt: float,
    grid_t: np.ndarray,
    p_grid: np.ndarray,
    ref_sams: list[float],
    p_ref: float,
    is_slow: bool,
) -> np.ndarray:
    """Compute self-gated cycle-fraction vocal mukhda similarity at each grid_t.

    Sampling in cycle fraction [-f_pre * p(t), +f_post * p(t)] keeps the vocal mukhda
    aligned even across 30-35% tempo accelerations. Returns zeros if no distinct
    recurring melodic motif exists (peak-to-background lift gate).
    """
    m_pts = len(grid_t)
    n_tot = len(cents)
    if n_tot < 20 or not ref_sams or m_pts < 2:
        return np.zeros(m_pts, dtype=np.float64)

    w_pre_s = min(6.0, max(1.8, 0.30 * p_ref))
    w_post_s = min(1.2, max(0.35, 0.10 * p_ref))
    f_pre = w_pre_s / max(1e-6, p_ref)
    f_post = w_post_s / max(1e-6, p_ref)
    n_bins = 28 if is_slow else 20
    rel_offs = np.linspace(-f_pre, f_post, n_bins)

    c_clean = np.nan_to_num(cents, nan=0.0)
    v_f = voiced.astype(np.float32)

    def _sample(ts_arr: np.ndarray, ps_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t_mat = ts_arr[:, None] + ps_arr[:, None] * rel_offs[None, :]
        idx = np.clip(np.round(t_mat / dt).astype(np.int32), 0, n_tot - 1)
        return c_clean[idx], v_f[idx]

    asc = grid_t[0] < grid_t[-1]
    gt_s = grid_t if asc else grid_t[::-1]
    pg_s = p_grid if asc else p_grid[::-1]
    ref_ts = np.asarray(ref_sams, dtype=np.float64)
    ref_ps = np.interp(ref_ts, gt_s, pg_s)
    ref_c, ref_v = _sample(ref_ts, ref_ps)

    valid_tmpls: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(len(ref_sams)):
        vm = ref_v[k] > 0.5
        if float(vm.mean()) < 0.38:
            continue
        if float(np.std(ref_c[k][vm])) < 90.0:
            continue
        valid_tmpls.append((ref_c[k], ref_v[k]))
    if not valid_tmpls:
        return np.zeros(m_pts, dtype=np.float64)

    if len(valid_tmpls) >= 5:
        k_cnt = len(valid_tmpls)
        tc_all = np.vstack([x[0] for x in valid_tmpls])
        tv_all = np.vstack([x[1] for x in valid_tmpls])
        best_cluster = None
        best_score = -1.0
        for i in range(k_cnt):
            both = tv_all * tv_all[i : i + 1]
            ov = both.sum(axis=1)
            min_ov = max(5.0, 0.50 * float(tv_all[i].sum()))
            errs = np.where(
                ov >= min_ov,
                (np.abs(tc_all - tc_all[i : i + 1]) * both).sum(axis=1) / np.maximum(ov, 1.0),
                999.0,
            )
            members = np.where(errs <= 85.0)[0]
            sc = float(np.sum(np.maximum(0.0, 85.0 - errs[members])))
            if len(members) >= 3 and sc > best_score:
                best_score = sc
                best_cluster = members
        if best_cluster is None:
            return np.zeros(m_pts, dtype=np.float64)
        cl_c = tc_all[best_cluster]
        cl_v = tv_all[best_cluster]
        w_sum = cl_v.sum(axis=0)
        v_mask = (w_sum >= max(2.0, 0.4 * len(best_cluster))).astype(np.float32)
        if float(v_mask.mean()) < 0.35:
            return np.zeros(m_pts, dtype=np.float64)
        mean_c = np.where(w_sum > 0, (cl_c * cl_v).sum(axis=0) / np.maximum(w_sum, 1.0), 0.0)
        tmpls = [(mean_c, v_mask)]
    else:
        tmpls = valid_tmpls

    g_c, g_v = _sample(grid_t, p_grid)
    sims = np.zeros(m_pts, dtype=np.float64)
    max_err = 90.0
    for tc, tv in tmpls:
        both = g_v * tv[None, :]
        ov = both.sum(axis=1)
        min_ov = max(5.0, 0.50 * float(tv.sum()))
        err = np.where(
            ov >= min_ov,
            (np.abs(g_c - tc[None, :]) * both).sum(axis=1) / np.maximum(ov, 1.0),
            999.0,
        )
        sims = np.maximum(sims, np.maximum(0.0, (max_err - err) / max_err))

    p99 = float(np.percentile(sims, 99))
    bg = float(np.mean(sims))
    if p99 < 0.35 or (p99 / (bg + 0.005)) < 4.5:
        return np.zeros(m_pts, dtype=np.float64)

    import scipy.ndimage as ndi

    step_s = abs(float(grid_t[1] - grid_t[0]))
    return ndi.gaussian_filter1d(sims, sigma=max(1.0, 0.12 / max(1e-6, step_s)))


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
