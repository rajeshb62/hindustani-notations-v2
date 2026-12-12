#!/usr/bin/env python3
"""Independent zero-tap 3-modality (Rhythm + Pitch Roll + Phonetic Roll) Sam solver & auditor.

Uses three persistent rolls (never reading sam.json or sam_taps.json during solving):
  1. Rhythm roll   (data/<slug>/work/rhythm_roll.npz): 100 Hz bayan/dayan/resonance + 1 ms strokes
  2. Phonetic roll (data/<slug>/work/phonetic_roll.npz): 50 Hz MMS_FA character posteriors + utterances
  3. Pitch roll    (data/<slug>/performance.json): TorchFCPE f0 contour + calibrated swara notes

And optionally bandish.json (for spot_bol / sam_word) + corrections.json (to mask no_voice).

Pipeline per taal.json section:
  Stage 1: Joint 3-modality cycle period curve T(t) (rhythm AC + pitch & phonetic recurrence).
  Stage 2: Phase-arbitrary cycle chain across the section to handle smooth tempo drift.
  Stage 3: Zero-tap absolute Sam phase discovery via stacked 4-cue consensus:
           (a) Tabla Khali/Bhari bayan profile, (b) resonant Dhin/Dha + cadential contrast,
           (c) Pitch-roll mukhda consistency + swara resolution, (d) Sahitya / phonetic landing.
  Stage 4: Global free-endpoint 3-modality Viterbi DP + 1 ms stroke-or-pitch+sahitya snap.
  Stage 5: Independent audit comparing the zero-tap solution against existing sam.json (if any).

Usage:
    .venv/bin/python -m pipeline.audit_sam shuddh-kalyan-amit-mukherjee
    .venv/bin/python -m pipeline.audit_sam shuddh-kalyan-amit-mukherjee --no-bandish
    .venv/bin/python -m pipeline.audit_sam shuddh-kalyan-amit-mukherjee --write-json /tmp/audit.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig

from . import find_mukhda
from .phonetic_roll import (
    build_phonetic_mukhda_curve,
    clean_words,
    load_phonetic_roll,
    scan_section_for_phrase,
    spot_phrase_on_roll,
)
from .rhythm_roll import KIND_DHA_DHIN, load_rhythm_roll
from .run import DATA
from .track_sam import TAAL_BAYAN_PROFILE, _comb_matra_curve_feats


# --------------------------------------------------------------------------- helpers

def _load_no_voice(slug: str) -> list[tuple[float, float]]:
    p = DATA / slug / "corrections.json"
    if not p.is_file():
        return []
    try:
        cfg = json.loads(p.read_text())
        return [(float(r["start"]), float(r["end"])) for r in cfg.get("no_voice", [])]
    except Exception:
        return []


def _phonetic_norm(word: str) -> str:
    """Normalize common Hindustani Roman-transliteration spelling variants (e.g. aayi/ai, raam/ram)."""
    w = "".join(ch for ch in str(word or "").lower() if ch.isalpha())
    if not w:
        return ""
    for src, dst in (("sh", "s"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("y", "i")):
        w = w.replace(src, dst)
    # Collapse consecutive duplicate letters (aa -> a, nn -> n, ii -> i)
    out = [w[0]]
    for ch in w[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def _words_match(a: str, b: str) -> bool:
    """Return True if two Romanized bol tokens refer to the same word (avoiding false prefix matches like rajan/raja)."""
    na, nb = _phonetic_norm(a), _phonetic_norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    # Allow a single interior consonant substitution on longer words (e.g. gamayi vs gavaayi)
    if len(na) == len(nb) >= 5 and na[0] == nb[0]:
        diffs = sum(1 for x, y in zip(na, nb) if x != y)
        if diffs == 1:
            return True
    return False


def _find_sam_word_obj(words: list[dict], sam_word: str) -> dict | None:
    """Find the target sam_word inside a spotted phrase (right-to-left so final Sam wins on repeats)."""
    if not words:
        return None
    if not sam_word:
        return words[-1]
    for wobj in reversed(words):
        if _words_match(wobj.get("word", ""), sam_word):
            return wobj
    return None


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def _circ_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.1 or len(x) < 4:
        return np.asarray(x, dtype=np.float64)
    return ndi.gaussian_filter1d(np.asarray(x, dtype=np.float64), sigma=sigma, mode="wrap")


def _resample_3ch(
    b_flux: np.ndarray,
    d_flux: np.ndarray,
    b_z: np.ndarray,
    fps: float,
    t0: float,
    t1: float,
    bins: int,
) -> np.ndarray:
    n_tot = len(b_flux)
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(n_tot, int(round(t1 * fps)))
    if i1 - i0 < 4:
        return np.zeros((3, bins), dtype=np.float64)
    xs = np.linspace(0.0, 1.0, i1 - i0)
    grid = np.linspace(0.0, 1.0, bins)
    v = np.vstack([
        np.interp(grid, xs, b_flux[i0:i1]),
        np.interp(grid, xs, d_flux[i0:i1]),
        np.interp(grid, xs, b_z[i0:i1]),
    ])
    v -= v.mean(axis=1, keepdims=True)
    for c in range(3):
        v[c] /= float(np.linalg.norm(v[c])) + 1e-9
    return v


def _extract_local_sig(
    b_env: np.ndarray,
    d_env: np.ndarray,
    b_res: np.ndarray,
    fps: float,
    t: float,
    n_pre: int,
    n_post: int,
) -> np.ndarray:
    n_tot = len(b_env)
    c = int(round(t * fps))
    idx = np.clip(np.arange(c - n_pre, c + n_post + 1), 0, n_tot - 1)
    v = np.vstack([b_env[idx], d_env[idx], b_res[idx]]).astype(np.float64)
    v -= v.mean(axis=1, keepdims=True)
    for ch in range(3):
        v[ch] /= float(np.linalg.norm(v[ch])) + 1e-9
    return v


def _local_sig_corr(
    b_env: np.ndarray,
    d_env: np.ndarray,
    b_res: np.ndarray,
    tmpl: np.ndarray,
    n_pre: int,
) -> np.ndarray:
    win_l = tmpl.shape[1]
    n_tot = len(b_env)
    k0 = win_l - 1 - n_pre
    ones = np.ones(win_l, dtype=np.float64)
    out = np.zeros(n_tot, dtype=np.float64)
    for ch, (arr, w) in enumerate(((b_env, 0.9), (d_env, 0.8), (b_res, 1.2))):
        a = arr.astype(np.float64)
        t_ch = tmpl[ch]
        raw = sig.correlate(a, t_ch, mode="full")[k0 : k0 + n_tot]
        s1 = sig.correlate(a, ones, mode="full")[k0 : k0 + n_tot]
        s2 = sig.correlate(a * a, ones, mode="full")[k0 : k0 + n_tot]
        var = np.maximum(1e-6, s2 - (s1 * s1) / win_l)
        out += w * (raw / (np.sqrt(var) * (float(np.linalg.norm(t_ch)) + 1e-9)))
    return out / (0.9 + 0.8 + 1.2)


# --------------------------------------------------------------------------- Stage 1: Period curve

def estimate_joint_period_curve(
    rhythm: dict,
    pitch_grid: tuple[np.ndarray, np.ndarray],
    dt_p: float,
    section: dict,
    *,
    sah_hits: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate smooth cycle period T(t) from rhythm roll + pitch & phonetic recurrence."""
    fps = float(rhythm["fps"])
    dur = float(rhythm["dur"])
    start = float(section.get("start", 0.0))
    end = float(section["end"]) if section.get("end") is not None else dur
    matras = int(section.get("matras", 16))
    approx = section.get("cycle_s_approx") or [8.0, 6.0]
    p_lo, p_hi = min(approx), max(approx)
    is_slow = (0.5 * (p_lo + p_hi) / max(1, matras)) >= 0.78

    comb = (
        rhythm["bayan_flux"].astype(np.float64)
        + 0.7 * rhythm["dayan_flux"].astype(np.float64)
    )
    lag_lo = max(1.0, p_lo * (0.90 if is_slow else 0.88))
    lag_hi = p_hi * (1.14 if is_slow else 1.05)

    # 1. Rhythm-based period curve
    if not is_slow and matras >= 4:
        mlo = max(0.10, (p_lo / matras) * 0.88)
        mhi = min(0.95, (p_hi / matras) * 1.05)
        # Smooth slightly (~20 ms) before comb AC
        comb_s = ndi.gaussian_filter1d(comb, sigma=max(0.8, 0.015 * fps))
        c_ts, m_ps = _comb_matra_curve_feats(
            comb_s, fps, start, end, mlo, mhi, win=12.0, step=2.0
        )
        p_rhy = np.clip(m_ps * matras, lag_lo, lag_hi)
        # Mild median + triangular smooth
        if len(p_rhy) >= 3:
            k = min(5, len(p_rhy) if len(p_rhy) % 2 == 1 else len(p_rhy) - 1)
            p_rhy = ndi.median_filter(p_rhy, size=k, mode="nearest")
            p_rhy = np.convolve(np.pad(p_rhy, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        r_ts, r_ps = c_ts, p_rhy
    else:
        sig_v = ndi.gaussian_filter1d(
            rhythm["bayan_res"].astype(np.float64)
            + 0.6 * rhythm["dayan_flux"].astype(np.float64)
            + 0.4 * np.maximum(0.0, rhythm["bayan_z"].astype(np.float64)),
            sigma=max(1.0, 0.12 * fps),
        )
        win_s = max(40.0, min(250.0, lag_hi * 4.2))
        hop_s = max(15.0, win_s / 3.5)
        ts_l, ps_l, ws_l = [], [], []
        t = start
        while t < end - lag_hi * 1.5:
            w0 = int(round(t * fps))
            w1 = min(len(sig_v), int(round(min(end, t + win_s) * fps)))
            if w1 - w0 < int(lag_hi * 2.05 * fps):
                break
            seg = sig_v[w0:w1] - float(np.mean(sig_v[w0:w1]))
            spec = np.fft.rfft(seg, 2 * len(seg))
            ac = np.fft.irfft(spec * np.conj(spec))[: len(seg)]
            ac /= ac[0] + 1e-9
            i0, i1 = int(lag_lo * fps), min(len(ac) - 1, int(lag_hi * fps))
            if i1 <= i0:
                break
            bi = i0 + int(np.argmax(ac[i0:i1]))
            L = float(bi)
            if 0 < bi < len(ac) - 1:
                y0, y1, y2 = float(ac[bi - 1]), float(ac[bi]), float(ac[bi + 1])
                den = y0 - 2.0 * y1 + y2
                if den < -1e-9:
                    L += max(-0.5, min(0.5, 0.5 * (y0 - y2) / den))
            ts_l.append(0.5 * (t + min(end, t + win_s)))
            ps_l.append(L / fps)
            ws_l.append(max(0.02, float(ac[bi])))
            t += hop_s
        if len(ts_l) >= 3:
            r_ts = np.asarray(ts_l, dtype=np.float64)
            ps_arr = np.asarray(ps_l, dtype=np.float64)
            k = min(5, len(ps_arr) if len(ps_arr) % 2 == 1 else len(ps_arr) - 1)
            med = ndi.median_filter(ps_arr, size=k, mode="nearest") if k >= 3 else ps_arr
            deg = 2 if len(r_ts) >= 6 else 1
            coef = np.polyfit(r_ts, med, deg=deg, w=np.asarray(ws_l))
            r_ps = np.clip(np.polyval(coef, r_ts), lag_lo, lag_hi)
        elif ts_l:
            r_ts = np.asarray(ts_l, dtype=np.float64)
            r_ps = np.asarray(ps_l, dtype=np.float64)
        else:
            mid = 0.5 * (p_lo + p_hi)
            r_ts = np.array([start, end], dtype=np.float64)
            r_ps = np.array([mid, mid], dtype=np.float64)

    # 2. Independent vocal pitch-roll & sahitya recurrence intervals
    obs_t: list[float] = []
    obs_p: list[float] = []
    cents, voiced = pitch_grid
    win_m = 7.0 if is_slow else 2.4
    min_sep = max(3.2, 0.55 * p_lo)
    mk = find_mukhda.find_mukhda_matches(
        cents, voiced, dt_p, start, end, win_s=win_m, min_sep_s=min_sep
    )
    pitch_matches = mk["matches"] if mk else []
    for a, b in zip(pitch_matches, pitch_matches[1:]):
        mid = 0.5 * (a + b)
        p_exp = float(np.interp(mid, r_ts, r_ps))
        k_cyc = int(round((b - a) / max(1e-6, p_exp)))
        if 1 <= k_cyc <= 2:
            sub = (b - a) / k_cyc
            if 0.88 * p_exp <= sub <= 1.12 * p_exp and lag_lo <= sub <= lag_hi:
                obs_t.append(mid)
                obs_p.append(sub)

    if sah_hits and len(sah_hits) >= 4:
        ht = sorted(h["end"] for h in sah_hits)
        for a, b in zip(ht, ht[1:]):
            mid = 0.5 * (a + b)
            p_exp = float(np.interp(mid, r_ts, r_ps))
            k_cyc = int(round((b - a) / max(1e-6, p_exp)))
            if 1 <= k_cyc <= 2:
                sub = (b - a) / k_cyc
                if 0.88 * p_exp <= sub <= 1.12 * p_exp and lag_lo <= sub <= lag_hi:
                    obs_t.append(mid)
                    obs_p.append(sub)

    # In vilambit, vocal mukhda/sahitya intervals resolve local tempo acceleration much
    # more sharply than 200 s autocorrelation windows — fit a smooth joint curve when >= 5 obs exist.
    used_vocal_obs = False
    if is_slow and len(obs_t) >= 5:
        all_t = np.concatenate([r_ts, np.asarray(obs_t)])
        all_p = np.concatenate([r_ps, np.asarray(obs_p)])
        all_w = np.concatenate([np.full(len(r_ts), 0.7), np.full(len(obs_t), 1.3)])
        order = np.argsort(all_t)
        all_t, all_p, all_w = all_t[order], all_p[order], all_w[order]
        grid_t = np.linspace(start, end, max(12, int((end - start) / 45.0) + 1))
        bw = max(90.0, 2.5 * float(np.median(r_ps)))
        sm_p = np.empty_like(grid_t)
        for gi, gt in enumerate(grid_t):
            wts = all_w * np.exp(-0.5 * ((all_t - gt) / bw) ** 2)
            sm_p[gi] = float(np.sum(wts * all_p) / np.maximum(1e-9, np.sum(wts)))
        r_ts = grid_t
        r_ps = np.clip(sm_p, lag_lo, lag_hi)
        used_vocal_obs = True

    meta = {
        "is_slow": is_slow,
        "p_median": round(float(np.median(r_ps)), 2),
        "p_range": [round(float(np.min(r_ps)), 2), round(float(np.max(r_ps)), 2)],
        "pitch_matches": len(pitch_matches),
        "vocal_period_obs": len(obs_t),
        "used_vocal_period_blend": used_vocal_obs,
    }
    return r_ts, r_ps, meta


# --------------------------------------------------------------------------- Stage 2: Free-endpoint Viterbi DP

def _run_free_viterbi(
    grid_t: np.ndarray,
    p_grid: np.ndarray,
    node_raw: np.ndarray,
    *,
    lam_ac: float,
    lam_sm: float,
    max_drift: float,
) -> list[float]:
    """Global free-start / free-end Viterbi DP selecting an optimal cycle sequence across grid_t."""
    m_pts = len(grid_t)
    if m_pts < 4:
        return []
    grid_step = float(grid_t[1] - grid_t[0])
    node = node_raw - float(np.median(node_raw))

    dp = np.full(m_pts, -1e12, dtype=np.float64)
    back = np.full(m_pts, -1, dtype=np.int32)
    prev_dt = np.zeros(m_pts, dtype=np.float64)

    # Any grid point inside the first ~1.18 cycles can start the chain
    head_hi = min(m_pts - 1, max(1, int(round(1.18 * p_grid[0] / grid_step))))
    for k in range(head_hi + 1):
        dp[k] = node[k]
        prev_dt[k] = p_grid[k]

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
        if best_sc > dp[k]:
            bj = j0 + bi
            dp[k] = best_sc
            back[k] = bj
            prev_dt[k] = 0.60 * prev_dt[bj] + 0.40 * float(dts[bi])

    tail_lo = max(0, m_pts - 1 - int(round(1.18 * p_grid[-1] / grid_step)))
    valid_end = np.where(dp[tail_lo:] > -1e11)[0]
    if len(valid_end) == 0:
        reach = np.where(dp > -1e11)[0]
        if len(reach) == 0:
            return []
        end_k = int(reach[-1])
    else:
        end_k = int(tail_lo + valid_end[int(np.argmax(dp[tail_lo + valid_end]))])

    out: list[float] = []
    cur = end_k
    while cur >= 0:
        out.append(float(grid_t[cur]))
        cur = int(back[cur])
    out.reverse()
    return out


def _trim_silence_edges(rhythm: dict, ts: list[float], start: float, end: float) -> list[float]:
    """Drop leading/trailing cycles that sit in post-performance silence or pre-tabla alap."""
    if len(ts) < 3:
        return ts
    fps = float(rhythm["fps"])
    pe = rhythm["perc_energy"]
    s0 = max(0, int(round(start * fps)))
    s1 = min(len(pe), int(round(end * fps)))
    if s1 <= s0:
        return ts
    ref = float(np.percentile(pe[s0:s1], 75))
    if ref <= 1e-6:
        return ts
    out = list(ts)
    while len(out) >= 3:
        a, b = out[-2], out[-1]
        e0, e1 = max(0, int(round(a * fps))), min(len(pe), int(round(b * fps)))
        if e1 > e0 and float(np.mean(pe[e0:e1])) < 0.22 * ref:
            out.pop()
        else:
            break
    while len(out) >= 3:
        a, b = out[0], out[1]
        e0, e1 = max(0, int(round(a * fps))), min(len(pe), int(round(b * fps)))
        if e1 > e0 and float(np.mean(pe[e0:e1])) < 0.18 * ref:
            out.pop(0)
        else:
            break
    return out


# --------------------------------------------------------------------------- Stage 3: Zero-tap Phase Discovery

def _build_initial_cycle_chain(
    rhythm: dict,
    start: float,
    end: float,
    p_ts: np.ndarray,
    p_vals: np.ndarray,
    is_slow: bool,
) -> list[float]:
    """Track a phase-arbitrary cycle chain across [start, end] purely from rhythm periodicity."""
    fps = float(rhythm["fps"])
    dur = float(rhythm["dur"])
    p_ref = float(np.median(p_vals))
    n_tot = len(rhythm["bayan_flux"])

    # Pick a clean interior reference point (~20% into section) where tabla is active
    t_ref = start + min(0.22 * (end - start), 2.5 * p_ref)
    p_at_ref = float(np.interp(t_ref, p_ts, p_vals))
    if t_ref + p_at_ref > end:
        t_ref = start + 0.1 * (end - start)
        p_at_ref = float(np.interp(t_ref, p_ts, p_vals))

    dp_bins = 96 if is_slow else 64
    sig_b = min(5.0, max(1.0, (p_ref / dp_bins) * fps * 0.4))
    bf_sm = ndi.gaussian_filter1d(rhythm["bayan_flux"].astype(np.float64), sigma=sig_b)
    df_sm = ndi.gaussian_filter1d(rhythm["dayan_flux"].astype(np.float64), sigma=sig_b)
    bz_sm = ndi.gaussian_filter1d(rhythm["bayan_z"].astype(np.float64), sigma=min(10.0, sig_b * 2.0))

    t_cyc = _resample_3ch(bf_sm, df_sm, bz_sm, fps, t_ref, min(dur, t_ref + p_at_ref), bins=dp_bins)

    grid_step = 0.10 if is_slow else (0.04 if p_ref >= 7.0 else 0.025)
    grid_t = np.arange(start, end + 1e-6, grid_step, dtype=np.float64)
    p_grid = np.interp(grid_t, p_ts, p_vals)
    offsets = np.linspace(0.0, 1.0, dp_bins)[None, :]

    def _cyc_corr(tmpl: np.ndarray) -> np.ndarray:
        t_dep = grid_t[:, None] + p_grid[:, None] * offsets
        idx_dep = np.clip(np.round(t_dep * fps).astype(np.int32), 0, n_tot - 1)
        vd = grid_t + p_grid <= dur
        t_arr = grid_t[:, None] - p_grid[:, None] * (1.0 - offsets)
        idx_arr = np.clip(np.round(t_arr * fps).astype(np.int32), 0, n_tot - 1)
        va = grid_t - p_grid >= 0.0

        def _one(idx_m: np.ndarray) -> np.ndarray:
            acc = np.zeros(len(grid_t), dtype=np.float64)
            for ch, (arr, w) in enumerate(((bf_sm, 1.0), (df_sm, 0.8), (bz_sm, 0.9))):
                mat = arr[idx_m]
                mat = mat - mat.mean(axis=1, keepdims=True)
                nrm = np.linalg.norm(mat, axis=1) + 1e-9
                tc = tmpl[ch]
                acc += w * ((mat @ tc) / (nrm * (float(np.linalg.norm(tc)) + 1e-9)))
            return acc / 2.7

        return np.where(va & vd, 0.5 * (_one(idx_arr) + _one(idx_dep)), np.where(va, _one(idx_arr), _one(idx_dep)))

    # Two quick EM passes refine the arbitrary-phase template across the whole section
    chain: list[float] = []
    for _ in range(2):
        node = _cyc_corr(t_cyc)
        chain = _run_free_viterbi(
            grid_t, p_grid, node,
            lam_ac=14.0, lam_sm=80.0, max_drift=0.095,
        )
        chain = _trim_silence_edges(rhythm, chain, start, end)
        if len(chain) >= 3:
            vecs = [_resample_3ch(bf_sm, df_sm, bz_sm, fps, a, b, bins=dp_bins) for a, b in zip(chain, chain[1:])]
            t_cyc = np.mean(vecs, axis=0)
            for c in range(3):
                t_cyc[c] /= float(np.linalg.norm(t_cyc[c])) + 1e-9
    return chain


def discover_zero_tap_phase(
    rhythm: dict,
    phonetic: dict,
    pitch_grid: tuple[np.ndarray, np.ndarray],
    dt_p: float,
    chain: list[float],
    section: dict,
    *,
    sah_hits: list[dict] | None = None,
    sam_word: str = "",
) -> tuple[float, dict]:
    """Discover absolute Sam phase phi* in [0, 1) relative to `chain` using all 3 modalities."""
    if len(chain) < 2:
        return 0.0, {"reason": "too-few-cycles"}

    fps_r = float(rhythm["fps"])
    fps_p = float(phonetic["fps"])
    taal = str(section.get("taal", "teentaal")).lower()
    matras = int(section.get("matras", 16))
    dts = np.diff(chain)
    med_cyc = float(np.median(dts))
    matra_s = med_cyc / max(1, matras)
    is_slow = matra_s >= 0.78

    bins_per_matra = 10 if is_slow else 8
    M = matras * bins_per_matra
    phi_grid = np.linspace(0.0, 1.0, M, endpoint=False)
    n_cyc = len(chain) - 1

    # --- 1. Fold Rhythm Roll onto M phase bins ---
    n_r = len(rhythm["bayan_env"])
    b_env_f = np.zeros(M, dtype=np.float64)
    d_env_f = np.zeros(M, dtype=np.float64)
    b_res_f = np.zeros(M, dtype=np.float64)
    b_z_f = np.zeros(M, dtype=np.float64)
    dens_f = np.zeros(M, dtype=np.float64)
    dha_sc_f = np.zeros(M, dtype=np.float64)

    # Smooth continuous tracks slightly to bin width so small jitter aligns cleanly
    bin_s = med_cyc / M
    sig_r = max(0.8, 0.35 * bin_s * fps_r)
    be_s = ndi.gaussian_filter1d(rhythm["bayan_env"].astype(np.float64), sigma=sig_r)
    de_s = ndi.gaussian_filter1d(rhythm["dayan_env"].astype(np.float64), sigma=sig_r)
    br_s = ndi.gaussian_filter1d(rhythm["bayan_res"].astype(np.float64), sigma=sig_r)
    bz_s = ndi.gaussian_filter1d(rhythm["bayan_z"].astype(np.float64), sigma=max(1.5, 0.6 * bin_s * fps_r))
    dn_s = rhythm["stroke_density"].astype(np.float64)
    ds_s = ndi.gaussian_filter1d(rhythm["dha_score"].astype(np.float64), sigma=max(0.8, 0.30 * bin_s * fps_r))

    for a, b in zip(chain, chain[1:]):
        ts = a + (b - a) * phi_grid
        idx = np.clip(np.round(ts * fps_r).astype(int), 0, n_r - 1)
        b_env_f += be_s[idx]
        d_env_f += de_s[idx]
        b_res_f += br_s[idx]
        b_z_f += bz_s[idx]
        dens_f += dn_s[idx]
        dha_sc_f += ds_s[idx]
    b_env_f /= n_cyc
    d_env_f /= n_cyc
    b_res_f /= n_cyc
    b_z_f /= n_cyc
    dens_f /= n_cyc
    dha_sc_f /= n_cyc

    # (a) Tabla Khali/Bhari circular correlation (macro vibhag alignment)
    prof = TAAL_BAYAN_PROFILE.get(taal)
    if prof and len(prof) == matras:
        tmpl_kb = np.repeat(np.asarray(prof, dtype=np.float64), bins_per_matra)
        tmpl_kb -= tmpl_kb.mean()
        tmpl_kb /= float(np.linalg.norm(tmpl_kb)) + 1e-9
        bz_c = b_z_f - b_z_f.mean()
        bz_n = bz_c / (float(np.linalg.norm(bz_c)) + 1e-9)
        s_kb_raw = np.array([float(np.dot(np.roll(bz_n, -sh), tmpl_kb)) for sh in range(M)])
        # Slight circular smooth (~0.25 matra) so Khali/Bhari guides macro region cleanly
        s_kb = _zscore(_circ_smooth(s_kb_raw, sigma=0.20 * bins_per_matra))
        kb_strength = float(np.max(s_kb_raw) - np.median(s_kb_raw))
    else:
        s_kb_raw = np.zeros(M, dtype=np.float64)
        s_kb = np.zeros(M, dtype=np.float64)
        kb_strength = 0.0

    # (b) Tabla resonant Dhin/Dha + cadential contrast (micro stroke alignment)
    # In vilambit, a booming Sam Dhin has huge bayan_res + dayan_env AND is preceded by
    # pickup strokes (Tirakita) and followed by open decay space.
    # In fast/ati-drut, envelopes smear across 0.2s matras, so use onset-flux dha_score!
    if is_slow:
        dha_stack = (0.20 + d_env_f) * (0.20 + b_res_f)
        pre_n = max(1, int(round(0.45 * bins_per_matra)))
        post_n = max(1, int(round(0.45 * bins_per_matra)))
        cad_contrast = np.zeros(M, dtype=np.float64)
        for sh in range(M):
            pre_idx = (sh - np.arange(1, pre_n + 1)) % M
            post_idx = (sh + np.arange(max(1, int(round(0.12 * bins_per_matra))), post_n + 2)) % M
            cad_contrast[sh] = float(np.mean(dens_f[pre_idx]) - np.mean(dens_f[post_idx]))
        s_dha = _zscore(dha_stack) + 0.45 * _zscore(cad_contrast)
    else:
        dha_stack = dha_sc_f
        s_dha = _zscore(dha_stack)

    # --- 2. Fold Pitch Roll onto M phase bins ---
    cents, voiced = pitch_grid
    n_c = len(cents)
    c_mat = np.full((n_cyc, M), np.nan, dtype=np.float64)
    v_mat = np.zeros((n_cyc, M), dtype=np.float64)
    for k, (a, b) in enumerate(zip(chain, chain[1:])):
        ts = a + (b - a) * phi_grid
        idx = np.clip(np.round(ts / dt_p).astype(int), 0, n_c - 1)
        c_mat[k] = cents[idx]
        v_mat[k] = voiced[idx].astype(np.float64)

    # Melodic consistency: fraction of cycles near the median pitch at phase bin b
    cons_f = np.zeros(M, dtype=np.float64)
    med_c_f = np.full(M, np.nan, dtype=np.float64)
    for b in range(M):
        vals = c_mat[v_mat[:, b] > 0.5, b]
        if len(vals) >= max(2, int(0.20 * n_cyc)):
            mc = float(np.median(vals))
            med_c_f[b] = mc
            cons_f[b] = float(np.sum(np.abs(vals - mc) <= 65.0)) / n_cyc

    # Pitch resolution cue: mukhda moves melodically BEFORE Sam and arrives on a stable
    # resting swara AT Sam (and in vilambit, often followed by a breath pause / low voicing).
    v_rate = v_mat.mean(axis=0)
    # Approach-to-landing: consistent mukhda precedes b and lands cleanly at b
    pre_m = max(2, int(round((0.8 if is_slow else 1.8) * bins_per_matra)))
    post_m = max(1, int(round((0.45 if is_slow else 0.30) * bins_per_matra)))
    pitch_raw = np.zeros(M, dtype=np.float64)
    for b in range(M):
        pre_idx = (b - np.arange(1, pre_m + 1)) % M
        here_idx = (b + np.arange(0, post_m)) % M
        # High melodic consistency leading into and at b
        m_pre = float(np.mean(cons_f[pre_idx]))
        m_here = float(np.mean(cons_f[here_idx]))
        # Stability at landing (low pitch slope across here_idx)
        hc = med_c_f[here_idx]
        valid_hc = hc[~np.isnan(hc)]
        if len(valid_hc) >= 2:
            stab = math.exp(-float(np.std(valid_hc)) / 90.0)
        else:
            stab = 0.0
        # Tonic/vadi resting bonus (Sa/Pa within 65 cents)
        tonic_b = 0.0
        if not np.isnan(med_c_f[b]):
            mod12 = abs(((med_c_f[b] + 600.0) % 1200.0) - 600.0)
            if mod12 <= 65.0:
                tonic_b = 0.35
            elif abs(((med_c_f[b] - 700.0 + 600.0) % 1200.0) - 600.0) <= 65.0:
                tonic_b = 0.15
        # Post-Sam breath/drop bonus in vilambit (singer rests after mukhda resolution)
        drop_b = 0.0
        if is_slow:
            far_post = (b + np.arange(max(2, post_m), max(3, int(round(1.1 * bins_per_matra))))) % M
            drop_b = 0.55 * max(0.0, float(np.mean(v_rate[pre_idx]) - np.mean(v_rate[far_post])))
        pitch_raw[b] = 0.6 * m_pre + 1.0 * m_here + 0.5 * stab * m_here + tonic_b * m_here + drop_b

    pitch_lift = float(np.max(cons_f) - np.median(cons_f))
    s_pitch = _zscore(_circ_smooth(pitch_raw, sigma=max(0.8, 0.12 * bins_per_matra))) if pitch_lift >= 0.10 else np.zeros(M)

    # --- 3. Fold Sahitya / Phonetic Roll onto M phase bins ---
    s_sah = np.zeros(M, dtype=np.float64)
    sah_mode = "none"
    sah_phase_med: float | None = None
    sah_conc = 0.0

    # (Mode A) Explicit blind phrase hits from bandish.json spot_bol (if provided & consistent)
    if sah_hits and len(sah_hits) >= 3:
        phis = []
        for h in sah_hits:
            # Find target word (sam_word or final word of spot_bol)
            target = _find_sam_word_obj(h["words"], sam_word)
            if target is None:
                continue
            # Use accented syllable position: for multi-syllable words like ka-RO / ta-NOM
            # the vowel peak is typically near the middle-to-end of the word (60% of span),
            # while for DE-re it's near the start — use a broad span across [start, end]!
            if target["start"] is None or target["end"] is None:
                continue
            t_mid = 0.5 * (target["start"] + target["end"])
            # Map t_mid into cycle phase of `chain`
            ci = int(np.searchsorted(chain, t_mid)) - 1
            if 0 <= ci < n_cyc:
                cyc_len = chain[ci + 1] - chain[ci]
                if cyc_len > 0.5:
                    p_st = (target["start"] - chain[ci]) / cyc_len
                    p_en = (target["end"] - chain[ci]) / cyc_len
                    phis.append((p_st % 1.0, p_en % 1.0, ((t_mid - chain[ci]) / cyc_len) % 1.0))
        if len(phis) >= 3:
            ang = np.array([2.0 * math.pi * p[2] for p in phis])
            sah_conc = float(math.hypot(float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang)))))
            if sah_conc >= 0.65:
                # Accumulate circular soft kernel over each hit's [start, end] span
                sah_raw = np.zeros(M, dtype=np.float64)
                sig_p = max(0.010, 0.16 / matras) if is_slow else max(0.015, 0.25 / matras)
                for p_st, p_en, p_md in phis:
                    # Distance from phi_grid to interval [p_st, p_en] on circle
                    for b in range(M):
                        d_md = abs(((phi_grid[b] - p_md + 0.5) % 1.0) - 0.5)
                        d_st = abs(((phi_grid[b] - p_st + 0.5) % 1.0) - 0.5)
                        d_en = abs(((phi_grid[b] - p_en + 0.5) % 1.0) - 0.5)
                        d = min(d_md, d_st, d_en)
                        sah_raw[b] += math.exp(-0.5 * (d / sig_p) ** 2)
                if is_slow:
                    # In slow vilambit a word spans ~0.15 matras: preserve its sharp Gaussian peak
                    # instead of flattening it into a wide tanh tabletop.
                    s_max = float(np.max(sah_raw))
                    s_sah = (sah_raw / s_max) * 2.0 - 1.0 if s_max > 1e-9 else np.zeros(M, dtype=np.float64)
                else:
                    s_sah = _zscore(sah_raw)
                sah_mode = "bandish_spot"
                sah_phase_med = float((math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang)))) / (2.0 * math.pi)) % 1.0)

    # (Mode B) Lyric-free phonetic consistency fallback (always available!)
    if sah_mode == "none":
        lp = phonetic["log_probs"]
        # Gate by active speech (1 - P(blank)) so silent/breath pauses after Sam
        # contribute 0 instead of L2-normalizing uniform background noise to +1.0!
        p_nonblank = 1.0 - np.exp(np.clip(lp[:, 0].astype(np.float32), -10.0, 0.0))
        act_gate = np.clip((p_nonblank - 0.12) / 0.35, 0.0, 1.0).astype(np.float32)
        if "speech_act" in phonetic:
            sa = phonetic["speech_act"].astype(np.float32)
            act_gate = act_gate * np.clip((sa - 0.10) / 0.25, 0.0, 1.0)
        probs = np.exp(np.clip(lp[:, 1:].astype(np.float32), -10.0, 0.0))
        probs_s = ndi.gaussian_filter1d(probs * act_gate[:, None], sigma=max(1.0, 0.10 * fps_p), axis=0)
        act_s = ndi.gaussian_filter1d(act_gate, sigma=max(1.0, 0.10 * fps_p))
        n_ph = probs_s.shape[0]
        ph_stack = np.zeros((n_cyc, M, probs_s.shape[1]), dtype=np.float32)
        act_stack = np.zeros((n_cyc, M), dtype=np.float32)
        for k, (a, b) in enumerate(zip(chain, chain[1:])):
            ts = a + (b - a) * phi_grid
            idx = np.clip(np.round(ts * fps_p).astype(int), 0, n_ph - 1)
            ph_stack[k] = probs_s[idx]
            act_stack[k] = act_s[idx]
        # Pairwise agreement across cycles weighted by active speech (silence -> 0 vector)
        norms = np.linalg.norm(ph_stack, axis=2, keepdims=True)
        ph_norm = np.where(norms > 1e-4, ph_stack / (norms + 1e-6), 0.0) * act_stack[:, :, None]
        mean_vec = ph_norm.mean(axis=0)  # (M, 27)
        ph_cons = np.linalg.norm(mean_vec, axis=1)  # high ONLY where same active phoneme repeats every cycle
        if float(np.max(ph_cons) - np.median(ph_cons)) >= 0.06:
            s_sah = _zscore(_circ_smooth(ph_cons, sigma=0.25 * bins_per_matra))
            sah_mode = "blind_phonetic"

    # --- 4. Combine all 4 cues with laya-aware weights ---
    # Bound spiky cues with tanh(z / 2) so a single narrow Dha spike (z = +5) cannot
    # overpower a strong Khali/Bhari vibhag alignment (e.g. KB 0.73 vs 0.11).
    # Keep bandish_spot s_sah already scaled to [-1, +1] so its Gaussian peak stays sharp.
    s_dha_b = np.tanh(s_dha / 2.0)
    s_pitch_b = np.tanh(s_pitch / 2.0)
    s_sah_b = s_sah if (sah_mode == "bandish_spot" and is_slow) else np.tanh(s_sah / 2.0)

    kb_max_val = float(np.max(s_kb_raw)) if kb_strength > 0 else 0.0
    is_deep_vilambit = is_slow and (matra_s >= 1.5 or kb_max_val < 0.72)
    if kb_strength >= 0.12:
        kb_sm = _circ_smooth(s_kb_raw, sigma=0.18 * bins_per_matra)
        # Keep raw correlation scale normalized to [.., +1] so strong KB (0.70+) firmly
        # anchors the macro vibhag while still allowing +-0.5..1 matra micro refinement.
        kb_norm = kb_sm / max(0.25, float(np.max(kb_sm)))
        if is_deep_vilambit:
            # In deep vilambit (matra >= 1.5 s), Khali/Bhari forms a broad +-1 matra plateau;
            # keep KB strong enough to anchor the macro region without drowning out sharp
            # vocal sahitya & swara resolution landings.
            w_kb = 1.40
        else:
            w_kb = 2.15 if kb_max_val >= 0.45 else 1.45
    else:
        kb_norm = np.zeros(M, dtype=np.float64)
        w_kb = 0.0

    if is_deep_vilambit:
        w_dha = 0.95
        w_pitch = 1.20 if pitch_lift >= 0.10 else 0.0
        if sah_mode == "bandish_spot":
            # Scale smoothly from 1.25 (conc=0.65) up to 2.60 (conc=1.0)
            w_sah = 1.25 + 1.35 * max(0.0, min(1.0, (sah_conc - 0.65) / 0.35))
        elif sah_mode == "blind_phonetic":
            w_sah = 0.45
        else:
            w_sah = 0.0
    else:
        w_dha = 1.15
        # In fast/madhya (and crisp madhya-vilambit with KB >= 0.72), pitch consistency is broad
        # (+-1..2 matras sustained rest); keep it lighter when KB is sharp so it doesn't shove
        # a 0.75+ KB peak off by 1 matra.
        w_pitch = (0.45 if kb_max_val >= 0.55 else 0.75) if pitch_lift >= 0.10 else 0.0
        if sah_mode == "bandish_spot":
            w_sah = 0.90 if sah_conc >= 0.80 else 0.65
        elif sah_mode == "blind_phonetic":
            w_sah = 0.40
        else:
            w_sah = 0.0

    total = w_kb * kb_norm + w_dha * s_dha_b + w_pitch * s_pitch_b + w_sah * s_sah_b
    best_b = int(np.argmax(total))
    phi_star = float(phi_grid[best_b])

    # Report per-modality peak offsets relative to phi_star (in seconds) for transparency!
    def _peak_off_s(arr: np.ndarray) -> float:
        pb = int(np.argmax(arr))
        dp = ((phi_grid[pb] - phi_star + 0.5) % 1.0) - 0.5
        return round(float(dp * med_cyc), 3)

    sah_off_s = None
    if sah_phase_med is not None:
        dp = ((sah_phase_med - phi_star + 0.5) % 1.0) - 0.5
        sah_off_s = round(float(dp * med_cyc), 3)

    diag = {
        "phi_star": round(phi_star, 4),
        "kb_at_star": round(float(s_kb_raw[best_b]), 3),
        "kb_max": round(float(np.max(s_kb_raw)), 3),
        "kb_peak_off_s": _peak_off_s(s_kb_raw) if kb_strength > 0 else None,
        "dha_peak_off_s": _peak_off_s(dha_stack),
        "pitch_peak_off_s": _peak_off_s(pitch_raw) if pitch_lift >= 0.10 else None,
        "pitch_lift": round(pitch_lift, 3),
        "sah_mode": sah_mode,
        "sah_conc": round(sah_conc, 3),
        "sah_word_off_s": sah_off_s,
    }
    return phi_star, diag


# --------------------------------------------------------------------------- Stage 4: Joint 3-Modality DP + 1ms Snap

def _snap_to_rhythm_stroke(
    rhythm: dict,
    t_pred: float,
    t_prev: float | None,
    t_next: float | None,
    *,
    matra_s: float,
    is_slow: bool,
) -> tuple[float, str, float]:
    """Snap a DP Sam onto its exact 1 ms Dha stroke if one agrees, else keep DP time (soft tabla)."""
    st_t = rhythm["stroke_t"]
    st_dha = rhythm["stroke_dha"]
    if len(st_t) == 0:
        return round(t_pred, 3), "3mod-dp", 0.0

    win = min(0.55, 0.25 * matra_s) if is_slow else min(0.16, 0.48 * matra_s)
    lo_i = int(np.searchsorted(st_t, t_pred - win))
    hi_i = int(np.searchsorted(st_t, t_pred + win))
    if hi_i <= lo_i:
        return round(t_pred, 3), "3mod-pitch+sah", 0.0

    c_t = st_t[lo_i:hi_i]
    c_dha = st_dha[lo_i:hi_i]
    mid = 0.5 * (t_prev + t_next) if (t_prev is not None and t_next is not None) else t_pred
    sig_dp = max(0.05, 0.45 * win)
    sig_mid = max(0.08, 0.025 * (t_next - t_prev)) if (t_prev is not None and t_next is not None) else sig_dp

    scores = (
        c_dha
        * np.exp(-0.5 * ((c_t - t_pred) / sig_dp) ** 2)
        * (0.5 + 0.5 * np.exp(-0.5 * ((c_t - mid) / sig_mid) ** 2))
    )
    bi = int(np.argmax(scores))
    best_t = float(c_t[bi])
    best_dha = float(c_dha[bi])

    # Crucial soft-tabla guard (e.g. Shuddh Kalyan vilambit #21):
    # If the strongest nearby stroke is weak AND sits far from the pitch+sahitya DP position,
    # keep the DP time instead of jumping to a stray filler stroke!
    if best_dha < 1.2 and abs(best_t - t_pred) > (0.18 if is_slow else 0.06):
        return round(t_pred, 3), "3mod-pitch+sah", round(best_dha, 2)
    return round(best_t, 3), "3mod-onset", round(best_dha, 2)


def track_section_zero_tap(
    rhythm: dict,
    phonetic: dict,
    pitch_grid: tuple[np.ndarray, np.ndarray],
    dt_p: float,
    section: dict,
    *,
    bandish_sec: dict | None = None,
    no_voice: list[tuple[float, float]] | None = None,
    sibling_sams: list[float] | None = None,
) -> dict:
    """Zero-tap 3-modality Sam tracker for one taal.json section."""
    fps = float(rhythm["fps"])
    dur = float(rhythm["dur"])
    start = float(section.get("start", 0.0))
    end = float(section["end"]) if section.get("end") is not None else dur
    taal = str(section.get("taal", "teentaal"))
    matras = int(section.get("matras", 16))
    approx = section.get("cycle_s_approx") or [8.0, 6.0]
    p_lo, p_hi = min(approx), max(approx)
    is_slow = (0.5 * (p_lo + p_hi) / max(1, matras)) >= 0.78

    # Optional blind sahitya phrase scan on the cached phonetic roll (zero dependency on sam.json!)
    sah_hits: list[dict] = []
    sam_word = ""
    spot_words: list[str] = []
    if bandish_sec is not None and bandish_sec.get("kind") != "tarana":
        spot_text = bandish_sec.get("spot_bol") or bandish_sec.get("mukhda") or ""
        spot_words = clean_words(spot_text)
        sam_word = str(bandish_sec.get("sam_word") or "").lower()
        # If spot_bol omitted sam_word (e.g. "begun gun" for "Begun gun gaayiye", or
        # "rajan ke tum" for "Raajan ke tum raaja"), append sam_word when it appears in
        # mukhda so sahitya aligns onto Sam, not the pickup. Use phonetic normalization so
        # spelling variants like ai/aayi, ram/raam, jani/jaani are NOT duplicated.
        if sam_word and spot_words:
            sam_toks = clean_words(sam_word)
            if sam_toks and not any(_words_match(w, sam_toks[0]) for w in spot_words):
                mukh_toks = clean_words(bandish_sec.get("mukhda") or "")
                if any(_words_match(t, sam_toks[0]) for t in mukh_toks):
                    spot_words = spot_words + [sam_toks[0]]
        if spot_words:
            sah_hits = scan_section_for_phrase(
                phonetic,
                start,
                end,
                spot_words,
                win_s=7.0 if is_slow else 3.4,
                hop_s=2.5 if is_slow else 1.1,
                min_score=0.30 if is_slow else 0.28,
                min_sep_s=max(2.5, 0.55 * p_lo),
                no_voice=no_voice,
            )

    # Stage 1: Joint 3-modality cycle period curve T(t)
    p_ts, p_vals, period_meta = estimate_joint_period_curve(
        rhythm, pitch_grid, dt_p, section, sah_hits=sah_hits
    )
    p_ref = float(np.median(p_vals))
    matra_ref = p_ref / max(1, matras)

    # Stage 2 & 3: Phase discovery — if this is a very short/spliced section (< 4 cycles)
    # and we have a longer sibling section in the same taal/laya/bandish, transfer the
    # sibling's 3-modality templates directly instead of guessing phase from 1-2 cycles.
    use_sibling = bool(sibling_sams and len(sibling_sams) >= 4 and (end - start) < 3.6 * p_ref)
    if use_sibling:
        arb_chain = []
        phi_star = 0.0
        phase_diag = {"mode": "sibling-transfer", "sibling_count": len(sibling_sams)}
        init_sams = list(sibling_sams)
    else:
        arb_chain = _build_initial_cycle_chain(rhythm, start, end, p_ts, p_vals, is_slow)
        phi_star, phase_diag = discover_zero_tap_phase(
            rhythm, phonetic, pitch_grid, dt_p, arb_chain, section,
            sah_hits=sah_hits, sam_word=sam_word,
        )

        # Shift the arbitrary chain onto phi_star to seed consensus 3-modality templates
        init_sams = []
        for a, b in zip(arb_chain, arb_chain[1:]):
            t_s = a + phi_star * (b - a)
            if start - 0.5 <= t_s <= end + 0.5:
                init_sams.append(t_s)
        # Also check one step before first / after last if inside [start, end]
        if init_sams:
            p0 = float(np.interp(init_sams[0], p_ts, p_vals))
            if init_sams[0] - p0 >= start - 0.5:
                init_sams.insert(0, init_sams[0] - p0)
            p1 = float(np.interp(init_sams[-1], p_ts, p_vals))
            if init_sams[-1] + p1 <= end + 0.5:
                init_sams.append(init_sams[-1] + p1)

    # Stage 4: Joint 3-modality global free-endpoint Viterbi DP (2 EM passes)
    n_tot = len(rhythm["bayan_flux"])
    dp_bins = 96 if is_slow else 64
    sig_b = min(5.0, max(1.0, (p_ref / dp_bins) * fps * 0.4))
    bf_sm = ndi.gaussian_filter1d(rhythm["bayan_flux"].astype(np.float64), sigma=sig_b)
    df_sm = ndi.gaussian_filter1d(rhythm["dayan_flux"].astype(np.float64), sigma=sig_b)
    bz_sm = ndi.gaussian_filter1d(rhythm["bayan_z"].astype(np.float64), sigma=min(10.0, sig_b * 2.0))

    be_loc = ndi.gaussian_filter1d(rhythm["bayan_env"].astype(np.float64), sigma=max(1.0, 0.02 * fps))
    de_loc = ndi.gaussian_filter1d(rhythm["dayan_env"].astype(np.float64), sigma=max(1.0, 0.02 * fps))
    br_loc = ndi.gaussian_filter1d(rhythm["bayan_res"].astype(np.float64), sigma=max(1.0, 0.025 * fps))
    dha_max = ndi.maximum_filter1d(rhythm["dha_score"].astype(np.float64), size=5)
    comb_sm = np.tanh(
        ndi.gaussian_filter1d(
            rhythm["bayan_flux"].astype(np.float64) + 0.7 * rhythm["dayan_flux"].astype(np.float64),
            sigma=max(1.0, 0.018 * fps),
        ) / 2.2
    )

    w_pre = min(4.0, 0.35 * p_ref)
    w_post = min(1.5, 0.15 * p_ref)
    n_pre = max(3, int(round(w_pre * fps)))
    n_post = max(3, int(round(w_post * fps)))

    prof = TAAL_BAYAN_PROFILE.get(taal.lower())
    if prof and len(prof) == matras:
        kb_vec: np.ndarray | None = np.interp(np.linspace(0, 1, dp_bins), np.linspace(0, 1, len(prof)), prof)
        kb_vec = kb_vec - kb_vec.mean()
        kb_vec = kb_vec / (float(np.linalg.norm(kb_vec)) + 1e-9)
    else:
        kb_vec = None

    grid_step = 0.08 if is_slow else (0.04 if p_ref >= 8.0 else 0.02)
    grid_t = np.arange(start, end + 1e-6, grid_step, dtype=np.float64)
    m_pts = len(grid_t)
    g_idx = np.clip(np.round(grid_t * fps).astype(np.int32), 0, n_tot - 1)
    dha_n = np.tanh(dha_max[g_idx] / 2.5)
    offsets = np.linspace(0.0, 1.0, dp_bins)[None, :]
    cents, voiced = pitch_grid

    # Check if bandish sam_word hits agree closely with phi_star -> soft sahitya magnet
    sah_magnet = np.zeros(m_pts, dtype=np.float64)
    if (
        sah_hits
        and phase_diag.get("sah_mode") == "bandish_spot"
        and phase_diag.get("sah_word_off_s") is not None
        and abs(float(phase_diag["sah_word_off_s"])) <= (0.80 if is_slow else 0.35)
    ):
        off_w = float(phase_diag["sah_word_off_s"])
        mag_ts = []
        for h in sah_hits:
            target = _find_sam_word_obj(h["words"], sam_word)
            if target is not None and target["start"] is not None and target["end"] is not None:
                mag_ts.append(0.5 * (target["start"] + target["end"]) - off_w)
        if mag_ts:
            m_arr = np.asarray(mag_ts, dtype=np.float64)
            sig_m = min(0.35, max(0.08, 0.015 * p_ref))
            dists = np.min(np.abs(grid_t[:, None] - m_arr[None, :]), axis=1)
            sah_magnet = np.exp(-0.5 * (dists / sig_m) ** 2)

    cur_sams = list(init_sams)
    p_cur_ts, p_cur_vals = p_ts, p_vals
    last_score_grid = np.zeros(m_pts, dtype=np.float64)

    def _run_em_pass(seed_sams: list[float], p_t: np.ndarray, p_v: np.ndarray, s_mag: np.ndarray) -> tuple[list[float], np.ndarray]:
        p_grid = np.interp(grid_t, p_t, p_v)

        # Build cycle & local templates from current sams
        c_vecs = [_resample_3ch(bf_sm, df_sm, bz_sm, fps, a, b, bins=dp_bins) for a, b in zip(seed_sams, seed_sams[1:])]
        t_cyc = np.mean(c_vecs, axis=0)
        for c in range(3):
            t_cyc[c] /= float(np.linalg.norm(t_cyc[c])) + 1e-9

        l_vecs = [_extract_local_sig(be_loc, de_loc, br_loc, fps, s, n_pre, n_post) for s in seed_sams]
        t_loc = np.mean(l_vecs, axis=0)
        for c in range(3):
            t_loc[c] /= float(np.linalg.norm(t_loc[c])) + 1e-9

        # Cycle 3-ch correlation (with +-2.5% tempo slack)
        def _corr_at(pv: np.ndarray):
            t_arr = grid_t[:, None] - pv[:, None] * (1.0 - offsets)
            idx_a = np.clip(np.round(t_arr * fps).astype(np.int32), 0, n_tot - 1)
            va = grid_t - pv >= 0.0
            t_dep = grid_t[:, None] + pv[:, None] * offsets
            idx_d = np.clip(np.round(t_dep * fps).astype(np.int32), 0, n_tot - 1)
            vd = grid_t + pv <= dur

            def _one(idx_m: np.ndarray) -> np.ndarray:
                acc = np.zeros(m_pts, dtype=np.float64)
                for ch, (arr, w) in enumerate(((bf_sm, 1.0), (df_sm, 0.8), (bz_sm, 0.85))):
                    mat = arr[idx_m]
                    mat = mat - mat.mean(axis=1, keepdims=True)
                    nrm = np.linalg.norm(mat, axis=1) + 1e-9
                    tc = t_cyc[ch]
                    acc += w * ((mat @ tc) / (nrm * (float(np.linalg.norm(tc)) + 1e-9)))
                return acc / 2.65

            return np.where(va & vd, 0.5 * (_one(idx_a) + _one(idx_d)), np.where(va, _one(idx_a), _one(idx_d))), idx_a, idx_d, va, vd

        c0, idx_a, idx_d, va, vd = _corr_at(p_grid)
        c_lo, *_ = _corr_at(p_grid * 0.975)
        c_hi, *_ = _corr_at(p_grid * 1.025)
        cyc_n = np.maximum(c0, np.maximum(c_lo, c_hi))

        if kb_vec is not None:
            def _c_kb(idx_m: np.ndarray) -> np.ndarray:
                mat = bz_sm[idx_m]
                mat = mat - mat.mean(axis=1, keepdims=True)
                return (mat @ kb_vec) / (np.linalg.norm(mat, axis=1) + 1e-9)
            kb_n = np.where(va & vd, 0.5 * (_c_kb(idx_a) + _c_kb(idx_d)), np.where(va, _c_kb(idx_a), _c_kb(idx_d)))
        else:
            kb_n = np.zeros(m_pts, dtype=np.float64)

        loc_n = _local_sig_corr(be_loc, de_loc, br_loc, t_loc, n_pre)[g_idx]

        if not is_slow and matra_ref <= 1.2:
            m_on = (np.arange(matras) / matras)[None, :]
            m_off = ((np.arange(matras) + 0.5) / matras)[None, :]
            io_a = np.clip(np.round((grid_t[:, None] - p_grid[:, None] * (1.0 - m_on)) * fps).astype(np.int32), 0, n_tot - 1)
            if_a = np.clip(np.round((grid_t[:, None] - p_grid[:, None] * (1.0 - m_off)) * fps).astype(np.int32), 0, n_tot - 1)
            mg_n = comb_sm[io_a].mean(axis=1) - comb_sm[if_a].mean(axis=1)
        else:
            mg_n = np.zeros(m_pts, dtype=np.float64)

        # Pitch-roll mukhda curve
        muk_n = find_mukhda.build_vocal_mukhda_curve(
            cents, voiced, dt_p, grid_t, p_grid, seed_sams, p_ref, is_slow
        )

        # Phonetic-roll mukhda curve (lyric-free!)
        ph_n = build_phonetic_mukhda_curve(
            phonetic, grid_t, p_grid, seed_sams, p_ref, is_slow, no_voice=no_voice
        )

        if is_slow:
            raw = (
                1.55 * cyc_n
                + 1.25 * loc_n
                + 0.45 * dha_n
                + 0.35 * kb_n
                + 1.65 * muk_n
                + 1.15 * ph_n
                + 1.10 * s_mag
            )
            # In vilambit, keep quadratic smoothness strong so neighbors stay locked while
            # widening max_drift slightly for genuine ~13% sthayi->antara transitions.
            lam_ac, lam_sm, max_drift = (12.0, 75.0, 0.085) if use_sibling else (8.0, 55.0, 0.145)
        else:
            raw = (
                1.35 * cyc_n
                + 0.90 * loc_n
                + 0.85 * dha_n
                + 0.35 * kb_n
                + 0.65 * mg_n
                + 1.45 * muk_n
                + 0.95 * ph_n
                + 0.90 * s_mag
            )
            lam_ac, lam_sm, max_drift = 10.0, 65.0, 0.115

        solved = _run_free_viterbi(grid_t, p_grid, raw, lam_ac=lam_ac, lam_sm=lam_sm, max_drift=max_drift)
        solved = _trim_silence_edges(rhythm, solved, start, end)
        return solved, raw

    n_em = 1 if use_sibling else 2
    for em_pass in range(n_em):
        if len(cur_sams) < 2:
            break
        solved, last_score_grid = _run_em_pass(cur_sams, p_cur_ts, p_cur_vals, sah_magnet)
        if len(solved) >= 2:
            cur_sams = solved
            if em_pass == 0 and len(solved) >= 5:
                c_mids = 0.5 * (np.asarray(solved[:-1]) + np.asarray(solved[1:]))
                c_dts = np.diff(solved)
                k_f = min(5, len(c_dts) if len(c_dts) % 2 == 1 else len(c_dts) - 1)
                p_cur_ts = c_mids
                p_cur_vals = ndi.median_filter(c_dts, size=k_f, mode="nearest") if k_f >= 3 else c_dts

    # Coarse-to-fine vilambit sahitya refinement: if global blind phrase scan was swamped by
    # taans/antara across a 50-70 s cycle (sah_mode != bandish_spot), spot the mukhda strictly
    # inside the coarse +-1 matra Sam window of the drift-free DP chain and refine micro phase.
    if (
        is_slow
        and matra_ref >= 1.5
        and not use_sibling
        and spot_words
        and phase_diag.get("sah_mode") != "bandish_spot"
        and len(cur_sams) >= 6
    ):
        loc_min_sc = max(0.15, min(0.25, float((bandish_sec or {}).get("min_score", 0.25))))
        w_loc_post = min(4.2, 0.85 * matra_ref)
        loc_offs: list[tuple[float, float, float, float]] = []
        for t_s in cur_sams:
            res_sp = spot_phrase_on_roll(phonetic, t_s - 6.5, t_s + w_loc_post, spot_words)
            if res_sp is None or res_sp["mean_score"] < loc_min_sc:
                continue
            if len(spot_words) >= 3 and (res_sp["end"] - res_sp["start"]) < 1.5:
                continue
            tgt = _find_sam_word_obj(res_sp["words"], sam_word)
            if tgt is not None and tgt["start"] is not None and tgt["end"] is not None:
                t_mid = 0.5 * (tgt["start"] + tgt["end"])
                loc_offs.append((tgt["start"] - t_s, tgt["end"] - t_s, t_mid - t_s, t_mid))
        if len(loc_offs) >= 6:
            st_arr = np.array([x[0] for x in loc_offs], dtype=np.float64)
            en_arr = np.array([x[1] for x in loc_offs], dtype=np.float64)
            md_arr = np.array([x[2] for x in loc_offs], dtype=np.float64)
            med_st = float(np.median(st_arr))
            med_en = float(np.median(en_arr))
            med_md = float(np.median(md_arr))
            mad_md = float(np.median(np.abs(md_arr - med_md)))
            same_side = float(np.mean(np.sign(md_arr) == np.sign(med_md))) if abs(med_md) > 1e-6 else 0.0
            if (
                mad_md <= 0.30 * matra_ref
                and same_side >= 0.70
                and 0.65 <= abs(med_md) <= 0.85 * matra_ref
                and (med_st > 0.25 or med_en < -0.25)
            ):
                # Refine shift with the consistent same-side inliers (avoiding outlier pull)
                inlier_mask = np.abs(md_arr - med_md) <= max(1.0, 2.5 * mad_md)
                shift_s = float(np.median(md_arr[inlier_mask])) if np.any(inlier_mask) else med_md
                shifted = [t_s + shift_s for t_s in cur_sams if start - 0.5 <= t_s + shift_s <= end + 0.5]
                if len(shifted) >= 4:
                    m_arr = np.array([x[3] for x, keep in zip(loc_offs, inlier_mask) if keep], dtype=np.float64)
                    sig_m = min(0.60, max(0.20, 0.015 * p_ref))
                    dists = np.min(np.abs(grid_t[:, None] - m_arr[None, :]), axis=1)
                    loc_mag = 0.45 * np.exp(-0.5 * (dists / sig_m) ** 2)
                    solved_ref, last_score_grid = _run_em_pass(shifted, p_cur_ts, p_cur_vals, loc_mag)
                    if len(solved_ref) >= 4:
                        cur_sams = solved_ref
                        sah_magnet = loc_mag
                        phase_diag["post_dp_sah_shift_s"] = round(shift_s, 3)
                        phase_diag["post_dp_sah_hits"] = int(np.sum(inlier_mask))

    # Optional explicit antara-aware refinement (zero taps): when bandish.json provides
    # `antara_spot_bol` (+ `antara_sam_word`), spot the antara Sam phrase around candidate
    # cycles, self-calibrate whether Sam lands at word start/mid/end, and re-run 1 DP pass.
    ant_bol = str((bandish_sec or {}).get("antara_spot_bol") or "").strip()
    ant_words = clean_words(ant_bol) if ant_bol else []
    ant_sam_word = str((bandish_sec or {}).get("antara_sam_word") or "").lower()
    ant_start_hint = (bandish_sec or {}).get("antara_start")
    if ant_words and not use_sibling and len(cur_sams) >= 4:
        w_pre_a = 7.0 if is_slow else 3.0
        w_post_a = 8.0 if is_slow else 2.0
        min_dur_a = 1.8 if is_slow else 0.4
        ant_hits: list[tuple[float, float, float, float]] = []  # (t_st, t_md, t_en, t_dp)
        for t_s in cur_sams:
            if ant_start_hint is not None and t_s < float(ant_start_hint) - 18.0:
                continue
            res_a = spot_phrase_on_roll(phonetic, t_s - w_pre_a, t_s + w_post_a, ant_words)
            if res_a is None or res_a["mean_score"] < 0.28:
                continue
            if (res_a["end"] - res_a["start"]) < min_dur_a:
                continue
            tgt_a = _find_sam_word_obj(res_a["words"], ant_sam_word)
            if tgt_a is None or tgt_a["start"] is None or tgt_a["end"] is None:
                continue
            if float(tgt_a.get("score", 0.0)) < 0.35:
                continue
            t_st_a, t_en_a = float(tgt_a["start"]), float(tgt_a["end"])
            ant_hits.append((t_st_a, 0.5 * (t_st_a + t_en_a), t_en_a, t_s))
        if len(ant_hits) >= 2:
            # Self-calibrate anchor point (start / mid / end) against already-locked cycles
            best_anchor_idx = 2  # default to word end (e.g. chama-KE)
            best_med_abs = 1e9
            best_off = 0.0
            for a_idx in (0, 1, 2):
                resids = [h[a_idx] - h[3] for h in ant_hits if abs(h[a_idx] - h[3]) <= (1.5 if is_slow else 0.5)]
                if resids:
                    med_r = float(np.median(resids))
                    if abs(med_r) < best_med_abs:
                        best_med_abs = abs(med_r)
                        best_anchor_idx = a_idx
                        best_off = med_r
            ant_ts = np.array([h[best_anchor_idx] - best_off for h in ant_hits], dtype=np.float64)
            sig_a = min(0.45, max(0.15, 0.012 * p_ref))
            dists_a = np.min(np.abs(grid_t[:, None] - ant_ts[None, :]), axis=1)
            ant_mag = 2.4 * np.exp(-0.5 * (dists_a / sig_a) ** 2)
            comb_mag = np.maximum(sah_magnet, ant_mag)
            solved_a, last_score_grid = _run_em_pass(cur_sams, p_cur_ts, p_cur_vals, comb_mag)
            if len(solved_a) >= 4:
                cur_sams = solved_a
                phase_diag["antara_spot_hits"] = len(ant_hits)
                phase_diag["antara_anchor"] = ("start", "mid", "end")[best_anchor_idx]

    # Final 1 ms stroke-or-pitch+sahitya refinement
    final_sams: list[dict] = []
    for i, t_dp in enumerate(cur_sams):
        t_prev = cur_sams[i - 1] if i > 0 else None
        t_next = cur_sams[i + 1] if i + 1 < len(cur_sams) else None
        local_cyc = (
            (t_next - t_prev) * 0.5 if (t_prev is not None and t_next is not None)
            else (t_next - t_dp) if t_next is not None
            else (t_dp - t_prev) if t_prev is not None
            else p_ref
        )
        t_sn, ref_tag, dha_v = _snap_to_rhythm_stroke(
            rhythm, t_dp, t_prev, t_next,
            matra_s=local_cyc / max(1, matras),
            is_slow=is_slow,
        )
        g_i = int(np.clip(round((t_dp - start) / grid_step), 0, m_pts - 1))
        final_sams.append({
            "t": t_sn,
            "t_dp": round(t_dp, 3),
            "taal": taal,
            "laya": section.get("laya"),
            "source": "zero-tap-3mod",
            "refine": ref_tag,
            "dha": dha_v,
            "score": round(float(last_score_grid[g_i]), 3),
        })

    # Deduplicate any sams closer than 40% of min approx cycle
    final_sams.sort(key=lambda x: x["t"])
    dedup: list[dict] = []
    min_gap = 0.40 * p_lo
    for s in final_sams:
        if dedup and s["t"] - dedup[-1]["t"] < min_gap:
            if s["score"] > dedup[-1]["score"]:
                dedup[-1] = s
            continue
        dedup.append(s)

    for i, s in enumerate(dedup):
        s["cycle_s"] = round(
            (dedup[i + 1]["t"] - s["t"]) if i + 1 < len(dedup)
            else (s["t"] - dedup[i - 1]["t"]) if i > 0
            else 0.0,
            2,
        )

    # Check sahitya sam_word offset directly on final_sams (catches bandish.json sam_word mistakes!)
    sam_word_audit = None
    if spot_words and dedup:
        offs = []
        w_pre = 6.5 if is_slow else 2.8
        w_post = 2.5 if is_slow else 1.2
        sample_s = dedup if len(dedup) <= 25 else [dedup[int(round(i * (len(dedup) - 1) / 24))] for i in range(25)]
        audit_min_sc = max(0.12, min(0.25, float((bandish_sec or {}).get("min_score", 0.25))))
        for s in sample_s:
            res = spot_phrase_on_roll(phonetic, s["t"] - w_pre, s["t"] + w_post, spot_words)
            if res is None or res["mean_score"] < audit_min_sc:
                continue
            target = _find_sam_word_obj(res["words"], sam_word)
            if target is not None and target["start"] is not None and target["end"] is not None:
                offs.append((round(target["start"] - s["t"], 3), round(target["end"] - s["t"], 3), res["mean_score"]))
        if offs:
            st_med = float(np.median([x[0] for x in offs]))
            en_med = float(np.median([x[1] for x in offs]))
            iqr = float(np.percentile([x[0] for x in offs], 75) - np.percentile([x[0] for x in offs], 25))
            sam_word_audit = {
                "sam_word": sam_word,
                "hits": len(offs),
                "checked": len(sample_s),
                "word_span_rel_sam_s": [round(st_med, 3), round(en_med, 3)],
                "iqr_s": round(iqr, 3),
                "label_mismatch": bool((en_med < -0.18 or st_med > 0.35) and iqr <= 0.25 and len(offs) >= 3),
            }

    return {
        "taal": taal,
        "laya": section.get("laya"),
        "start": start,
        "end": end,
        "matras": matras,
        "count": len(dedup),
        "period": period_meta,
        "phase": phase_diag,
        "sahitya_hits_blind": len(sah_hits),
        "sam_word_audit": sam_word_audit,
        "sams": dedup,
    }


# --------------------------------------------------------------------------- Stage 5: Audit vs existing sam.json

def compare_against_existing(
    pred_sams: list[dict],
    existing_sams: list[dict],
    matra_s: float,
) -> dict:
    """Compare zero-tap 3-modality Sams against existing sam.json Sams in the same section."""
    pt = [float(s["t"]) for s in pred_sams]
    et = [float(s["t"]) for s in existing_sams]
    if not pt or not et:
        return {"existing_count": len(et), "pred_count": len(pt), "matched": 0}

    # Nearest signed shift (pred - existing) for every existing Sam within 0.45 cycle
    cyc_med = float(np.median(np.diff(pt))) if len(pt) > 1 else (matra_s * 12)
    signed_shifts = []
    pairs = []
    for es in existing_sams:
        t_e = float(es["t"])
        bi = int(np.argmin([abs(p - t_e) for p in pt]))
        d = pt[bi] - t_e
        if abs(d) <= 0.45 * cyc_med:
            signed_shifts.append(d)
            pairs.append({
                "old_t": round(t_e, 3),
                "new_t": round(pt[bi], 3),
                "shift_s": round(d, 3),
                "old_source": es.get("source"),
                "new_refine": pred_sams[bi].get("refine"),
                "new_dha": pred_sams[bi].get("dha"),
            })

    if not signed_shifts:
        return {"existing_count": len(et), "pred_count": len(pt), "matched": 0}

    arr = np.asarray(signed_shifts, dtype=np.float64)
    med_shift = float(np.median(arr))
    abs_arr = np.abs(arr)
    resid = np.abs(arr - med_shift)
    systemic = abs(med_shift) >= max(0.15, 0.25 * matra_s) and float(np.percentile(resid, 75)) <= max(0.20, 0.15 * matra_s)

    discrepancies = [p for p in pairs if abs(p["shift_s"] - (med_shift if systemic else 0.0)) >= max(0.10, 0.12 * matra_s)]
    return {
        "existing_count": len(et),
        "pred_count": len(pt),
        "matched": len(pairs),
        "median_shift_s": round(med_shift, 3),
        "iqr_shift_s": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
        "systemic_phase_offset": systemic,
        "raw_within_30ms": int(np.sum(abs_arr <= 0.030)),
        "raw_within_100ms": int(np.sum(abs_arr <= 0.100)),
        "raw_median_abs_ms": round(float(np.median(abs_arr) * 1000.0), 1),
        "after_offset_within_30ms": int(np.sum(resid <= 0.030)),
        "after_offset_within_100ms": int(np.sum(resid <= 0.100)),
        "after_offset_median_ms": round(float(np.median(resid) * 1000.0), 1),
        "discrepancies": discrepancies,
    }


def audit_recording(
    slug: str,
    *,
    use_bandish: bool = True,
    force_rolls: bool = False,
) -> dict:
    """Run zero-tap 3-modality Sam solving & audit across every section of a recording."""
    d = DATA / slug
    taal_cfg = json.loads((d / "taal.json").read_text())
    perf = json.loads((d / "performance.json").read_text())
    bandish = json.loads((d / "bandish.json").read_text()) if (use_bandish and (d / "bandish.json").is_file()) else {}
    existing_sams = (
        sorted(json.loads((d / "sam.json").read_text()).get("sams", []), key=lambda x: x["t"])
        if (d / "sam.json").is_file()
        else []
    )
    no_voice = _load_no_voice(slug)

    rhythm = load_rhythm_roll(slug, force=force_rolls)
    phonetic = load_phonetic_roll(slug, force=force_rolls)
    dt_p = 0.05
    pitch_grid = find_mukhda.build_pitch_grid(perf, dt=dt_p)

    b_secs = bandish.get("sections", [])
    sections_cfg = taal_cfg.get("sections", [])
    sec_reports_by_idx: dict[int, dict] = {}

    def _est_cycles(sec: dict) -> float:
        s0 = float(sec["start"])
        s1 = float(sec["end"]) if sec.get("end") is not None else float(rhythm["dur"])
        approx = sec.get("cycle_s_approx") or [8.0, 6.0]
        return (s1 - s0) / max(1.0, 0.5 * (min(approx) + max(approx)))

    # Solve longer sections first so very short/spliced sections (< 4 cycles, e.g. before a
    # recording glitch) can inherit 3-modality templates from a matching sibling section.
    solve_order = sorted(range(len(sections_cfg)), key=lambda i: _est_cycles(sections_cfg[i]), reverse=True)
    for si in solve_order:
        sec = sections_cfg[si]
        s0 = float(sec["start"])
        s1 = float(sec["end"]) if sec.get("end") is not None else float(rhythm["dur"])
        mid = 0.5 * (s0 + s1)
        bs = next((b for b in b_secs if float(b.get("start", 0)) - 2.0 <= mid <= float(b.get("end", 1e9)) + 2.0), None)

        sib_sams: list[float] | None = None
        if _est_cycles(sec) < 4.0:
            approx = sec.get("cycle_s_approx") or [8.0, 6.0]
            p_me = 0.5 * (min(approx) + max(approx))
            best_n = 0
            for prev in sec_reports_by_idx.values():
                if (
                    str(prev.get("taal", "")).lower() == str(sec.get("taal", "")).lower()
                    and str(prev.get("laya", "")).lower() == str(sec.get("laya", "")).lower()
                    and len(prev.get("sams", [])) >= 4
                ):
                    p_sib = float(prev["period"]["p_median"])
                    if 0.70 * p_me <= p_sib <= 1.35 * p_me and len(prev["sams"]) > best_n:
                        best_n = len(prev["sams"])
                        sib_sams = [float(x["t"]) for x in prev["sams"]]

        res = track_section_zero_tap(
            rhythm, phonetic, pitch_grid, dt_p, sec,
            bandish_sec=bs, no_voice=no_voice, sibling_sams=sib_sams,
        )
        ex_sec = [s for s in existing_sams if s0 - 2.0 <= float(s["t"]) <= s1 + 2.0]
        matra_s = res["period"]["p_median"] / max(1, int(sec.get("matras", 16)))
        cmp_res = compare_against_existing(res["sams"], ex_sec, matra_s) if ex_sec else None
        res["section_idx"] = si
        res["audit_vs_existing"] = cmp_res
        sec_reports_by_idx[si] = res

    sec_reports = [sec_reports_by_idx[i] for i in range(len(sections_cfg))]
    all_pred: list[dict] = [s for rep_s in sec_reports for s in rep_s["sams"]]

    return {
        "slug": slug,
        "mode": "zero-tap-3mod",
        "use_bandish": use_bandish,
        "total_pred_sams": len(all_pred),
        "total_existing_sams": len(existing_sams),
        "sections": sec_reports,
    }


def apply_audit_to_sam_json(slug: str, rep: dict) -> Path:
    """Write the zero-tap 3-modality Sams to data/<slug>/sam.json in player-compatible format."""
    d = DATA / slug
    sam_path = d / "sam.json"
    all_sams: list[dict] = []
    sec_summaries: list[dict] = []
    for sec in rep["sections"]:
        sams_s = []
        for s in sec["sams"]:
            sams_s.append({
                "t": round(float(s["t"]), 3),
                "cycle_s": round(float(s.get("cycle_s", 0.0)), 2),
                "corr": round(float(s.get("score", 0.0)), 3),
                "taal": s["taal"],
                "laya": s.get("laya"),
                "source": "zero-tap-3mod",
                "refine": s.get("refine", "3mod-onset"),
            })
        all_sams.extend(sams_s)
        cycs = [x["cycle_s"] for x in sams_s if x["cycle_s"] > 0]
        sec_summaries.append({
            "taal": sec["taal"],
            "laya": sec.get("laya"),
            "start": sec["start"],
            "end": sec["end"],
            "count": len(sams_s),
            "cycle_s_range": [round(min(cycs), 2), round(max(cycs), 2)] if cycs else None,
            "mode": "zero-tap-3mod",
            "rejected_anchors": [],
        })
    all_sams.sort(key=lambda x: x["t"])
    payload = {
        "slug": slug,
        "taps_used": 0,
        "pruned_manual_taps": 0,
        "rejected_anchors": [],
        "anchors": [],
        "sections": sec_summaries,
        "sams": all_sams,
        "refined": "pipeline.audit_sam: zero-tap 3-modality (rhythm + pitch roll + phonetic roll, 1 ms)",
    }
    sam_path.write_text(json.dumps(payload, indent=1) + "\n")
    return sam_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent zero-tap 3-modality Sam solver & auditor.")
    ap.add_argument("slugs", nargs="+", help="Recording folder name(s) under data/")
    ap.add_argument("--no-bandish", action="store_true", help="Ignore bandish.json (100% lyric-free)")
    ap.add_argument("--force-rolls", action="store_true", help="Rebuild rhythm & phonetic rolls")
    ap.add_argument("--apply", action="store_true", help="Write zero-tap 3-modality Sams to data/<slug>/sam.json")
    ap.add_argument("--write-json", default=None, help="Optional path to save full JSON report")
    args = ap.parse_args()

    reports = []
    for slug in args.slugs:
        rep = audit_recording(slug, use_bandish=not args.no_bandish, force_rolls=args.force_rolls)
        reports.append(rep)
        print(f"\n{'='*96}")
        print(f"ZERO-TAP 3-MODALITY SAM AUDIT: {slug} (bandish={'OFF' if args.no_bandish else 'ON'})")
        print(f"Predicted {rep['total_pred_sams']} Sams vs existing {rep['total_existing_sams']} Sams")
        print(f"{'='*96}")
        for sec in rep["sections"]:
            ph = sec["phase"]
            pm = sec["period"]
            print(
                f"\nSection {sec['section_idx']}: {sec.get('laya','')} {sec['taal']} ({sec['matras']}m) "
                f"[{sec['start']:.0f}-{sec['end']:.0f}s] -> {sec['count']} Sams (T={pm['p_median']}s, range={pm['p_range']}s)"
            )
            if ph.get("mode") == "sibling-transfer":
                print(f"  Phase cues: sibling-transfer ({ph.get('sibling_count')} cycles from matching sibling section)")
            else:
                print(
                    f"  Phase cues: KB={ph.get('kb_at_star')}/{ph.get('kb_max')} (pk@{ph.get('kb_peak_off_s')}s) · "
                    f"Dha pk@{ph.get('dha_peak_off_s')}s · Pitch pk@{ph.get('pitch_peak_off_s')}s (lift={ph.get('pitch_lift')}) · "
                    f"Sah={ph.get('sah_mode')} (conc={ph.get('sah_conc')}, word@{ph.get('sah_word_off_s')}s)"
                )
            swa = sec.get("sam_word_audit")
            if swa:
                flag = "  <== SAM_WORD MISMATCH!" if swa["label_mismatch"] else ""
                print(
                    f"  Sahitya check: sam_word='{swa['sam_word']}' hits={swa['hits']}/{swa['checked']} "
                    f"span={swa['word_span_rel_sam_s']}s (iqr={swa['iqr_s']}s){flag}"
                )
            cmp_r = sec.get("audit_vs_existing")
            if cmp_r:
                sys_tag = " [SYSTEMIC PHASE OFFSET]" if cmp_r.get("systemic_phase_offset") else ""
                print(
                    f"  vs sam.json: {cmp_r['matched']}/{cmp_r['existing_count']} matched · "
                    f"med shift={cmp_r.get('median_shift_s'):+.3f}s (iqr={cmp_r.get('iqr_shift_s')}s){sys_tag}"
                )
                print(
                    f"               raw: <=30ms {cmp_r.get('raw_within_30ms')}/{cmp_r['matched']}, "
                    f"<=100ms {cmp_r.get('raw_within_100ms')}/{cmp_r['matched']} (med {cmp_r.get('raw_median_abs_ms')} ms) | "
                    f"after-offset: <=30ms {cmp_r.get('after_offset_within_30ms')}/{cmp_r['matched']}, "
                    f"<=100ms {cmp_r.get('after_offset_within_100ms')}/{cmp_r['matched']} (med {cmp_r.get('after_offset_median_ms')} ms)"
                )
                discs = cmp_r.get("discrepancies") or []
                if discs:
                    print(f"               discrepancies ({len(discs)}):")
                    for d in discs[:10]:
                        print(
                            f"                 old={d['old_t']:8.3f} [{str(d['old_source']):6s}] -> "
                            f"new={d['new_t']:8.3f} (dt={d['shift_s']:+.3f}s, dha={d['new_dha']}, {d['new_refine']})"
                        )
                    if len(discs) > 10:
                        print(f"                 ... and {len(discs) - 10} more")

        if args.apply:
            p_out = apply_audit_to_sam_json(slug, rep)
            print(f"\nApplied {rep['total_pred_sams']} zero-tap 3-modality Sams -> {p_out}")

    if args.write_json:
        Path(args.write_json).write_text(json.dumps(reports[0] if len(reports) == 1 else reports, indent=1) + "\n")
        print(f"\nWrote full JSON report to {args.write_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
