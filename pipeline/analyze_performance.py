#!/usr/bin/env python3
"""Detect Hindustani musical expression phases and micro-ornaments automatically.

Zero human phase/tihai overrides: combines the three persistent acoustic rolls
without reading corrections.json["sargam" | "sahitya" | "tihai"]:
  1. Pitch roll    (data/<slug>/performance.json — 100 Hz continuous f0 contour + swaras)
  2. Phonetic roll (data/<slug>/work/phonetic_roll.npz — 50 Hz MMS_FA character posteriors)
  3. Rhythm roll   (data/<slug>/work/rhythm_roll.npz — 100 Hz tabla envelopes + 1 ms strokes)
plus tracked Sams (data/<slug>/sam.json) and optional automated bandish alignments
(data/<slug>/bandish.json).

Writes:
  data/<slug>/expression.json   (macro phases with confidence + micro artistry events)

    .venv/bin/python -m pipeline.analyze_performance todi-ghulam-ali
    .venv/bin/python -m pipeline.analyze_performance all
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from .phonetic_roll import build_phonetic_mukhda_curve, load_phonetic_roll
from .raga import ANDOLIT, PAKADS
from .rhythm_roll import KIND_DHA_DHIN, load_rhythm_roll
from .run import DATA
from .track_sam import TAAL_BAYAN_PROFILE

# Map MMS_FA consonant letters to matching Hindustani swara classes
SARGAM_CHAR_TO_SWARAS: dict[str, set[str]] = {
    "s": {"S"},
    "r": {"r", "R"},
    "g": {"g", "G"},
    "m": {"M", "M+"},
    "p": {"P"},
    "d": {"d", "D"},
    "n": {"n", "N"},
}

# Acoustically confusable MMS_FA consonant groups for each of the 7 swara classes
SWARA_GROUP_CHARS: tuple[tuple[str, ...], ...] = (
    ("s", "c", "z"),  # 0: Sa
    ("r", "l"),       # 1: Re / Ri
    ("g", "k"),       # 2: Ga
    ("m",),           # 3: Ma
    ("p", "b"),       # 4: Pa
    ("d", "t"),       # 5: Dha
    ("n",),           # 6: Ni
)
SWARA_TO_GROUP: dict[str, int] = {
    "S": 0,
    "r": 1, "R": 1,
    "g": 2, "G": 2,
    "M": 3, "M+": 3,
    "P": 4,
    "d": 5, "D": 5,
    "n": 6, "N": 6,
}
SARGAM_CORE_CHARS = frozenset("srgmpdn")
# Exclude 'h': Dha ('dh') is aspirated and breathy swara singing naturally emits 'h'.
HARD_OTHER_CONS = frozenset("jvwyfqx")
VOWEL_CHARS = frozenset("aeiouy")
OU_VOWELS = frozenset("ou")
AEI_VOWELS = frozenset("aei")

STD_SWARA_CENTS: dict[str, float] = {
    "S": 0.0, "r": 100.0, "R": 200.0, "g": 300.0, "G": 400.0,
    "M": 500.0, "M+": 600.0, "P": 700.0, "d": 800.0, "D": 900.0,
    "n": 1000.0, "N": 1100.0,
}

TAAL_MATRAS: dict[str, int] = {
    k: len(v) for k, v in TAAL_BAYAN_PROFILE.items()
}
TAAL_MATRAS.setdefault("chautaal", 12)

PHASE_STATES: tuple[str, ...] = ("alap", "vistar", "sargam", "taan", "taar")
ALL_PHASE_TYPES: tuple[str, ...] = (
    "alap",
    "vistar",
    "bol_alap",
    "bandish",
    "sargam",
    "sargam_taan",
    "taan",
    "bol_taan",
    "gamak_taan",
    "taar",
)
PHASE_PARENT: dict[str, str] = {
    "sargam_taan": "sargam",
    "bol_taan": "taan",
    "gamak_taan": "taan",
    "bandish": "vistar",
    "bol_alap": "vistar",
}
PHASE_LABELS: dict[str, str] = {
    "alap": "Alap",
    "vistar": "Vistar",
    "bol_alap": "Bol-Alap",
    "bandish": "Bandish",
    "sargam": "Sargam",
    "sargam_taan": "Sargam Taan",
    "taan": "Taan",
    "bol_taan": "Bol-Taan",
    "gamak_taan": "Gamak Taan",
    "taar": "Taar Saptak",
}
PHASE_MIN_DUR: dict[str, float] = {
    "alap": 3.0,
    "vistar": 4.5,
    "bol_alap": 4.0,
    "bandish": 3.0,
    "sargam": 3.5,
    "sargam_taan": 3.5,
    "taan": 3.5,
    "bol_taan": 3.5,
    "gamak_taan": 3.5,
    "taar": 4.0,
}


def raga_at(t: float, perf: dict) -> str:
    ragas = perf.get("ragas")
    if isinstance(ragas, list) and ragas:
        for s in ragas:
            s0 = float(s["start"]) if s.get("start") is not None else 0.0
            s1 = float(s["end"]) if s.get("end") is not None else 1e12
            if s0 <= t <= s1:
                return str(s.get("raga") or "").lower()
        return str(ragas[0].get("raga") or perf.get("raga") or "").lower()
    return str(perf.get("raga") or "").lower()


def _decode_envelope(env: dict | None) -> tuple[np.ndarray, float]:
    if not env or not env.get("b64"):
        return np.empty(0, dtype=np.float32), 0.02
    raw = np.frombuffer(base64.b64decode(env["b64"]), dtype=np.uint8).astype(np.float32) / 255.0
    return raw, float(env.get("step", 0.02))


def _env_mean(env_arr: np.ndarray, env_step: float, t0: float, t1: float) -> float:
    if env_arr.size == 0:
        return 0.6
    i0 = max(0, int(round(t0 / env_step)))
    i1 = min(env_arr.size, max(i0 + 1, int(round(t1 / env_step))))
    return float(np.mean(env_arr[i0:i1]))


def _note_swara_at(notes: list[dict], times: np.ndarray, t: float, tol: float = 0.12) -> str | None:
    if times.size == 0:
        return None
    idx = int(np.searchsorted(times, t, side="right")) - 1
    for k in (idx, idx + 1, idx - 1):
        if 0 <= k < len(notes):
            n = notes[k]
            if n["t"] - tol <= t <= n["t"] + n["dur"] + tol:
                return n["swara"]
    return None


# ---------------------------------------------------------------------------
# 3-modality continuous feature extraction (contour + phonetic roll + rhythm roll)
# ---------------------------------------------------------------------------

def extract_contour_features(
    perf: dict,
    duration: float,
    *,
    phonetic_fps: float = 50.0,
) -> dict[str, np.ndarray]:
    """Derive 1-second vocal kinematics directly from the 100 Hz continuous pitch contour.

    Invariant to pipeline.phase_notes note merging. Falls back to perf["notes"] only
    when perf["contour"]["runs"] is absent (e.g. lightweight synthetic tests).
    """
    n_sec = max(1, int(math.ceil(duration)))
    voiced_s = np.zeros(n_sec, dtype=np.float32)
    taar_s = np.zeros(n_sec, dtype=np.float32)
    taar_calm_s = np.zeros(n_sec, dtype=np.float32)
    min_c = np.full(n_sec, 1e9, dtype=np.float32)
    max_c = np.full(n_sec, -1e9, dtype=np.float32)
    vel_c = np.zeros(n_sec, dtype=np.float32)
    trans_cnt = np.zeros(n_sec, dtype=np.float32)

    pos_map = perf.get("swara_positions") or STD_SWARA_CENTS
    sw_names = [k for k in pos_map if k in SWARA_TO_GROUP]
    if not sw_names:
        sw_names = list(STD_SWARA_CENTS.keys())
    sw_cents = np.array([float(pos_map.get(s, STD_SWARA_CENTS[s])) for s in sw_names], dtype=np.float64)
    sw_gis = np.array([SWARA_TO_GROUP[s] for s in sw_names], dtype=np.int8)

    n_pf = max(1, int(math.ceil(duration * phonetic_fps)) + 2)
    sw_gi_grid = np.full(n_pf, -1, dtype=np.int8)

    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    c_step = float(contour.get("step", 0.01))

    if runs:
        # Per-second pitch & velocity accumulators
        vel_sum = np.zeros(n_sec, dtype=np.float64)
        vel_n = np.zeros(n_sec, dtype=np.float64)
        per_sec_c: list[list[np.ndarray]] = [[] for _ in range(n_sec)]

        for t0_raw, raw in runs:
            t0 = float(t0_raw)
            a = np.asarray(raw, dtype=np.float64)
            if a.size < 2:
                continue
            ts = t0 + np.arange(a.size, dtype=np.float64) * c_step
            # Light 30 ms smoothing removes 10 ms tracker jitter while keeping taan motion sharp
            if a.size >= 3:
                sm = np.convolve(a, np.array([0.25, 0.5, 0.25]), mode="same")
                sm[0], sm[-1] = a[0], a[-1]
            else:
                sm = a
            vel = np.abs(np.diff(sm, prepend=sm[0])) / max(1e-6, c_step)

            # Quantize to swara classes & count real pitch transitions (min dwell 35 ms)
            rem = np.mod(sm, 1200.0)
            diff = np.abs(rem[:, None] - sw_cents[None, :])
            diff = np.minimum(diff, 1200.0 - diff)
            q_idx = diff.argmin(axis=1)
            q_oct = np.floor((sm + 50.0) / 1200.0).astype(np.int32)
            q_key = q_oct * 16 + q_idx

            # Populate 50 Hz swara-group grid for pitch-synchronized phonetic matching
            pf_idx = np.clip(np.round(ts * phonetic_fps).astype(np.int32), 0, n_pf - 1)
            sw_gi_grid[pf_idx] = sw_gis[q_idx]

            # Count contour-derived note segments (dwell >= 30 ms, or >= 20 ms if fast)
            min_dwell_f = max(2, int(round(0.030 / c_step)))
            cur_k = q_key[0]
            st = 0
            seg_starts: list[float] = []
            for k in range(1, a.size):
                if q_key[k] != cur_k:
                    if k - st >= min_dwell_f:
                        seg_starts.append(t0 + st * c_step)
                    cur_k = q_key[k]
                    st = k
            if a.size - st >= min_dwell_f:
                seg_starts.append(t0 + st * c_step)
            for t_seg in seg_starts:
                bi = min(n_sec - 1, max(0, int(t_seg)))
                trans_cnt[bi] += 1.0

            # Accumulate per-second voiced time, taar dwell, velocity, and cents range
            bins = np.clip(ts.astype(np.int32), 0, n_sec - 1)
            for b in np.unique(bins):
                m = bins == b
                n_m = int(np.sum(m))
                voiced_s[b] = min(1.0, voiced_s[b] + n_m * c_step)
                c_b = sm[m]
                v_b = vel[m]
                per_sec_c[b].append(c_b)
                in_taar = c_b >= 1140.0
                if np.any(in_taar):
                    taar_s[b] = min(1.0, taar_s[b] + float(np.sum(in_taar)) * c_step)
                    taar_calm_s[b] = min(
                        1.0,
                        taar_calm_s[b] + float(np.sum(in_taar & (v_b < 520.0))) * c_step,
                    )
                vel_sum[b] += float(np.sum(np.minimum(v_b, 6000.0)))
                vel_n[b] += n_m

        for b in range(n_sec):
            if vel_n[b] > 0:
                vel_c[b] = float(vel_sum[b] / vel_n[b])
            if per_sec_c[b]:
                vals = np.concatenate(per_sec_c[b])
                min_c[b] = float(np.percentile(vals, 5))
                max_c[b] = float(np.percentile(vals, 95))
    else:
        # Fallback to notes (used in unit tests without a contour)
        notes = perf.get("notes") or []
        for n in notes:
            t0 = float(n["t"])
            dur = max(0.0, float(n["dur"]))
            t1 = t0 + dur
            bi0 = min(n_sec - 1, max(0, int(t0)))
            bi1 = min(n_sec - 1, max(bi0, int(math.floor(max(t0, t1 - 1e-6)))))
            trans_cnt[bi0] += 1.0
            c = n["octave"] * 1200.0 + float(pos_map.get(n["swara"], STD_SWARA_CENTS.get(n["swara"], 0.0)))
            gi = SWARA_TO_GROUP.get(n["swara"], -1)
            if gi >= 0:
                p0 = max(0, int(round(t0 * phonetic_fps)))
                p1 = min(n_pf, max(p0 + 1, int(round(t1 * phonetic_fps))))
                sw_gi_grid[p0:p1] = gi
            for bi in range(bi0, bi1 + 1):
                ov = min(float(bi + 1), t1) - max(float(bi), t0)
                if ov <= 0.0:
                    continue
                voiced_s[bi] = min(1.0, voiced_s[bi] + ov)
                if n["octave"] >= 1:
                    taar_s[bi] = min(1.0, taar_s[bi] + ov)
                    if dur >= 0.25:
                        taar_calm_s[bi] = min(1.0, taar_calm_s[bi] + ov)
                if c < min_c[bi]:
                    min_c[bi] = c
                if c > max_c[bi]:
                    max_c[bi] = c
        # Estimate rough velocity from note rate for synthetic fallback (matches empirical ~210 c/s per note/s)
        vel_c = np.where(voiced_s > 0.05, trans_cnt * 210.0, 0.0).astype(np.float32)

    return {
        "voiced_s": voiced_s,
        "taar_s": taar_s,
        "taar_calm_s": taar_calm_s,
        "min_c": min_c,
        "max_c": max_c,
        "vel_c": vel_c,
        "trans_cnt": trans_cnt,
        "sw_gi_grid": sw_gi_grid,
    }


def extract_phonetic_features(
    phonetic_roll: dict | None,
    sw_gi_grid: np.ndarray,
    duration: float,
    *,
    sams: list[float] | None = None,
    taal_sections: list[dict] | None = None,
) -> dict[str, np.ndarray]:
    """Extract full-track 1-second phonetic & pitch-synchronized Sargam features from phonetic_roll.npz.

    Runs across ALL tempos (no 5.5 notes/s skip) and uses an unbiased time-shifted null
    (+-2.5 s) so pitch-synchronized swara consonants separate genuine Sargam from bandish
    lyrics mathematically without human sahitya/sargam overrides.
    """
    n_sec = max(1, int(math.ceil(duration)))
    zeros = lambda: np.zeros(n_sec, dtype=np.float32)
    out = {
        "sargam_pulses": zeros(),
        "other_pulses": zeros(),
        "match_pulses": zeros(),
        "vowel_a_frac": zeros(),
        "ou_vowel_frac": zeros(),
        "hard_other_frac": zeros(),
        "cons_rate": zeros(),
        "exp_mass": zeros(),
        "null_mass": zeros(),
        "sarg_cons_mass": zeros(),
        "other_cons_mass": zeros(),
        "mukhda_sim": zeros(),
        "p_nb_mean": zeros(),
        "has_roll": np.array(0, dtype=np.int8),
    }
    if not phonetic_roll or "log_probs" not in phonetic_roll:
        return out

    lp = np.asarray(phonetic_roll["log_probs"], dtype=np.float32)
    if lp.ndim != 2 or lp.shape[0] < 10:
        return out
    T = lp.shape[0]
    fps = float(phonetic_roll.get("fps", 50.0))
    labels = [str(x) for x in phonetic_roll["labels"]]
    idx_of = {ch: i for i, ch in enumerate(labels)}

    probs = np.exp(np.clip(lp, -15.0, 0.0))
    p_nb = np.clip(1.0 - probs[:, 0], 0.0, 1.0)
    rms = np.asarray(phonetic_roll.get("vocal_rms", np.ones(T, dtype=np.float32)), dtype=np.float32)
    rms_gate = rms[:T] >= 0.005

    # Align sw_gi_grid to T frames
    gi_arr = np.full(T, -1, dtype=np.int8)
    n_copy = min(T, sw_gi_grid.size)
    gi_arr[:n_copy] = sw_gi_grid[:n_copy]

    # Precompute 7 swara-group consonant posteriors: shape (T, 7)
    grp_p = np.zeros((T, 7), dtype=np.float32)
    char_to_gi: dict[int, int] = {}
    for gi, cs in enumerate(SWARA_GROUP_CHARS):
        ids = [idx_of[c] for c in cs if c in idx_of]
        if ids:
            grp_p[:, gi] = probs[:, ids].sum(axis=1)
            for cid in ids:
                char_to_gi[cid] = gi

    sarg_core_ids = [idx_of[c] for c in SARGAM_CORE_CHARS if c in idx_of]
    hard_oth_ids = [idx_of[c] for c in HARD_OTHER_CONS if c in idx_of]
    h_idx = idx_of.get("h")
    all_other_cons_ids = [
        i for i, ch in enumerate(labels)
        if i > 0 and ch.isalpha() and ch not in VOWEL_CHARS and ch not in SARGAM_CORE_CHARS
    ]
    a_id = idx_of.get("a", -1)
    ou_ids = [idx_of[c] for c in OU_VOWELS if c in idx_of]
    aei_ids = [idx_of[c] for c in AEI_VOWELS if c in idx_of]

    sarg_c_p = probs[:, sarg_core_ids].sum(axis=1) if sarg_core_ids else np.zeros(T, dtype=np.float32)
    hard_o_p = probs[:, hard_oth_ids].sum(axis=1) if hard_oth_ids else np.zeros(T, dtype=np.float32)
    h_p = probs[:, h_idx] if h_idx is not None else np.zeros(T, dtype=np.float32)
    oth_c_p = probs[:, all_other_cons_ids].sum(axis=1) if all_other_cons_ids else np.zeros(T, dtype=np.float32)
    ou_p = probs[:, ou_ids].sum(axis=1) if ou_ids else np.zeros(T, dtype=np.float32)
    aei_p = probs[:, aei_ids].sum(axis=1) if aei_ids else np.zeros(T, dtype=np.float32)
    a_p = probs[:, a_id] if a_id >= 0 else np.zeros(T, dtype=np.float32)

    # Frame-to-second bin mapping
    ts = (np.arange(T, dtype=np.float64) + 0.5) / fps
    bins = np.clip(ts.astype(np.int32), 0, n_sec - 1)

    # Pitch-synchronized expected vs unbiased time-shifted null (+-2.5 s).
    # Velocity-adaptive arrival window:
    # - Fast taan stretches (>= 7 swara changes/s over +-0.5 s): crisp single +60 ms lead so
    #   rapid 8-12 notes/s runs don't dilute the +-2.5 s shifted null across multiple notes.
    # - Slow/medium stretches (< 7 swara changes/s, even with brief kan-swara/meend glides):
    #   check strictly causal (+60, +140, +220 ms) symmetrically on BOTH real pitch and +-2.5 s null.
    lead_fast = max(1, int(round(0.06 * fps)))
    leads_slow = tuple(sorted({max(1, int(round(ms * fps))) for ms in (0.06, 0.14, 0.22)}))
    shift = max(10, int(round(2.5 * fps)))    # +-2.5 s null shift preserves raga swara prior
    half_w = max(5, int(round(0.5 * fps)))
    sw_chg = np.zeros(T, dtype=np.int32)
    if T > 1:
        sw_chg[1:] = ((gi_arr[1:] != gi_arr[:-1]) & (gi_arr[1:] >= 0) & (gi_arr[:-1] >= 0)).astype(np.int32)
    cs_chg = np.concatenate(([0], np.cumsum(sw_chg)))
    idx_s_chg = np.maximum(0, np.arange(T) - half_w)
    idx_e_chg = np.minimum(T, np.arange(T) + half_w)
    is_slow_f = (cs_chg[idx_e_chg] - cs_chg[idx_s_chg]) < 7

    def _max_match_at_shift(f_idxs: np.ndarray, base_shift: int, use_leads: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        best = np.full(f_idxs.size, -1.0, dtype=np.float32)
        for ld in use_leads:
            pos = f_idxs + base_shift + ld
            ok = (pos >= 0) & (pos < T)
            if not np.any(ok):
                continue
            g = np.full(f_idxs.size, -1, dtype=np.int8)
            g[ok] = gi_arr[pos[ok]]
            hit_ok = g >= 0
            if np.any(hit_ok):
                vals = grp_p[f_idxs[hit_ok], g[hit_ok]]
                best[hit_ok] = np.maximum(best[hit_ok], vals)
        return best, best >= 0.0

    has_pitch_fast = np.zeros(T, dtype=bool)
    if lead_fast < T:
        has_pitch_fast[:-lead_fast] = gi_arr[lead_fast:] >= 0
    has_pitch_slow = has_pitch_fast.copy()
    for ld in leads_slow:
        if ld < T:
            has_pitch_slow[:-ld] |= gi_arr[ld:] >= 0
    cons_tot = grp_p.sum(axis=1) + hard_o_p
    for subset_mask, use_leads in (
        (rms_gate & is_slow_f & has_pitch_slow & (cons_tot >= 0.06), leads_slow),
        (rms_gate & (~is_slow_f) & has_pitch_fast & (cons_tot >= 0.06), (lead_fast,)),
    ):
        f_idx = np.where(subset_mask)[0]
        if f_idx.size == 0:
            continue
        exp_v, _ = _max_match_at_shift(f_idx, 0, use_leads)
        exp_v = np.maximum(0.0, exp_v)
        n_p, ok_p = _max_match_at_shift(f_idx, shift, use_leads)
        n_m, ok_m = _max_match_at_shift(f_idx, -shift, use_leads)
        both = ok_p & ok_m
        only_p = ok_p & (~ok_m)
        only_m = ok_m & (~ok_p)
        uni_null = (grp_p[f_idx].sum(axis=1) - exp_v) / 6.0
        null_v = np.where(both, 0.5 * (n_p + n_m), np.where(only_p, n_p, np.where(only_m, n_m, uni_null)))
        np.add.at(out["exp_mass"], bins[f_idx], exp_v)
        np.add.at(out["null_mass"], bins[f_idx], null_v)

    # Discrete consonant pulses (p_nb >= 0.18, token change) for interpretable stats & pulse rate
    top_tok = probs[:, 1:].argmax(axis=1) + 1
    top_p = probs[:, 1:].max(axis=1)
    sarg_core_set = set(sarg_core_ids)
    oth_cons_set = set(all_other_cons_ids)
    pulse_hi_slow = max(7, int(round(0.24 * fps)) + 1)
    pulse_hi_fast = max(5, int(round(0.12 * fps)) + 1)
    prev_tok = -1
    for fi in range(T):
        if not rms_gate[fi] or float(top_p[fi]) <= 0.18:
            prev_tok = -1
            continue
        tok = int(top_tok[fi])
        if tok != prev_tok:
            bi = int(bins[fi])
            if tok in sarg_core_set:
                out["sargam_pulses"][bi] += 1.0
                gi_c = char_to_gi.get(tok, -1)
                if gi_c >= 0:
                    # Slow/medium: [t + 20ms, t + 240ms] (meend arrival); fast taan: [t + 20ms, t + 120ms]
                    lo_f = min(T - 1, fi + 1)
                    hi_f = min(T, fi + (pulse_hi_slow if is_slow_f[fi] else pulse_hi_fast))
                    if np.any(gi_arr[lo_f:hi_f] == gi_c):
                        out["match_pulses"][bi] += 1.0
            elif tok in oth_cons_set:
                out["other_pulses"][bi] += 1.0
        prev_tok = tok

    # Per-second posterior aggregates
    sec_frames = np.zeros(n_sec, dtype=np.float32)
    sec_nb = np.zeros(n_sec, dtype=np.float32)
    sec_a = np.zeros(n_sec, dtype=np.float32)
    sec_ou = np.zeros(n_sec, dtype=np.float32)
    sec_aei = np.zeros(n_sec, dtype=np.float32)
    sec_hard_o = np.zeros(n_sec, dtype=np.float32)
    sec_h = np.zeros(n_sec, dtype=np.float32)
    sec_grp_sum = np.zeros(n_sec, dtype=np.float32)

    m_rms = rms_gate.astype(np.float32)
    np.add.at(sec_frames, bins, 1.0)
    np.add.at(sec_nb, bins, p_nb * m_rms)
    np.add.at(sec_a, bins, a_p * m_rms)
    np.add.at(sec_ou, bins, ou_p * m_rms)
    np.add.at(sec_aei, bins, aei_p * m_rms)
    np.add.at(sec_hard_o, bins, hard_o_p * m_rms)
    np.add.at(sec_h, bins, h_p * m_rms)
    np.add.at(sec_grp_sum, bins, grp_p.sum(axis=1) * m_rms)
    np.add.at(out["sarg_cons_mass"], bins, sarg_c_p * m_rms)
    np.add.at(out["other_cons_mass"], bins, oth_c_p * m_rms)

    out["p_nb_mean"] = sec_nb / np.maximum(1.0, sec_frames)
    out["vowel_a_frac"] = sec_a / np.maximum(1e-4, sec_nb)
    out["ou_vowel_frac"] = sec_ou / np.maximum(1e-4, sec_ou + sec_aei)
    out["hard_other_frac"] = sec_hard_o / np.maximum(1e-4, sec_grp_sum + sec_hard_o)
    out["cons_rate"] = (sec_grp_sum + sec_hard_o + sec_h) / np.maximum(1.0, sec_frames / fps)

    # Lyric-free mukhda recurrence curve per section using tracked Sams
    if sams and len(sams) >= 3:
        sams_arr = np.asarray(sorted(sams), dtype=np.float64)
        secs = taal_sections or [{"start": float(sams_arr[0]) - 2.0, "end": duration}]
        for sec in secs:
            s0 = max(0.0, float(sec.get("start") if sec.get("start") is not None else 0.0))
            s1 = min(duration, float(sec.get("end") if sec.get("end") is not None else duration))
            sec_sams = sams_arr[(sams_arr >= s0 - 2.0) & (sams_arr <= s1 + 2.0)]
            if sec_sams.size < 3:
                continue
            diffs = np.diff(sec_sams)
            p_ref = float(np.median(diffs)) if diffs.size else 10.0
            if p_ref < 1.0:
                continue
            b0 = max(0, int(math.floor(s0)))
            b1 = min(n_sec, int(math.ceil(s1)))
            if b1 - b0 < 4:
                continue
            grid_t = np.arange(b0, b1, dtype=np.float64) + 0.5
            p_grid = np.full_like(grid_t, p_ref)
            # Local period interpolation from neighboring Sams
            if sec_sams.size >= 2:
                mid_t = 0.5 * (sec_sams[:-1] + sec_sams[1:])
                p_grid = np.interp(grid_t, mid_t, diffs)
            try:
                curve = build_phonetic_mukhda_curve(
                    phonetic_roll,
                    grid_t,
                    p_grid,
                    sec_sams.tolist(),
                    p_ref,
                    is_slow=(p_ref >= 14.0),
                )
                out["mukhda_sim"][b0:b1] = np.maximum(out["mukhda_sim"][b0:b1], curve.astype(np.float32))
            except Exception:
                pass

    out["has_roll"] = np.array(1, dtype=np.int8)
    return out


def extract_rhythm_features(
    rhythm_roll: dict | None,
    sam_entries: list[dict],
    taal_sections: list[dict],
    duration: float,
) -> dict[str, np.ndarray]:
    """Extract acoustic metered mask and local matra period from rhythm_roll.npz + sam.json.

    Replaces the blind taal.json binary switch: verifies real tabla activity so opening
    unmetered singing and mid-track tabla dropouts become Alap, while active tabla past
    a stale taal.json end timestamp stays metered.
    """
    n_sec = max(1, int(math.ceil(duration)))
    perc_1s = np.zeros(n_sec, dtype=np.float32)
    dens_1s = np.zeros(n_sec, dtype=np.float32)
    matra_s = np.full(n_sec, np.nan, dtype=np.float32)

    sams = sorted(float(s["t"]) for s in sam_entries) if sam_entries else []

    # Interpolate local matra duration from sam.json entries
    if sam_entries:
        m_ts: list[float] = []
        m_vals: list[float] = []
        for s in sorted(sam_entries, key=lambda x: float(x["t"])):
            cyc = s.get("cycle_s")
            taal = str(s.get("taal") or "").lower()
            n_mat = TAAL_MATRAS.get(taal, 16)
            if cyc and float(cyc) > 0.5:
                m_ts.append(float(s["t"]))
                m_vals.append(float(cyc) / float(n_mat))
        if m_ts:
            t_grid = np.arange(n_sec, dtype=np.float64) + 0.5
            matra_s = np.interp(t_grid, np.asarray(m_ts), np.asarray(m_vals)).astype(np.float32)

    # Prior metered mask from taal_sections / sams (used as fallback or Sam-anchor)
    prior_metered = np.zeros(n_sec, dtype=bool)
    if taal_sections:
        for sec in taal_sections:
            s0 = max(0, int(sec.get("start") if sec.get("start") is not None else 0))
            s1 = min(n_sec, int(sec.get("end") if sec.get("end") is not None else n_sec))
            prior_metered[s0:s1] = True
    elif sams:
        prior_metered[max(0, int(sams[0]) - 2) :] = True

    if not rhythm_roll or "dha_score" not in rhythm_roll:
        return {
            "metered": prior_metered,
            "perc_energy": perc_1s,
            "stroke_density": dens_1s,
            "matra_s": matra_s,
        }

    rfps = float(rhythm_roll.get("fps", 100.0))
    dh = np.asarray(rhythm_roll["dha_score"], dtype=np.float32)
    df = np.asarray(rhythm_roll.get("dayan_flux", dh), dtype=np.float32)
    pe = np.asarray(rhythm_roll.get("perc_energy", dh), dtype=np.float32)
    n_r = min(dh.size, df.size, pe.size)
    if n_r < int(rfps):
        return {
            "metered": prior_metered,
            "perc_energy": perc_1s,
            "stroke_density": dens_1s,
            "matra_s": matra_s,
        }

    # 1-second impulsive tabla features (immune to steady tanpura/harmonium drones!)
    dha_sc_1s = np.zeros(n_sec, dtype=np.float32)
    dflux_1s = np.zeros(n_sec, dtype=np.float32)
    for b in range(n_sec):
        i0 = min(n_r - 1, int(round(b * rfps)))
        i1 = min(n_r, max(i0 + 1, int(round((b + 1) * rfps))))
        dha_sc_1s[b] = float(np.mean(dh[i0:i1]))
        dflux_1s[b] = float(np.mean(df[i0:i1]))
        perc_1s[b] = float(np.mean(pe[i0:i1]))

    # Resonant Dha/Dhin stroke rate per second (strongest acoustic separator of tabla vs alap!)
    dha_cnt_1s = np.zeros(n_sec, dtype=np.float32)
    st_t = np.asarray(rhythm_roll.get("stroke_t", []), dtype=np.float64)
    st_k = np.asarray(rhythm_roll.get("stroke_kind", []), dtype=np.int8)
    if st_t.size and st_k.size == st_t.size:
        dha_ts = st_t[st_k == KIND_DHA_DHIN]
        if dha_ts.size:
            b_idx = np.clip(dha_ts.astype(np.int32), 0, n_sec - 1)
            np.add.at(dha_cnt_1s, b_idx, 1.0)
    dens_1s = ndi.uniform_filter1d(dha_cnt_1s, size=9, mode="nearest").astype(np.float32)

    # Active-tabla reference measured over tracked Sam neighborhoods (or upper quartile)
    if sams:
        ref_mask = np.zeros(n_sec, dtype=bool)
        for ts_sam in sams:
            bi = int(round(ts_sam))
            ref_mask[max(0, bi - 4) : min(n_sec, bi + 5)] = True
    else:
        ref_mask = prior_metered if np.any(prior_metered) else np.ones(n_sec, dtype=bool)

    ref_dha_rate = float(np.median(dens_1s[ref_mask])) if np.any(ref_mask) else float(np.percentile(dens_1s, 75))
    ref_dha_sc = float(np.median(dha_sc_1s[ref_mask])) if np.any(ref_mask) else float(np.percentile(dha_sc_1s, 75))
    ref_dflux = float(np.median(dflux_1s[ref_mask])) if np.any(ref_mask) else float(np.percentile(dflux_1s, 75))

    # Acoustic tabla presence: requires resonant Dha strokes OR strong impulsive onset flux
    dha_sc_sm = ndi.uniform_filter1d(dha_sc_1s, size=7, mode="nearest")
    dflux_sm = ndi.uniform_filter1d(dflux_1s, size=7, mode="nearest")
    strong_dha = dens_1s >= max(0.08, 0.30 * ref_dha_rate)
    strong_flux = (dha_sc_sm >= max(0.18, 0.55 * ref_dha_sc)) & (dflux_sm >= max(0.16, 0.50 * ref_dflux))
    raw_active = strong_dha & (strong_flux | (dens_1s >= max(0.16, 0.50 * ref_dha_rate)))

    # Close brief <= 10s tabla rests; drop isolated < 6s bumps during unmetered alap
    ac_metered = ndi.binary_closing(raw_active, structure=np.ones(11, dtype=bool))
    ac_metered = ndi.binary_opening(ac_metered, structure=np.ones(6, dtype=bool))

    # Combine Sam cycle spans with acoustic tabla verification:
    # - Inside consecutive tracked Sams (normal avartan gap <= max(2.4 * cycle_s, 85s)),
    #   the taal IS turning (even across quiet vilambit Khali vibhags where no Dha falls
    #   for 20-30 s), so stay metered throughout the tracked avartan.
    # - In genuine multi-cycle inter-section breaks (gap > max(2.4 * cycle_s, 85s),
    #   e.g. Khamaj alap in Malkauns or inter-bandish alap in Raja Kale), verify tabla
    #   activity directly from rhythm_roll so unmetered vocal alaps become Alap.
    # - Before first Sam: unmetered Alap except a short tabla pickup (<= 10s) entering Sam 0.
    # - After last Sam: stay metered through the closing cycle (<= 1.1 * last_cycle_s)
    #   and any contiguous trailing acoustic tabla activity.
    if sams:
        metered = np.zeros(n_sec, dtype=bool)
        for idx_s in range(len(sams) - 1):
            a_sam, b_sam = sams[idx_s], sams[idx_s + 1]
            gap = b_sam - a_sam
            loc_cyc = float(sam_entries[idx_s].get("cycle_s") or 0.0) if idx_s < len(sam_entries) else 0.0
            max_gap = max(85.0, 2.4 * loc_cyc) if loc_cyc > 1.0 else 85.0
            s0 = max(0, int(math.floor(a_sam)))
            s1 = min(n_sec, int(math.ceil(b_sam)))
            if gap <= max_gap:
                metered[s0:s1] = True
            else:
                # Inter-section break: trust acoustic tabla (unmetered -> Alap)
                metered[s0:s1] = ac_metered[s0:s1]
        # Before first Sam: keep at most a short trailing tabla pickup (<= 10s) attached to first Sam
        first_b = max(0, int(math.floor(sams[0])) - 2)
        keep_from = first_b
        while keep_from > max(0, first_b - 10) and ac_metered[keep_from - 1]:
            keep_from -= 1
        metered[keep_from : min(n_sec, first_b + 3)] = True
        # After last Sam: cover closing phrase / trailing tabla (fixes false tail alap like Jasraj B 2703-2708)
        last_b = min(n_sec, int(math.ceil(sams[-1])))
        last_cyc = float(sam_entries[-1].get("cycle_s") or 12.0) if sam_entries else 12.0
        grace = int(min(25.0, max(8.0, 0.8 * last_cyc)))
        metered[max(0, last_b - 2) : min(n_sec, last_b + grace)] = True
        if last_b + grace < n_sec:
            tail = ac_metered[last_b + grace :]
            t_end = 0
            while t_end < tail.size and (tail[t_end] or (t_end < 6 and np.any(tail[t_end : min(tail.size, t_end + 4)]))):
                t_end += 1
            if t_end > 0:
                metered[last_b + grace : last_b + grace + t_end] = True
    else:
        metered = ac_metered

    return {
        "metered": metered,
        "perc_energy": perc_1s,
        "stroke_density": dens_1s,
        "matra_s": matra_s,
    }


# ---------------------------------------------------------------------------
# Micro-artistry detectors (meend, andolan, gamak, pakad, 3-modality tihai)
# ---------------------------------------------------------------------------

def detect_meends(contour: dict) -> list[dict]:
    """Detect silky, continuous, monotonic pitch glides >= 280 cents over 0.28..1.4s."""
    runs = contour.get("runs") or []
    step = float(contour.get("step", 0.01))
    out: list[dict] = []
    min_f = int(round(0.28 / step))
    max_f = int(round(1.40 / step))

    for t0, raw in runs:
        a = np.asarray(raw, dtype=np.float64)
        if a.size < min_f + 8:
            continue
        k = 7
        sm = np.convolve(a, np.ones(k) / k, mode="valid")
        off_t = t0 + (k // 2) * step
        diffs = np.diff(sm)
        i = 0
        n = sm.size
        while i < n - min_f:
            if abs(diffs[i]) < 1.2:
                i += 1
                continue
            sgn = 1.0 if diffs[i] > 0 else -1.0
            j = i + 1
            best_j = -1
            best_span = 0.0
            bad = 0.0
            while j < n and (j - i) <= max_f:
                d = diffs[j - 1] * sgn
                if d < -2.0:
                    bad += 1.0
                    if bad > max(4, int(0.14 * (j - i))):
                        break
                elif d < 0:
                    bad += 0.35
                span = (sm[j] - sm[i]) * sgn
                if (j - i) >= min_f and span >= 280.0:
                    dur_s = (j - i) * step
                    speed = span / dur_s
                    if 220.0 <= speed <= 1500.0 and span > best_span:
                        best_span = span
                        best_j = j
                j += 1
            if best_j > 0:
                s_t = off_t + i * step
                e_t = off_t + best_j * step
                if not out or s_t - out[-1]["end"] >= 0.75:
                    out.append({
                        "start": round(s_t, 2),
                        "end": round(e_t, 2),
                        "span_c": int(round(best_span)),
                        "dir": "up" if sgn > 0 else "down",
                    })
                i = best_j + 5
            else:
                i += 4
    return out


def _linear_detrend(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Subtract least-squares linear trend; returns (residual, total_slope_span)."""
    n = w.size
    x = np.arange(n, dtype=np.float64) - (n - 1) * 0.5
    denom = float(np.dot(x, x))
    w_mean = float(np.mean(w))
    slope = float(np.dot(x, w - w_mean)) / denom if denom > 0 else 0.0
    trend = w_mean + slope * x
    return w - trend, abs(slope * (n - 1))


def detect_andolans(contour: dict, notes: list[dict], perf: dict) -> list[dict]:
    """Detect slow, expressive microtonal oscillations (1.5..4.4 Hz, 28..95 cents) on andolit swaras."""
    runs = contour.get("runs") or []
    step = float(contour.get("step", 0.01))
    note_times = np.array([n["t"] for n in notes], dtype=np.float64)
    win = int(round(0.80 / step))
    hop = int(round(0.25 / step))
    raw_hits: list[dict] = []

    for t0, arr in runs:
        a = np.asarray(arr, dtype=np.float64)
        if a.size < win:
            continue
        for i in range(0, a.size - win + 1, hop):
            w = a[i : i + win]
            t_mid = t0 + (i + win * 0.5) * step
            rk = raga_at(t_mid, perf)
            allowed = ANDOLIT.get(rk)
            if not allowed:
                continue
            sw = _note_swara_at(notes, note_times, t_mid, tol=0.05)
            if not sw or sw not in allowed:
                continue
            dw, drift = _linear_detrend(w)
            if drift > 75.0:
                continue
            amp = float(np.percentile(dw, 95) - np.percentile(dw, 5))
            if not (28.0 <= amp <= 95.0):
                continue
            dw_s = np.convolve(dw, np.ones(5) / 5.0, mode="valid")
            zc = int(np.sum(np.diff(np.signbit(dw_s))))
            hz = zc / (2.0 * (dw_s.size * step))
            rms = float(np.sqrt(np.mean(dw_s * dw_s)))
            if 1.5 <= hz <= 4.4 and zc >= 3 and rms >= 8.5:
                raw_hits.append({
                    "start": round(t0 + i * step, 2),
                    "end": round(t0 + (i + win) * step, 2),
                    "swara": sw,
                })

    merged: list[dict] = []
    for h in raw_hits:
        if merged and h["swara"] == merged[-1]["swara"] and h["start"] <= merged[-1]["end"] + 0.35:
            merged[-1]["end"] = max(merged[-1]["end"], h["end"])
        else:
            merged.append(h)
    return [m for m in merged if m["end"] - m["start"] >= 0.55]


def detect_gamaks(contour: dict, env_arr: np.ndarray, env_step: float) -> list[dict]:
    """Detect heavy, rapid vocal oscillations (4.6..8.8 Hz, >=145c peak-to-peak, strong voice)."""
    runs = contour.get("runs") or []
    step = float(contour.get("step", 0.01))
    win = int(round(0.65 / step))
    hop = int(round(0.20 / step))
    env_thresh = float(np.percentile(env_arr[env_arr > 0.08], 55)) if env_arr.size and np.any(env_arr > 0.08) else 0.35
    raw_hits: list[dict] = []

    for t0, arr in runs:
        a = np.asarray(arr, dtype=np.float64)
        if a.size < win:
            continue
        for i in range(0, a.size - win + 1, hop):
            w = a[i : i + win]
            s_t = t0 + i * step
            e_t = s_t + win * step
            if _env_mean(env_arr, env_step, s_t, e_t) < env_thresh:
                continue
            dw, _ = _linear_detrend(w)
            amp = float(np.percentile(dw, 95) - np.percentile(dw, 5))
            if not (145.0 <= amp <= 380.0):
                continue
            dw_s = np.convolve(dw, np.ones(3) / 3.0, mode="valid")
            zc = int(np.sum(np.diff(np.signbit(dw_s))))
            hz = zc / (2.0 * (dw_s.size * step))
            rms = float(np.sqrt(np.mean(dw_s * dw_s)))
            if 4.6 <= hz <= 8.8 and zc >= 5 and rms >= 44.0:
                raw_hits.append({"start": round(s_t, 2), "end": round(e_t, 2), "depth_c": int(round(amp))})

    merged: list[dict] = []
    for h in raw_hits:
        if merged and h["start"] <= merged[-1]["end"] + 0.35:
            merged[-1]["end"] = max(merged[-1]["end"], h["end"])
            merged[-1]["depth_c"] = max(merged[-1]["depth_c"], h["depth_c"])
        else:
            merged.append(h)
    return [m for m in merged if m["end"] - m["start"] >= 0.70]


def detect_pakads(notes: list[dict], perf: dict) -> list[dict]:
    """Match authentic raga pakad motifs on deduplicated, connected note phrases."""
    seq: list[dict] = []
    for n in notes:
        if n["dur"] < 0.05:
            continue
        if seq and seq[-1]["swara"] == n["swara"] and n["t"] - (seq[-1]["t"] + seq[-1]["dur"]) <= 0.25:
            seq[-1] = {**seq[-1], "dur": (n["t"] + n["dur"]) - seq[-1]["t"]}
        else:
            seq.append({"t": n["t"], "dur": n["dur"], "swara": n["swara"]})

    out: list[dict] = []
    i = 0
    n_seq = len(seq)
    while i < n_seq:
        rk = raga_at(seq[i]["t"], perf)
        motifs = PAKADS.get(rk)
        if not motifs:
            i += 1
            continue
        matched = None
        for m in motifs:
            L = len(m)
            if i + L > n_seq:
                continue
            if all(seq[i + k]["swara"] == m[k] for k in range(L)):
                ok_gap = all(
                    seq[i + k + 1]["t"] - (seq[i + k]["t"] + seq[i + k]["dur"]) <= 0.60
                    for k in range(L - 1)
                )
                s_t = seq[i]["t"]
                e_t = seq[i + L - 1]["t"] + seq[i + L - 1]["dur"]
                if ok_gap and 0.45 <= (e_t - s_t) <= 8.5:
                    matched = (s_t, e_t, "-".join(m), L)
                    break
        if matched:
            s_t, e_t, phrase, L = matched
            if not out or s_t - out[-1]["end"] >= 3.5:
                out.append({"start": round(s_t, 2), "end": round(e_t, 2), "phrase": phrase})
            i += L - 1
        else:
            i += 1
    return out


def detect_tihais(
    contour: dict,
    env_arr: np.ndarray,
    env_step: float,
    sams: list[float] | list[dict],
    duration: float,
    *,
    phonetic_roll: dict | None = None,
    rhythm_roll: dict | None = None,
) -> list[dict]:
    """Detect 3-fold melodic, bol (phonetic), and rhythmic tihais resolving onto Sam
    or a mukhda pickup before Sam — 100% automated, zero manual overrides."""
    if not sams:
        return []
    sam_pairs: list[tuple[float, float]] = []
    for s in sams:
        if isinstance(s, dict):
            sam_pairs.append((float(s["t"]), float(s.get("cycle_s") or 0.0)))
        else:
            sam_pairs.append((float(s), 0.0))

    fps = 20.0
    n_grid = int(math.ceil(duration * fps)) + 2

    # 1. Pitch contour grid @ 20 Hz
    has_pitch = bool(contour and contour.get("runs"))
    pitch = np.full(n_grid, np.nan, dtype=np.float32)
    if has_pitch:
        c_step = max(1e-4, float(contour.get("step", 0.01)))
        dt_g = 1.0 / fps
        for t0_raw, arr in contour["runs"]:
            a = np.asarray(arr, dtype=np.float32)
            if a.size == 0:
                continue
            t0 = float(t0_raw)
            t1 = t0 + (a.size - 1) * c_step
            i0 = max(0, int(math.ceil((t0 - 0.5 * c_step) / dt_g)))
            i1 = min(n_grid - 1, int(math.floor((t1 + 0.5 * c_step) / dt_g)))
            if i1 < i0:
                continue
            t_bins = np.arange(i0, i1 + 1, dtype=np.float64) * dt_g
            k = np.clip(np.round((t_bins - t0) / c_step).astype(int), 0, a.size - 1)
            pitch[i0 : i1 + 1] = a[k]

    # 2. Phonetic posterior matrix @ 20 Hz (for bol tihais like 'maula jaane x3', 'begun gun ga x3', 'kaise x3')
    phon_mat: np.ndarray | None = None
    phon_act: np.ndarray | None = None
    if phonetic_roll and "log_probs" in phonetic_roll:
        lp = np.asarray(phonetic_roll["log_probs"], dtype=np.float32)
        p_fps = float(phonetic_roll.get("fps", 50.0))
        if lp.ndim == 2 and lp.shape[0] >= 20:
            p_nb = 1.0 - np.exp(np.clip(lp[:, 0], -10.0, 0.0))
            act = np.clip((p_nb - 0.10) / 0.30, 0.0, 1.0)
            pr = np.exp(np.clip(lp[:, 1:], -12.0, 0.0)) * act[:, None]
            sig_f = max(1.0, 0.05 * p_fps)
            pr = ndi.gaussian_filter1d(pr, sigma=sig_f, axis=0)
            # Max-pool activity across each 20 Hz bin so 1-2 frame CTC consonant spikes aren't aliased away
            act_p = ndi.maximum_filter1d(act, size=max(3, int(round(p_fps / fps)) + 1))
            # Resample onto uniform 20 Hz grid and subtract 16 s local baseline so shared
            # bol energy across the 3 pulses is preserved (unlike 3-pulse mean subtraction).
            t_grid = np.arange(n_grid, dtype=np.float64) / fps
            src_idx = np.clip(np.round(t_grid * p_fps).astype(np.int32), 0, lp.shape[0] - 1)
            pm_raw = pr[src_idx].astype(np.float32)
            base_w = min(pm_raw.shape[0], max(40, int(round(16.0 * fps))))
            pm_base = ndi.uniform_filter1d(pm_raw, size=base_w, axis=0, mode="nearest")
            phon_mat = (pm_raw - pm_base).astype(np.float32)
            phon_act = act_p[src_idx].astype(np.float32)

    # 3. Rhythm stroke-flux curve @ 20 Hz (for tabla/rhythmic corroboration)
    rhy_vec: np.ndarray | None = None
    if rhythm_roll and "dha_score" in rhythm_roll and "dayan_flux" in rhythm_roll:
        r_fps = float(rhythm_roll.get("fps", 100.0))
        rc = (
            np.asarray(rhythm_roll["dha_score"], dtype=np.float32)
            + 0.5 * np.asarray(rhythm_roll["dayan_flux"], dtype=np.float32)
        )
        rc = ndi.gaussian_filter1d(rc, sigma=max(1.0, 0.04 * r_fps))
        t_grid = np.arange(n_grid, dtype=np.float64) / fps
        r_idx = np.clip(np.round(t_grid * r_fps).astype(np.int32), 0, rc.size - 1)
        rhy_vec = rc[r_idx].astype(np.float32)

    def _pitch_corr(s1: np.ndarray, s2: np.ndarray) -> float:
        valid = np.isfinite(s1) & np.isfinite(s2)
        if valid.mean() < 0.55:
            return 0.0
        v1, v2 = s1[valid], s2[valid]
        if float(np.std(v1)) < 65.0 or float(np.std(v2)) < 65.0:
            return 0.0
        # Reject monotonic glides/ramps split into 3 pieces (same slope, shifting pitch register!)
        if abs(float(np.mean(v1)) - float(np.mean(v2))) > 140.0:
            return 0.0
        a = v1 - np.mean(v1)
        b = v2 - np.mean(v2)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-3 or nb < 1e-3:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _phon_3fold(i0: int, i1: int, i2: int, Lc: int) -> tuple[float, float, float, float]:
        if phon_mat is None or phon_act is None or i0 < 0 or i2 + Lc >= n_grid or Lc < 8:
            return 0.0, 0.0, 0.0, 0.0
        # Require peak phonetic activity in every pulse (handles Damdar tihais with rests!)
        if min(
            float(phon_act[i0 : i0 + Lc].max()),
            float(phon_act[i1 : i1 + Lc].max()),
            float(phon_act[i2 : i2 + Lc].max()),
        ) < 0.32:
            return 0.0, 0.0, 0.0, 0.0
        if min(
            int((phon_act[i0 : i0 + Lc] > 0.14).sum()),
            int((phon_act[i1 : i1 + Lc] > 0.14).sum()),
            int((phon_act[i2 : i2 + Lc] > 0.14).sum()),
        ) < 2:
            return 0.0, 0.0, 0.0, 0.0
        m1 = phon_mat[i0 : i0 + Lc].ravel()
        m2 = phon_mat[i1 : i1 + Lc].ravel()
        m3 = phon_mat[i2 : i2 + Lc].ravel()
        n1, n2, n3 = float(np.linalg.norm(m1)), float(np.linalg.norm(m2)), float(np.linalg.norm(m3))
        if min(n1, n2, n3) < 0.010 * math.sqrt(Lc):
            return 0.0, 0.0, 0.0, 0.0
        # Energy balance across the 3 pulses
        n_mean = (n1 + n2 + n3) / 3.0
        if min(n1, n2, n3) < 0.38 * n_mean:
            return 0.0, 0.0, 0.0, 0.0
        c12 = float(np.dot(m1, m2) / (n1 * n2))
        c23 = float(np.dot(m2, m3) / (n2 * n3))
        c13 = float(np.dot(m1, m3) / (n1 * n3))
        return min(c12, c23, c13), c12, c23, c13

    def _rhy_3fold(i0: int, i1: int, i2: int, i3: int) -> float:
        if rhy_vec is None:
            return 0.0
        r1 = rhy_vec[i0:i1] - float(np.mean(rhy_vec[i0:i1]))
        r2 = rhy_vec[i1:i2] - float(np.mean(rhy_vec[i1:i2]))
        r3 = rhy_vec[i2:i3] - float(np.mean(rhy_vec[i2:i3]))
        n1, n2, n3 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2)), float(np.linalg.norm(r3))
        if min(n1, n2, n3) < 1e-3:
            return 0.0
        return min(
            float(np.dot(r1, r2) / (n1 * n2)),
            float(np.dot(r2, r3) / (n2 * n3)),
            float(np.dot(r1, r3) / (n1 * n3)),
        )

    out: list[dict] = []
    for t_sam, cyc_s in sam_pairs:
        if t_sam < 6.0:
            continue
        best = None
        # Direct Sam landings (+0.15s, -0.15s) plus mukhda-pickup landings for slow/madhya cycles
        end_offsets: list[tuple[float, bool]] = [(0.15, False)]
        if phon_mat is not None:
            end_offsets.append((-0.15, False))
            if cyc_s >= 14.0:
                for pre in (-1.0, -1.4, -1.8, -2.2):
                    end_offsets.append((pre, True))

        for off_s, is_pickup in end_offsets:
            t3_end = t_sam + off_s
            p_max_ms = 2800 if is_pickup else 4050
            for p_ms in range(650, p_max_ms, 50):
                P = p_ms / 1000.0
                L = int(round(P * fps))
                if L < 10:
                    continue
                i3 = int(round(t3_end * fps))
                i0 = i3 - 3 * L
                i1 = i0 + L
                i2 = i1 + L
                if i0 < 0 or i3 >= n_grid:
                    continue
                t0 = i0 / fps

                # Pitch 3-fold correlation (canonical direct Sam landing only)
                p_score = 0.0
                p12 = p23 = p13 = 0.0
                if has_pitch and not is_pickup and off_s > 0.0:
                    p12 = _pitch_corr(pitch[i0:i1], pitch[i1:i2])
                    if p12 >= 0.25:
                        p23 = _pitch_corr(pitch[i1:i2], pitch[i2:i3])
                        if p23 >= 0.25:
                            p13 = _pitch_corr(pitch[i0:i1], pitch[i2:i3])
                            p_score = min(p12, p23, p13)

                # Phonetic 3-fold correlation: check both full-period and 78%-trimmed phrase
                # (since pulse 3 lands on Sam with no trailing dam/rest!)
                ph_score = 0.0
                ph_t0 = t0
                if phon_mat is not None:
                    sc_full, _, _, _ = _phon_3fold(i0, i1, i2, L)
                    ph_score = sc_full
                    Lc = max(10, int(round(0.78 * L)))
                    j2 = i3 - Lc
                    j1 = j2 - L
                    j0 = j1 - L
                    sc_trim, _, _, _ = _phon_3fold(j0, j1, j2, Lc)
                    if sc_trim > ph_score:
                        ph_score = sc_trim
                        ph_t0 = j0 / fps

                # Decision criteria (strict on pickup landings to avoid false positives)
                ok = False
                mods: list[str] = []
                comb = 0.0
                use_t0 = t0
                if not is_pickup:
                    if p12 >= 0.72 and p23 >= 0.72 and p13 >= 0.65:
                        ok = True
                        mods.append("pitch")
                        comb = max(comb, p_score)
                    if ph_score >= 0.49 or (ph_score >= 0.44 and p_score >= 0.30):
                        ok = True
                        mods.append("phonetic")
                        if ph_score >= comb:
                            use_t0 = ph_t0
                        comb = max(comb, ph_score)
                    if not ok and p_score >= 0.45 and ph_score >= 0.38:
                        r_sc = _rhy_3fold(i0, i1, i2, i3)
                        fuse = 0.55 * p_score + 0.55 * ph_score + 0.15 * max(0.0, r_sc)
                        if fuse >= 0.66:
                            ok = True
                            mods = ["pitch", "phonetic"] + (["rhythm"] if r_sc >= 0.45 else [])
                            comb = min(1.0, fuse)
                else:
                    # Vilambit/madhya mukhda-pickup bol tihai (e.g. 'kaise x3' into pickup -> Sam)
                    if ph_score >= 0.46 or (ph_score >= 0.42 and p_score >= 0.35):
                        ok = True
                        mods = ["phonetic"] + (["pitch"] if p_score >= 0.35 else [])
                        comb = max(ph_score, 0.5 * (ph_score + p_score))
                        use_t0 = ph_t0

                if ok:
                    if rhy_vec is not None and "rhythm" not in mods:
                        if _rhy_3fold(i0, i1, i2, i3) >= 0.50:
                            mods.append("rhythm")
                    # Slight preference for direct Sam landing over pickup when scores tie
                    rank = comb + (0.04 if not is_pickup else 0.0)
                    t_end_cand = max(t3_end, t_sam + 0.15) if is_pickup else max(t3_end, t_sam + 0.15)
                    if best is None or rank > best[0]:
                        best = (rank, comb, P, use_t0, t_end_cand, mods)

        if best is not None:
            _, score, P, t0, t_end, mods = best
            if not out or t0 >= out[-1]["end"] - 0.5:
                out.append({
                    "start": round(t0, 2),
                    "end": round(t_end, 2),
                    "sam": round(t_sam, 3),
                    "period_s": round(P, 2),
                    "pulses": [round(t0, 2), round(t0 + P, 2), round(t0 + 2.0 * P, 2)],
                    "score": round(score, 3),
                    "modalities": mods,
                })
    return out


# ---------------------------------------------------------------------------
# Zero-override 3-modality Viterbi macro-phase decoder
# ---------------------------------------------------------------------------

def _viterbi_decode(
    scores: np.ndarray,
    switch_penalty: float = 3.4,
    boundary_mask: np.ndarray | None = None,
    boundary_penalty: float = 1.6,
) -> np.ndarray:
    """Decode optimal smooth state sequence maximizing sum(scores[t, s]) - penalty * switches.

    When `boundary_mask` (Layer-2 breath/utterance edges) is provided, transitions at real
    breath boundaries use the nimbler `boundary_penalty`, keeping intra-breath segments smooth
    while snapping phase changes cleanly to musical phrase edges.
    """
    T, K = scores.shape
    dp = np.empty((T, K), dtype=np.float64)
    ptr = np.zeros((T, K), dtype=np.int8)
    dp[0] = scores[0]
    pen_mid = np.full((K, K), switch_penalty, dtype=np.float64)
    np.fill_diagonal(pen_mid, 0.0)
    pen_mid[0, :] = 1.8
    pen_mid[:, 0] = 1.8
    pen_mid[0, 0] = 0.0

    pen_edge = np.full((K, K), boundary_penalty, dtype=np.float64)
    np.fill_diagonal(pen_edge, 0.0)
    pen_edge[0, :] = 1.4
    pen_edge[:, 0] = 1.4
    pen_edge[0, 0] = 0.0

    has_b = boundary_mask is not None and boundary_mask.size >= T
    for t in range(1, T):
        pen = pen_edge if (has_b and bool(boundary_mask[t])) else pen_mid
        cand = dp[t - 1][:, None] - pen
        best_prev = cand.argmax(axis=0)
        ptr[t] = best_prev
        dp[t] = scores[t] + cand[best_prev, np.arange(K)]
    path = np.zeros(T, dtype=np.int8)
    path[T - 1] = int(dp[T - 1].argmax())
    for t in range(T - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]
    return path


def extract_utterance_priors(
    utterance_roll: dict | None,
    duration: float,
) -> dict[str, np.ndarray]:
    """Convert Layer-2 breath-segmented utterance roll into per-second phase priors.

    Reads ONLY acoustic/mode fields of utterance_roll (never `phase`) so there is
    zero circularity with expression.json.
    """
    n_sec = max(1, int(math.ceil(duration)))
    utt_edge = np.zeros(n_sec, dtype=bool)
    utt_sargam = np.zeros(n_sec, dtype=np.float32)
    utt_bol_guard = np.zeros(n_sec, dtype=np.float32)
    utt_bol_alap = np.zeros(n_sec, dtype=np.float32)
    utt_bol_taan = np.zeros(n_sec, dtype=np.float32)

    if not utterance_roll or not utterance_roll.get("utterances"):
        return {
            "utt_edge": utt_edge,
            "utt_sargam": utt_sargam,
            "utt_bol_guard": utt_bol_guard,
            "utt_bol_alap": utt_bol_alap,
            "utt_bol_taan": utt_bol_taan,
            "has_l2": np.array(0, dtype=np.int8),
        }

    utts = utterance_roll["utterances"]

    for u in utts:
        a = float(u["start"])
        b = float(u["end"])
        dur = max(0.0, b - a)
        i0 = max(0, min(n_sec - 1, int(math.floor(a))))
        i1 = max(i0 + 1, min(n_sec, int(math.ceil(b))))
        utt_edge[i0] = True
        if i1 < n_sec:
            utt_edge[i1] = True

        mode = str(u.get("mode") or "")
        conf = float(u.get("mode_conf", 0.5))
        pm = u.get("phonetic_metrics") or {}
        sync = float(pm.get("sync", 1.0))
        s_sh = float(pm.get("s_share", 0.5))
        cons_s = float(pm.get("cons_s", 0.0))
        ou = float(pm.get("ou", 0.0))

        # 1. Utterance-level Sargam boost (whole breath confirmed sargam)
        if mode == "sargam" and conf >= 0.72 and dur >= 1.2:
            boost = 1.4 + 0.8 * min(1.0, (conf - 0.72) / 0.24)
            utt_sargam[i0:i1] = np.maximum(utt_sargam[i0:i1], boost)

        # 2. Utterance-level Bol anti-Sargam guard (prevents sliding-window bleed into bandish breaths,
        #    including lyrics whose consonants incidentally correlate with raga swaras like Malkauns "Man samajh")
        b_info = u.get("bandish")
        has_verified_bandish = isinstance(b_info, dict) and float(b_info.get("score", 0.0)) >= 0.30
        if mode == "bol" and conf >= 0.74 and (
            (sync < 1.28 and (s_sh < 0.65 or ou >= 0.08 or b_info))
            or has_verified_bandish
            or (conf >= 0.80 and ou >= 0.11)
        ):
            guard = 3.2 if has_verified_bandish else (2.2 if (conf >= 0.80 and ou >= 0.11) else 1.8)
            utt_bol_guard[i0:i1] = np.maximum(utt_bol_guard[i0:i1], guard)

        # 3. Bol-Alap candidate score (sustained word-bearing elaboration utterance)
        if mode == "bol" and conf >= 0.75 and cons_s >= 1.50 and dur >= 1.8:
            utt_bol_alap[i0:i1] = np.maximum(utt_bol_alap[i0:i1], min(0.96, conf))

        # 4. Utterance-level Bol-Taan corroboration
        if mode == "bol" and conf >= 0.74 and cons_s >= 1.80 and (ou >= 0.08 or s_sh < 0.68):
            utt_bol_taan[i0:i1] = np.maximum(utt_bol_taan[i0:i1], conf)

    return {
        "utt_edge": utt_edge,
        "utt_sargam": utt_sargam,
        "utt_bol_guard": utt_bol_guard,
        "utt_bol_alap": utt_bol_alap,
        "utt_bol_taan": utt_bol_taan,
        "has_l2": np.array(1, dtype=np.int8),
    }


def _softmax_conf(scores: np.ndarray, path: np.ndarray) -> np.ndarray:
    mx = scores.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(scores - mx, -30.0, 0.0))
    probs = ex / np.maximum(1e-9, ex.sum(axis=1, keepdims=True))
    return probs[np.arange(len(path)), path].astype(np.float32)


def _mukhda_line_idx(sec: dict) -> int:
    """Return which index in `sec['sthayi']` matches `sec['mukhda']` (usually 0)."""
    import re
    sthayi_raw = sec.get("sthayi") or []
    if len(sthayi_raw) <= 1:
        return 0
    _toks = lambda s: set(re.sub(r"[^a-z\s]", " ", str(s or "").lower()).split())
    mk_ws = _toks(sec.get("mukhda") or sec.get("spot_bol") or "")
    if not mk_ws:
        return 0
    best_idx, best_ov = 0, -1.0
    for idx, item in enumerate(sthayi_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        ws = _toks(txt)
        if not ws:
            continue
        ov = len(mk_ws & ws) / max(1, len(mk_ws))
        if ov > best_ov:
            best_ov = ov
            best_idx = idx
    return best_idx


def bandish_word_ranges(d: Path) -> tuple[list[tuple[float, float, float]], list[tuple[float, float]]]:
    """Return (bandish_occurrences_with_score, tarana_sections) from automated bandish.json only.

    Promotes Sam-anchored Mukhdas (`occurrences`) and non-Mukhda bandish lines (`antara`,
    second `sthayi` lines) to `Bandish`. Mid-cycle Mukhda-word fragments (`sthayi[mukhda_idx]`
    with `sam is None`) are excluded here because singing Mukhda words away from Sam is
    Bol-Alap or Bol-Taan, not a Mukhda return; see `mid_cycle_mukhda_ranges()`.
    """
    occ: list[tuple[float, float, float]] = []
    tarana: list[tuple[float, float]] = []
    bp = d / "bandish.json"
    if not bp.exists():
        return occ, tarana
    for sec in json.loads(bp.read_text()).get("sections", []):
        if sec.get("kind") == "tarana":
            tarana.append((float(sec["start"]), float(sec["end"])))
        mk_idx = _mukhda_line_idx(sec)
        for o in sec.get("occurrences", []):
            # Every `occurrences` entry is already 2-modality + Layer-2 verified per section
            # (including slow Vilambit mukhdas whose raw MMS_FA score is 0.21..0.35).
            occ.append((float(o["start"]), float(o["end"]), max(0.38, float(o.get("score", 0.4)))))
        for lo in sec.get("line_occurrences", []):
            if float(lo.get("score", 0.0)) < 0.36:
                continue
            is_mid_mukhda = (
                lo.get("sam") is None
                and lo.get("part", "sthayi") == "sthayi"
                and int(lo.get("line_idx", 0)) == mk_idx
            )
            if not is_mid_mukhda:
                occ.append((float(lo["start"]), float(lo["end"]), float(lo.get("score", 0.4))))
    return occ, tarana


def mid_cycle_mukhda_ranges(d: Path) -> list[tuple[float, float, float]]:
    """Return mid-cycle (`sam is None`) Mukhda-word matches for Bol-Alap / Bol-Taan evidence."""
    out: list[tuple[float, float, float]] = []
    bp = d / "bandish.json"
    if not bp.exists():
        return out
    for sec in json.loads(bp.read_text()).get("sections", []):
        if sec.get("kind") == "tarana":
            continue
        mk_idx = _mukhda_line_idx(sec)
        for lo in sec.get("line_occurrences", []):
            sc = float(lo.get("score", 0.0))
            if sc < 0.36:
                continue
            if (
                lo.get("sam") is None
                and lo.get("part", "sthayi") == "sthayi"
                and int(lo.get("line_idx", 0)) == mk_idx
            ):
                out.append((float(lo["start"]), float(lo["end"]), sc))
    return out


def detect_phases(
    perf: dict,
    sams: list[float] | list[dict],
    taal_sections: list[dict],
    phonetic: dict[str, np.ndarray],
    duration: float,
    *,
    rhythm: dict[str, np.ndarray] | None = None,
    contour_feat: dict[str, np.ndarray] | None = None,
    utterance_priors: dict[str, np.ndarray] | None = None,
    bandish_words: list[tuple[float, float]] | list[tuple[float, float, float]] | None = None,
    tarana_ranges: list[tuple[float, float]] | None = None,
    sahitya: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Build smooth, non-flickering macro phases via 3-modality Viterbi decoding.

    Zero human overrides: uses pitch contour kinematics, full-track phonetic roll
    (including unbiased pitch-synchronized swara-consonant likelihood), and acoustic
    rhythm-roll metered/laya features. Backward-compatible with simple synthetic
    `phonetic` dicts (sargam_pulses/other_pulses/match_pulses) for unit tests.
    """
    n_sec = max(1, int(math.ceil(duration)))
    cf = contour_feat if contour_feat is not None else extract_contour_features(perf, duration)
    voiced_s = cf["voiced_s"]
    taar_s = cf["taar_s"]
    taar_calm_s = cf["taar_calm_s"]
    min_c = cf["min_c"]
    max_c = cf["max_c"]
    vel_c = cf["vel_c"]
    trans_cnt = cf["trans_cnt"]

    # Normalize sams into float list and sam_entries
    sam_entries: list[dict] = []
    sam_ts: list[float] = []
    for s in sams or []:
        if isinstance(s, dict):
            sam_entries.append(s)
            sam_ts.append(float(s["t"]))
        else:
            sam_entries.append({"t": float(s)})
            sam_ts.append(float(s))

    if rhythm is not None and "metered" in rhythm:
        metered = np.asarray(rhythm["metered"], dtype=bool)
        matra_s = np.asarray(rhythm.get("matra_s", np.full(n_sec, np.nan, dtype=np.float32)), dtype=np.float32)
    else:
        rf = extract_rhythm_features(None, sam_entries, taal_sections, duration)
        metered = rf["metered"]
        matra_s = rf["matra_s"]

    def _arr(key: str, default: float = 0.0) -> np.ndarray:
        a = phonetic.get(key)
        if a is None:
            return np.full(n_sec, default, dtype=np.float32)
        arr = np.asarray(a, dtype=np.float32)
        if arr.size < n_sec:
            arr = np.pad(arr, (0, n_sec - arr.size), constant_values=default)
        return arr[:n_sec]

    has_roll = bool(int(np.asarray(phonetic.get("has_roll", 0)).item())) if "has_roll" in phonetic else False
    sp = _arr("sargam_pulses")
    op = _arr("other_pulses")
    mp = _arr("match_pulses")
    exp_m = _arr("exp_mass")
    null_m = _arr("null_mass")
    vowel_a = _arr("vowel_a_frac")
    ou_v = _arr("ou_vowel_frac")
    hard_oth = _arr("hard_other_frac")
    cons_rate = _arr("cons_rate")
    mukhda_sim = _arr("mukhda_sim")

    # Automated word/tarana masks (bandish.json occurrences + tarana; optional `sahitya` kwarg for compat)
    word_spans = list(bandish_words or []) + list(sahitya or [])
    words_mask = np.zeros(n_sec, dtype=bool)
    for item in word_spans:
        a, b = float(item[0]), float(item[1])
        words_mask[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    tarana_mask = np.zeros(n_sec, dtype=bool)
    for a, b in tarana_ranges or []:
        tarana_mask[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    # Layer-2 utterance priors (optional: zero-cost fallback when not provided)
    has_l2 = bool(
        utterance_priors is not None
        and int(np.asarray(utterance_priors.get("has_l2", 0)).item())
    )
    utt_edge = np.asarray(utterance_priors["utt_edge"], dtype=bool)[:n_sec] if has_l2 else None
    utt_sargam = np.asarray(utterance_priors["utt_sargam"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)
    utt_bol_guard = np.asarray(utterance_priors["utt_bol_guard"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)

    # Recording-adaptive phonetic baseline for softer/legato vocalists (computed on metered voiced seconds)
    mv_mask = metered & (voiced_s >= 0.30)
    if has_roll and np.any(mv_mask):
        rec_med_hit = float(np.median(exp_m[mv_mask]))
        rec_p75_hit = float(np.percentile(exp_m[mv_mask], 75))
    else:
        rec_med_hit = 0.10
        rec_p75_hit = 0.20

    # Score matrix (n_sec, 5): [0=alap, 1=vistar, 2=sargam, 3=taan, 4=taar]
    scores = np.full((n_sec, 5), -5.0, dtype=np.float64)
    active_voice = np.zeros(n_sec, dtype=bool)

    for t in range(n_sec):
        lo = max(0, t - 2)
        hi = min(n_sec, t + 3)
        w = max(1, hi - lo)
        # Wider 7s context for phonetic sync stability (reduces 1-second variance)
        plo = max(0, t - 3)
        phi = min(n_sec, t + 4)
        pw = max(1, phi - plo)

        v_mean = float(np.mean(voiced_s[lo:hi]))
        if v_mean < 0.22:
            # Neutral during silence so Viterbi does not create spurious switches
            scores[t] = 0.0
            continue
        active_voice[t] = True

        # --- State 0: Alap ---
        if not metered[t]:
            scores[t, 0] = 10.0
            scores[t, 1:] = -10.0
            continue
        scores[t, 0] = -15.0

        # Kinematic features (contour-based, invariant to phase_notes)
        tr = float(np.mean(trans_cnt[lo:hi]))
        vc = float(np.sum(vel_c[lo:hi] * voiced_s[lo:hi]) / max(0.1, float(np.sum(voiced_s[lo:hi]))))
        valid_lo = min_c[lo:hi]
        valid_hi = max_c[lo:hi]
        has_p = valid_hi > -1e8
        span_c = float(np.max(valid_hi[has_p]) - np.min(valid_lo[has_p])) if np.any(has_p) else 0.0

        # Laya-aware speed bonus (dugun/chaugun in vilambit vs routine phrasing in drut)
        ms = float(matra_s[t])
        is_vilambit = math.isfinite(ms) and ms >= 1.8
        is_drut = math.isfinite(ms) and ms <= 0.55

        # Composite speed index calibrated to empirical contour distributions:
        # Vistar: tr p50=4..7.5/s, vel p50=625..1300 c/s -> speed_idx ~ 0.35..0.75
        # Taan:   tr p50=9..13/s,  vel p50=2100..3600 c/s -> speed_idx ~ 1.00..1.70
        tr_eff = tr * (1.08 if is_vilambit else 0.94 if is_drut else 1.0)
        speed_idx = 0.45 * (tr_eff / 10.0) + 0.55 * (vc / 1950.0)

        # --- State 1: Vistar (calm metered elaboration) ---
        vistar_sc = 1.75 - 3.0 * max(0.0, speed_idx - 0.86)
        if span_c < 420.0 and tr < 10.0:
            vistar_sc += 0.7
        scores[t, 1] = vistar_sc

        # --- State 4: Taar Saptak (sustained upper-octave dwell, not passing high taans) ---
        taar_sum = float(np.sum(taar_s[lo:hi]))
        taar_frac = taar_sum / max(0.2, float(np.sum(voiced_s[lo:hi])))
        taar_calm_frac = float(np.sum(taar_calm_s[lo:hi])) / max(0.15, taar_sum) if taar_sum > 0 else 0.0
        if taar_frac >= 0.52 and taar_sum >= 1.35:
            # Prefer Taar Saptak when calm/sustained; let fast upper-octave taan/sargam win when rapid
            calm_bonus = 2.6 * taar_calm_frac - 2.2 * max(0.0, speed_idx - 1.05)
            scores[t, 4] = 1.4 + 3.2 * (taar_frac - 0.50) + calm_bonus
        else:
            scores[t, 4] = -4.0

        # --- State 2: Sargam (zero-override pitch-synchronized phonetic + phonotactic evidence) ---
        sp_w = float(np.sum(sp[lo:hi]))
        op_w = float(np.sum(op[lo:hi]))
        mp_w = float(np.sum(mp[lo:hi]))
        sp_rate = sp_w / w
        mp_rate = mp_w / w
        s_share = sp_w / max(1.0, sp_w + op_w)
        m_rate = mp_w / max(1.0, sp_w)

        if tarana_mask[t]:
            sargam_sc = -12.0
        elif has_roll:
            exp_w = float(np.sum(exp_m[plo:phi]))
            null_w = float(np.sum(null_m[plo:phi]))
            hit_rate = exp_w / pw
            # Shrink ratio toward 1.0 with pseudocount 0.35 so 1 stray syllable cannot explode
            sync_ratio = (exp_w + 0.35) / (null_w + 0.35)
            ou_mean = float(np.mean(ou_v[plo:phi]))
            ho_mean = float(np.mean(hard_oth[plo:phi]))
            a_mean = float(np.mean(vowel_a[plo:phi]))
            c_mean = float(np.mean(cons_rate[plo:phi]))
            mk_sim = float(mukhda_sim[t])

            # Primary signal: sustained pitch-synchronized swara-consonant match
            # Genuine Sargam has BOTH elevated sync_ratio AND real matched density,
            # with sargam consonants dominating non-sargam consonants (s_share >= 0.60
            # unless matched swara pulse rate is very high >= 1.05/s).
            # Slow vilambit Sargam holds swaras longer (lower pulses/s) but has crisp
            # pitch-sync (>=1.48), s_share >= 0.65, and clean vowels (ou <= 0.06).
            sync_ev = 0.0
            l2_sarg_ok = (
                (float(utt_sargam[t]) >= 2.00 and sync_ratio >= 1.80 and ou_mean <= 0.05)
                or (float(utt_sargam[t]) >= 1.60 and s_share >= 0.95 and sync_ratio >= 1.35 and ou_mean <= 0.15)
                or (float(utt_sargam[t]) >= 1.65 and float(utt_bol_guard[t]) < 1.0 and s_share >= 0.65 and sync_ratio >= 1.35 and ou_mean <= 0.13)
            )
            s_share_ok = (s_share >= 0.60) or (mp_rate >= 1.05) or l2_sarg_ok
            has_density = (
                ((sp_rate >= 0.70) and (hit_rate >= 0.36 or mp_rate >= 0.65) and s_share_ok and ou_mean <= 0.20)
                or (l2_sarg_ok and (sp_rate >= 0.40) and (hit_rate >= 0.20 or mp_rate >= 0.40))
            )
            has_slow_sargam = (
                (is_vilambit or tr < 6.0)
                and sp_rate >= 0.45
                and hit_rate >= 0.24
                and sync_ratio >= 1.48
                and s_share >= 0.65
                and ou_mean <= 0.06
                and ho_mean <= 0.24
            )
            if (sync_ratio >= 1.35 and has_density) or has_slow_sargam:
                sync_ev = (
                    2.8 * min(2.4, sync_ratio - 1.25)
                    + 2.4 * min(1.6, hit_rate / max(0.32, 1.3 * rec_p75_hit))
                )
            elif sync_ratio < 1.18 or not (has_density or has_slow_sargam):
                # Insufficient synchronized swara articulation -> reject stray bandish words
                sync_ev = -2.4

            # Secondary corroboration: discrete pulse match + Sargam phonotactics
            pulse_ev = 0.0
            if sp_rate >= 0.85 and s_share >= 0.62 and mp_rate >= 0.65 and m_rate >= 0.34:
                pulse_ev = 1.4 * min(1.6, mp_rate) + 1.3 * (m_rate - 0.30)

            # Phonotactic penalties (bandish lyrics have o/u vowels, non-sargam consonants & low s_share)
            pen_ou = 8.0 * max(0.0, ou_mean - 0.075) + 18.0 * max(0.0, ou_mean - 0.19)
            pen_ho = 4.5 * max(0.0, ho_mean - 0.25)
            pen_sh = 5.0 * max(0.0, 0.58 - s_share) if mp_rate < 1.05 else 0.0
            # Local mukhda / bandish word penalty (only on exact word seconds)
            pen_word = 0.0
            if words_mask[t]:
                pen_word += 4.2
            if mk_sim >= 0.42:
                pen_word += 3.2 * (mk_sim - 0.38)

            # Pure aakaar penalty (no consonants at all)
            pen_aakaar = 2.2 if (hit_rate < 0.16 and sp_rate < 0.45 and c_mean < 1.0) else 0.0
            cv_bonus = 0.45 if (0.14 <= a_mean <= 0.52 and ou_mean <= 0.06 and ho_mean <= 0.22 and has_density) else 0.0

            # Layer-2 phrase-level Sargam boost & Bandish-utterance seam guard
            l2_term = float(utt_sargam[t]) - float(utt_bol_guard[t])

            sargam_sc = -1.7 + sync_ev + pulse_ev + cv_bonus + l2_term - pen_ou - pen_ho - pen_sh - pen_word - pen_aakaar
        else:
            # Lightweight fallback for synthetic unit tests using legacy 4-key phonetic dicts
            if words_mask[t]:
                sargam_sc = -8.0
            elif (
                (sp_rate >= 1.00 and s_share >= 0.65 and tr >= 6.5)
                or (sp_rate >= 0.55 and s_share >= 0.80 and tr >= 7.5)
                or (sp_rate >= 0.70 and s_share >= 0.58 and m_rate >= 0.20 and tr >= 6.0)
            ):
                sargam_sc = 4.5
            else:
                sargam_sc = -3.0
        scores[t, 2] = sargam_sc

        # --- State 3: Taan (fast, wide-span vocal runs — closes the 8..10 n/s dead zone!) ---
        a_mean_loc = float(np.mean(vowel_a[lo:hi]))
        cons_loc = float(np.mean(cons_rate[lo:hi])) if has_roll else (sp_rate + op_w / w)
        span_ok = span_c >= 450.0
        aakaar_bonus = 0.7 if (has_roll and a_mean_loc >= 0.18 and cons_loc < 2.2) else (0.5 if not has_roll and cons_loc < 0.85 else 0.0)
        if span_ok and speed_idx >= 0.85:
            taan_sc = -0.3 + 4.2 * (speed_idx - 0.85) + 0.8 * min(1.0, (span_c - 450.0) / 350.0) + aakaar_bonus
        else:
            taan_sc = -3.5 + 1.5 * max(0.0, speed_idx - 0.90)
        scores[t, 3] = taan_sc

    # Smooth global Viterbi decode (nimbler transitions at Layer-2 breath/utterance boundaries!)
    path = _viterbi_decode(
        scores,
        switch_penalty=3.8 if has_l2 else 3.6,
        boundary_mask=utt_edge,
        boundary_penalty=1.6,
    )
    conf_arr = _softmax_conf(scores, path)

    # Convert active-voice seconds into contiguous phase runs, bridging <=2s breath pauses
    runs: list[dict] = []
    for t in range(n_sec):
        if not active_voice[t]:
            continue
        lbl = PHASE_STATES[int(path[t])]
        c_val = float(conf_arr[t])
        if (
            runs
            and runs[-1]["type"] == lbl
            and t <= runs[-1]["end"] + 2.0
            and not (lbl == "sargam" and words_mask[int(runs[-1]["end"]) : t].any())
        ):
            runs[-1]["end"] = float(t + 1)
            runs[-1]["_confs"].append(c_val)
        else:
            runs.append({
                "start": float(t),
                "end": float(t + 1),
                "type": lbl,
                "label": PHASE_LABELS[lbl],
                "_confs": [c_val],
            })

    # Drop ultra-short flickers, bridge brief breath interruptions, and prevent consecutive
    # sub-threshold voiced runs from disappearing into multi-second unlabeled singing holes.
    kept_flags: list[bool] = []
    for r in runs:
        min_d = PHASE_MIN_DUR[r["type"]]
        if (
            r["type"] == "vistar"
            and int(words_mask[max(0, int(r["start"])) : min(n_sec, int(r["end"]))].sum()) >= 2
        ):
            min_d = PHASE_MIN_DUR["bandish"]
        kept_flags.append((r["end"] - r["start"]) >= min_d)

    # Rescue contiguous chains of dropped voiced runs spanning >= 4.5s as vistar/alap
    promoted: list[dict] = []
    idx = 0
    while idx < len(runs):
        if kept_flags[idx]:
            promoted.append(runs[idx])
            idx += 1
            continue
        j = idx
        while j + 1 < len(runs) and not kept_flags[j + 1] and (runs[j + 1]["start"] - runs[j]["end"]) <= 1.5:
            j += 1
        span_a = runs[idx]["start"]
        span_b = runs[j]["end"]
        if span_b - span_a >= PHASE_MIN_DUR["vistar"]:
            confs_all = [c for rr in runs[idx : j + 1] for c in rr["_confs"]]
            base_lbl = "alap" if all(rr["type"] == "alap" for rr in runs[idx : j + 1]) else "vistar"
            promoted.append({
                "start": span_a,
                "end": span_b,
                "type": base_lbl,
                "label": PHASE_LABELS[base_lbl],
                "_confs": confs_all,
            })
        elif span_b - span_a >= 2.0:
            # Attach isolated 2..4s voiced run to an immediately bordering surviving phase (<= 1.0s)
            prev_ok = bool(promoted) and (span_a - promoted[-1]["end"]) <= 1.0 and promoted[-1]["type"] != "sargam"
            next_ok = (j + 1 < len(runs)) and kept_flags[j + 1] and (runs[j + 1]["start"] - span_b) <= 1.0 and runs[j + 1]["type"] != "sargam"
            if prev_ok and (not next_ok or (promoted[-1]["end"] - promoted[-1]["start"]) >= (runs[j + 1]["end"] - runs[j + 1]["start"])):
                promoted[-1]["end"] = max(promoted[-1]["end"], span_b)
                promoted[-1]["_confs"].extend(c for rr in runs[idx : j + 1] for c in rr["_confs"])
            elif next_ok:
                runs[j + 1]["start"] = min(runs[j + 1]["start"], span_a)
                runs[j + 1]["_confs"] = [c for rr in runs[idx : j + 1] for c in rr["_confs"]] + runs[j + 1]["_confs"]
            elif span_b - span_a >= 3.0:
                # Run bordered only by sargam: attach to sargam when not bandish-guarded, else preserve as vistar
                ia_s = max(0, int(span_a))
                ib_s = min(n_sec, int(span_b))
                has_w = bool(words_mask[ia_s:ib_s].any()) or bool(np.any(utt_bol_guard[ia_s:ib_s] > 0.0))
                prev_sarg = bool(promoted) and (span_a - promoted[-1]["end"]) <= 1.0 and promoted[-1]["type"] == "sargam"
                next_sarg = (j + 1 < len(runs)) and kept_flags[j + 1] and (runs[j + 1]["start"] - span_b) <= 1.0 and runs[j + 1]["type"] == "sargam"
                if not has_w and prev_sarg:
                    promoted[-1]["end"] = max(promoted[-1]["end"], span_b)
                    promoted[-1]["_confs"].extend(c for rr in runs[idx : j + 1] for c in rr["_confs"])
                elif not has_w and next_sarg:
                    runs[j + 1]["start"] = min(runs[j + 1]["start"], span_a)
                    runs[j + 1]["_confs"] = [c for rr in runs[idx : j + 1] for c in rr["_confs"]] + runs[j + 1]["_confs"]
                elif prev_sarg or next_sarg:
                    confs_all = [c for rr in runs[idx : j + 1] for c in rr["_confs"]]
                    promoted.append({
                        "start": span_a,
                        "end": span_b,
                        "type": "vistar",
                        "label": PHASE_LABELS["vistar"],
                        "_confs": confs_all,
                    })
        idx = j + 1

    cleaned: list[dict] = []
    for r in promoted:
        bridge = 3.5 if r["type"] == "sargam" else 2.5
        if (
            cleaned
            and cleaned[-1]["type"] == r["type"]
            and r["start"] - cleaned[-1]["end"] <= bridge
            and not (r["type"] == "sargam" and words_mask[int(cleaned[-1]["end"]) : int(r["start"])].any())
        ):
            cleaned[-1]["end"] = r["end"]
            cleaned[-1]["_confs"].extend(r["_confs"])
        else:
            cleaned.append(r)

    out: list[dict] = []
    for r in cleaned:
        confs = r.pop("_confs")
        r["conf"] = round(float(np.mean(confs)) if confs else 0.5, 3)
        out.append(r)
    return out


def specialize_phases(
    phases: list[dict],
    contour_feat: dict[str, np.ndarray],
    phonetic: dict[str, np.ndarray],
    gamaks: list[dict],
    *,
    utterance_priors: dict[str, np.ndarray] | None = None,
    bandish_words: list[tuple[float, float, float]] | list[tuple[float, float]] | None = None,
    mid_mukhda_words: list[tuple[float, float, float]] | None = None,
    tarana_ranges: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Confidence-gated hierarchical phase specialization over the coarse Viterbi backbone.

    Promotes coarse phases ONLY when Layer 1 + Layer 2 evidence clears a strict confidence bar;
    otherwise keeps the parent phase untouched:
      - sargam -> sargam_taan  ("Sargam Taan"): taan-speed, wide-span swara runs
      - taan   -> gamak_taan   ("Gamak Taan"):  sustained heavy gamak-driven taans
      - taan   -> bol_taan     ("Bol-Taan"):    consonant-rich, lyric-bearing rapid runs
      - vistar -> bandish      ("Bandish"):     sustained (>= 3.0s) high-confidence mukhda/sthayi/antara statements
      - vistar -> bol_alap     ("Bol-Alap"):    sustained (>= 4.0s) word-bearing calm elaboration (Layer 2)
    """
    if not phases:
        return phases

    voiced_s = contour_feat["voiced_s"]
    vel_c = contour_feat["vel_c"]
    trans_cnt = contour_feat["trans_cnt"]
    min_c = contour_feat["min_c"]
    max_c = contour_feat["max_c"]
    n_sec = voiced_s.size

    def _arr(key: str, default: float = 0.0) -> np.ndarray:
        a = phonetic.get(key)
        if a is None:
            return np.full(n_sec, default, dtype=np.float32)
        arr = np.asarray(a, dtype=np.float32)
        if arr.size < n_sec:
            arr = np.pad(arr, (0, n_sec - arr.size), constant_values=default)
        return arr[:n_sec]

    has_roll = bool(int(np.asarray(phonetic.get("has_roll", 0)).item())) if "has_roll" in phonetic else False
    sp = _arr("sargam_pulses")
    op = _arr("other_pulses")
    mp = _arr("match_pulses")
    exp_m = _arr("exp_mass")
    null_m = _arr("null_mass")
    cons_rate = _arr("cons_rate")
    ou_v = _arr("ou_vowel_frac")
    hard_oth = _arr("hard_other_frac")
    mukhda_sim = _arr("mukhda_sim")

    has_l2 = bool(
        utterance_priors is not None
        and int(np.asarray(utterance_priors.get("has_l2", 0)).item())
    )
    utt_sargam = np.asarray(utterance_priors["utt_sargam"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)
    utt_bol_guard = np.asarray(utterance_priors["utt_bol_guard"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)
    utt_bol_alap = np.asarray(utterance_priors["utt_bol_alap"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)
    utt_bol_taan = np.asarray(utterance_priors["utt_bol_taan"], dtype=np.float32)[:n_sec] if has_l2 else np.zeros(n_sec, dtype=np.float32)

    # Build per-second bandish score from automated aligner occurrences + lyric-free mukhda_sim
    bw_score = np.zeros(n_sec, dtype=np.float32)
    for item in bandish_words or []:
        a = max(0, int(math.floor(float(item[0]))))
        b = min(n_sec, int(math.ceil(float(item[1]))))
        sc = float(item[2]) if len(item) >= 3 else 0.45
        if b > a:
            bw_score[a:b] = np.maximum(bw_score[a:b], sc)

    # Mid-cycle Mukhda-word matches (away from Sam): signal Bol-Alap (slow) or Bol-Taan (fast), never Bandish
    mm_score = np.zeros(n_sec, dtype=np.float32)
    for item in mid_mukhda_words or []:
        a = max(0, int(math.floor(float(item[0]))))
        b = min(n_sec, int(math.ceil(float(item[1]))))
        sc = float(item[2]) if len(item) >= 3 else 0.40
        if b > a:
            mm_score[a:b] = np.maximum(mm_score[a:b], sc)

    tarana_mask = np.zeros(n_sec, dtype=bool)
    for ta, tb in tarana_ranges or []:
        tarana_mask[max(0, int(math.floor(ta))) : min(n_sec, int(math.ceil(tb)))] = True

    def _phase_metrics(a: int, b: int) -> dict[str, float]:
        a = max(0, min(n_sec - 1, a))
        b = max(a + 1, min(n_sec, b))
        d = max(1, b - a)
        v_sum = float(np.sum(voiced_s[a:b]))
        vc = float(np.sum(vel_c[a:b] * voiced_s[a:b]) / max(0.1, v_sum))
        tr = float(np.mean(trans_cnt[a:b]))
        has_p = max_c[a:b] > -1e8
        span = float(np.max(max_c[a:b][has_p]) - np.min(min_c[a:b][has_p])) if np.any(has_p) else 0.0
        sp_s = float(np.sum(sp[a:b]))
        op_s = float(np.sum(op[a:b]))
        mp_r = float(np.sum(mp[a:b])) / d
        exp_s = float(np.sum(exp_m[a:b]))
        nul_s = float(np.sum(null_m[a:b]))
        pls = (sp_s + op_s) / d
        op_r = op_s / d
        s_sh = sp_s / max(1.0, sp_s + op_s)
        hit = exp_s / d
        sync = (exp_s + 0.35) / (nul_s + 0.35)
        cr = float(np.mean(cons_rate[a:b]))
        ou = float(np.mean(ou_v[a:b]))
        ho = float(np.mean(hard_oth[a:b]))
        return {
            "vc": vc, "tr": tr, "span": span, "pls": pls, "op_r": op_r,
            "mp_r": mp_r, "s_sh": s_sh, "hit": hit, "sync": sync,
            "cr": cr, "ou": ou, "ho": ho,
        }

    out: list[dict] = []
    for p in phases:
        ptype = p["type"]
        a = int(round(p["start"]))
        b = int(round(p["end"]))
        dur = float(p["end"] - p["start"])
        in_tarana = bool(np.any(tarana_mask[max(0, a) : min(n_sec, b)]))

        if ptype == "sargam" and dur >= PHASE_MIN_DUR["sargam_taan"]:
            m = _phase_metrics(a, b)
            # Confidence-gated Sargam Taan: rapid contour velocity (>=2150 c/s) + wide span (>=750c)
            if m["vc"] >= 2150.0 and m["span"] >= 750.0 and m["tr"] >= 7.2:
                spec_conf = min(
                    0.99,
                    0.70 + 0.15 * min(1.0, (m["vc"] - 2150.0) / 800.0) + 0.14 * min(1.0, (m["span"] - 750.0) / 600.0),
                )
                out.append({
                    **p,
                    "type": "sargam_taan",
                    "label": PHASE_LABELS["sargam_taan"],
                    "parent": "sargam",
                    "conf": round(min(float(p.get("conf", 0.8)), spec_conf), 3),
                })
                continue

            # Carve sustained Sargam Taan peaks (>= 4s) inside longer Sargam runs whose calmer
            # opening/closing bookends dilute the whole-block velocity average.
            if dur >= 10.0:
                lo_s = max(0, a)
                hi_s = min(n_sec, b)
                slen = hi_s - lo_s
                fast_mask = np.zeros(slen, dtype=bool)
                for k in range(slen):
                    t = lo_s + k
                    if voiced_s[t] < 0.25:
                        continue
                    w0 = max(lo_s, t - 2)
                    w1 = min(hi_s, t + 3)
                    vs = voiced_s[w0:w1]
                    v_tot = float(np.sum(vs))
                    if v_tot < 1.0:
                        continue
                    vc_l = float(np.sum(vel_c[w0:w1] * vs) / v_tot)
                    tr_l = float(np.sum(trans_cnt[w0:w1]) / v_tot)
                    hp = max_c[w0:w1] > -1e8
                    sp_l = float(np.max(max_c[w0:w1][hp]) - np.min(min_c[w0:w1][hp])) if np.any(hp) else 0.0
                    if (vc_l >= 1980.0 and tr_l >= 10.2 and sp_l >= 900.0) or (
                        vc_l >= 2180.0 and tr_l >= 8.5 and sp_l >= 750.0
                    ):
                        fast_mask[k] = True
                if slen >= 5 and np.any(fast_mask):
                    # Bridge <= 2s breath pauses between back-to-back rapid sargam runs
                    fast_mask = ndi.binary_closing(fast_mask, structure=np.ones(4, dtype=bool))
                    st_spans: list[tuple[int, int, float]] = []
                    k = 0
                    while k < slen:
                        if not fast_mask[k]:
                            k += 1
                            continue
                        j = k
                        while j < slen and fast_mask[j]:
                            j += 1
                        # Trim leading/trailing unvoiced breath seconds off the carved peak
                        sa_k, sb_k = k, j
                        while sa_k < sb_k and voiced_s[lo_s + sa_k] < 0.25:
                            sa_k += 1
                        while sb_k > sa_k and voiced_s[lo_s + sb_k - 1] < 0.25:
                            sb_k -= 1
                        if sb_k - sa_k >= 4:
                            ms = _phase_metrics(lo_s + sa_k, lo_s + sb_k)
                            v_sub = float(np.sum(voiced_s[lo_s + sa_k : lo_s + sb_k]))
                            tr_voiced = float(np.sum(trans_cnt[lo_s + sa_k : lo_s + sb_k]) / max(1.0, v_sub))
                            if (ms["vc"] >= 1980.0 and tr_voiced >= 10.0 and ms["span"] >= 900.0) or (
                                ms["vc"] >= 2150.0 and ms["tr"] >= 7.2 and ms["span"] >= 750.0
                            ):
                                sc_st = min(
                                    0.99,
                                    0.72
                                    + 0.14 * min(1.0, max(0.0, ms["vc"] - 1950.0) / 800.0)
                                    + 0.13 * min(1.0, max(0.0, ms["span"] - 750.0) / 800.0),
                                )
                                st_spans.append((lo_s + sa_k, lo_s + sb_k, sc_st))
                        k = j
                    if st_spans:
                        cur = float(a)
                        for sa, sb, sc_st in st_spans:
                            if float(sa) - cur >= 4.0:
                                out.append({**p, "start": cur, "end": float(sa)})
                            else:
                                sa = int(round(cur))
                            out.append({
                                **p,
                                "start": float(sa),
                                "end": float(sb),
                                "type": "sargam_taan",
                                "label": PHASE_LABELS["sargam_taan"],
                                "parent": "sargam",
                                "conf": round(min(float(p.get("conf", 0.8)), sc_st), 3),
                            })
                            cur = float(sb)
                        if float(b) - cur >= 4.0:
                            out.append({**p, "start": cur, "end": float(b)})
                        elif out and out[-1]["type"] == "sargam_taan":
                            out[-1]["end"] = float(b)
                        continue

        elif ptype == "taan" and dur >= PHASE_MIN_DUR["taan"]:
            # 1. Gamak Taan: sustained overlap with detected chest-resonant gamak oscillations
            g_ov = sum(max(0.0, min(p["end"], g["end"]) - max(p["start"], g["start"])) for g in gamaks)
            g_frac = g_ov / max(1.0, dur)
            if (g_frac >= 0.30 and g_ov >= 1.2) or (g_frac >= 0.22 and g_ov >= 2.4):
                spec_conf = min(0.99, 0.72 + 0.26 * min(1.0, g_frac / 0.55))
                out.append({
                    **p,
                    "type": "gamak_taan",
                    "label": PHASE_LABELS["gamak_taan"],
                    "parent": "taan",
                    "conf": round(min(float(p.get("conf", 0.8)), spec_conf), 3),
                })
                continue

            # 2. Fast / slurred Sargam Taan rescue: a high-velocity taan whose consonants are
            #    strongly pitch-synchronized with sung swaras (even when rapid/elderly slurring
            #    shifts voicing Ga->k, Dha->t, Pa->b, Sa->c) is Sargam Taan, NOT Bol-Taan.
            if has_roll and not in_tarana:
                m = _phase_metrics(a, b)
                bw_m = float(np.mean(bw_score[max(0, a) : min(n_sec, b)]))
                v_win = voiced_s[max(0, a) : min(n_sec, b)] >= 0.25
                if has_l2 and np.any(v_win):
                    l2_sarg_frac = float(np.mean(utt_sargam[max(0, a) : min(n_sec, b)][v_win] >= 1.50))
                else:
                    l2_sarg_frac = 0.0
                is_fast_sargam = (
                    (
                        m["hit"] >= 0.45
                        and m["mp_r"] >= 0.58
                        and m["ou"] <= 0.075
                        and m["ho"] <= 0.30
                        and (m["sync"] >= 1.32 or m["s_sh"] >= 0.72)
                        and (bw_m < 0.18 or (m["hit"] >= 0.80 and m["s_sh"] >= 0.90 and m["ou"] <= 0.04))
                    )
                    or (
                        l2_sarg_frac >= 0.70
                        and bw_m < 0.18
                        and m["ou"] <= 0.085
                        and m["ho"] <= 0.30
                    )
                )
                if is_fast_sargam and dur >= PHASE_MIN_DUR["sargam_taan"]:
                    spec_conf = min(
                        0.98,
                        0.72
                        + 0.14 * min(1.0, max(0.0, m["hit"] - 0.40) / 0.50)
                        + 0.12 * min(1.0, max(0.0, m["mp_r"] - 0.55) / 0.90),
                    )
                    out.append({
                        **p,
                        "type": "sargam_taan",
                        "label": PHASE_LABELS["sargam_taan"],
                        "parent": "sargam",
                        "conf": round(min(float(p.get("conf", 0.8)), spec_conf), 3),
                    })
                    continue

                # 3. Bol-Taan: rapid wide run sung with bandish lyrics (high consonants + bandish phonotactics)
                if dur >= PHASE_MIN_DUR["bol_taan"]:
                    l2_bt_frac = float(np.mean(utt_bol_taan[max(0, a) : min(n_sec, b)] >= 0.74)) if has_l2 else 0.0
                    has_bandish_phon = (
                        (m["ou"] >= 0.085)
                        or (m["ho"] >= 0.24)
                        or (m["op_r"] >= 0.55)
                        or (bw_m >= 0.18)
                        or (l2_bt_frac >= 0.65)
                    )
                    if ((m["pls"] >= 1.25 and m["cr"] >= 2.00) or (l2_bt_frac >= 0.70 and m["cr"] >= 1.85)) and has_bandish_phon:
                        spec_conf = min(
                            0.98,
                            0.68
                            + 0.15 * min(1.0, max(0.0, m["pls"] - 1.15) / 1.2)
                            + 0.15 * min(1.0, max(0.0, m["cr"] - 1.85) / 1.5),
                        )
                        out.append({
                            **p,
                            "type": "bol_taan",
                            "label": PHASE_LABELS["bol_taan"],
                            "parent": "taan",
                            "conf": round(min(float(p.get("conf", 0.8)), spec_conf), 3),
                        })
                        continue

        elif ptype in ("vistar", "taar", "alap") and dur >= PHASE_MIN_DUR["bandish"]:
            # Carve out sustained (>= 3.0s) high-confidence Bandish statements (Sam-anchored Mukhdas,
            # non-Mukhda lines, or lyric-free mukhda_sim inside vistar), sustained (>= 4.0s) Bol-Alap,
            # and fast word-bearing Bol-Taan bursts (>= 4.0s) inside vistar.
            lo_b = max(0, a)
            hi_b = min(n_sec, b)
            seg_len = hi_b - lo_b
            # Per-second sub-label: 0=parent, 1=bandish, 2=bol_alap, 3=bol_taan
            sub_lbl = np.zeros(seg_len, dtype=np.int8)
            sub_conf = np.zeros(seg_len, dtype=np.float32)
            for k in range(seg_len):
                t = lo_b + k
                if tarana_mask[t]:
                    continue
                bws = float(bw_score[t])
                if voiced_s[t] < (0.15 if bws >= 0.36 else 0.25):
                    continue
                mks = float(mukhda_sim[t])
                mms = float(mm_score[t])
                bal = float(utt_bol_alap[t])
                bta = float(utt_bol_taan[t])
                if bws >= 0.36 or (ptype == "vistar" and (mks >= 0.60 or (bws >= 0.28 and mks >= 0.35))):
                    sub_lbl[k] = 1
                    sub_conf[k] = min(
                        0.98,
                        max(
                            0.68 + 0.5 * max(0.0, bws - 0.30),
                            0.66 + 0.5 * max(0.0, mks - 0.50) if ptype == "vistar" else 0.0,
                        ),
                    )
                elif ptype == "vistar" and float(vel_c[t]) >= 1650.0 and ((has_l2 and bta >= 0.74) or mms >= 0.36):
                    sub_lbl[k] = 3
                    sub_conf[k] = max(bta if has_l2 else 0.0, 0.72 + 0.3 * max(0.0, mms - 0.36))
                elif ptype == "vistar" and float(vel_c[t]) < 1500.0 and ((has_l2 and bal >= 0.76) or mms >= 0.40):
                    sub_lbl[k] = 2
                    sub_conf[k] = max(bal if has_l2 else 0.0, 0.74 + 0.3 * max(0.0, mms - 0.40))

            # Close 1s intra-phrase dips without eroding boundary seconds or overwriting Bandish
            if seg_len >= 3:
                for k in range(1, seg_len - 1):
                    if (
                        sub_lbl[k] != 1
                        and sub_lbl[k] != sub_lbl[k - 1]
                        and sub_lbl[k - 1] != 0
                        and sub_lbl[k - 1] == sub_lbl[k + 1]
                    ):
                        sub_lbl[k] = sub_lbl[k - 1]
                        sub_conf[k] = 0.5 * (sub_conf[k - 1] + sub_conf[k + 1])

            # Extract sustained runs (>= 3s for Bandish, >= 4s for Bol-Alap / Bol-Taan; allow 2s edge
            # Bandish when the same verified Mukhda continues immediately across a coarse phase boundary)
            sub_spans: list[tuple[int, int, str, float]] = []
            k = 0
            while k < seg_len:
                code = int(sub_lbl[k])
                if code == 0:
                    k += 1
                    continue
                j = k
                while j < seg_len and int(sub_lbl[j]) == code:
                    j += 1
                min_s = 3 if code == 1 else 4
                edge_bw_cont = (
                    code == 1
                    and (j - k) == 2
                    and float(np.min(bw_score[lo_b + k : lo_b + j])) >= 0.36
                    and (
                        (k == 0 and lo_b > 0 and float(bw_score[lo_b - 1]) >= 0.36)
                        or (j == seg_len and hi_b < n_sec and float(bw_score[hi_b]) >= 0.36)
                    )
                )
                if j - k >= min_s or edge_bw_cont:
                    has_verified_bw = code == 1 and float(np.max(bw_score[lo_b + k : lo_b + j])) >= 0.36
                    has_verified_mm = code in (2, 3) and float(np.max(mm_score[lo_b + k : lo_b + j])) >= 0.40
                    cr_m = float(np.mean(cons_rate[lo_b + k : lo_b + j])) if has_roll else 1.5
                    min_cr = 0.90 if code == 1 else (1.50 if code == 3 else 1.45)
                    kin_ok = True
                    if code == 3:
                        m_sub = _phase_metrics(lo_b + k, lo_b + j)
                        kin_ok = m_sub["vc"] >= 1850.0 and m_sub["span"] >= 700.0
                    if kin_ok and (has_verified_bw or has_verified_mm or not has_roll or cr_m >= min_cr):
                        nz = sub_conf[k:j]
                        sc = float(np.mean(nz[nz > 0])) if np.any(nz > 0) else 0.74
                        stype_k = "bandish" if code == 1 else ("bol_taan" if code == 3 else "bol_alap")
                        sub_spans.append((lo_b + k, lo_b + j, stype_k, sc))
                k = j

            if sub_spans:
                cur = float(a)
                for sa, sb, stype, sc in sub_spans:
                    if float(sa) - cur >= 4.0:
                        out.append({**p, "start": cur, "end": float(sa)})
                    elif out and out[-1]["type"] == ptype and cur - out[-1]["end"] <= 4.0:
                        out[-1]["end"] = float(sa)
                    elif float(sa) - cur >= 3.0:
                        out.append({**p, "start": cur, "end": float(sa)})
                    out.append({
                        "start": float(sa),
                        "end": float(sb),
                        "type": stype,
                        "label": PHASE_LABELS[stype],
                        "parent": PHASE_PARENT.get(stype, ptype),
                        "conf": round(sc, 3),
                    })
                    cur = float(sb)
                if float(b) - cur >= 4.0:
                    out.append({**p, "start": cur, "end": float(b)})
                elif out and out[-1]["type"] in ("bandish", "bol_alap", "bol_taan") and float(b) - cur <= 2.0:
                    out[-1]["end"] = float(b)
                elif float(b) - cur >= 3.0:
                    out.append({**p, "start": cur, "end": float(b)})
                continue

        out.append(p)

    # Anti-flicker consolidation:
    # 1) Absorb short A -> B -> A islands (B < 4.5s, except verified bandish >= 3.0s) into A.
    # 2) Absorb isolated sub-threshold stubs (< PHASE_MIN_DUR) into their adjacent neighbor.
    def _merge_adj(items: list[dict]) -> list[dict]:
        res: list[dict] = []
        for r in items:
            bridge = 3.8 if r["type"] == "bandish" else 3.0
            if res and res[-1]["type"] == r["type"] and r["start"] - res[-1]["end"] <= bridge:
                d1 = res[-1]["end"] - res[-1]["start"]
                d2 = r["end"] - r["start"]
                res[-1]["end"] = max(res[-1]["end"], r["end"])
                res[-1]["conf"] = round(
                    (res[-1]["conf"] * d1 + r["conf"] * d2) / max(1e-6, d1 + d2), 3
                )
            else:
                res.append(dict(r))
        return res

    # Trim completely silent vocal edges (voiced_s < 0.05) BEFORE anti-flicker consolidation
    # so phases shrunk below PHASE_MIN_DUR by silent-tail trimming are cleanly absorbed.
    def _trim_silent_edges(items: list[dict]) -> list[dict]:
        res: list[dict] = []
        for r in items:
            sa = max(0, int(round(r["start"])))
            sb = min(n_sec, int(round(r["end"])))
            while sa < sb and float(voiced_s[sa]) < 0.05:
                sa += 1
            while sb > sa and float(voiced_s[sb - 1]) < 0.05:
                sb -= 1
            if sb - sa < 2:
                continue
            res.append({**r, "start": float(sa), "end": float(sb)})
        return res

    # Claim up to 2s of an adjacent taan/vistar/alap edge when a 2s carved Bandish stub sits on
    # a coarse boundary that bisected a >=3s verified Mukhda (prevents stub absorption from erasing it).
    for idx_o, r in enumerate(out):
        if r["type"] != "bandish" or (r["end"] - r["start"]) >= PHASE_MIN_DUR["bandish"]:
            continue
        ra = max(0, int(round(r["start"])))
        rb = min(n_sec, int(round(r["end"])))
        if idx_o > 0 and out[idx_o - 1]["type"] in ("taan", "bol_taan", "gamak_taan") and ra == int(round(out[idx_o - 1]["end"])):
            ext = 0
            while ext < 2 and ra - ext - 1 >= int(round(out[idx_o - 1]["start"])) and float(bw_score[ra - ext - 1]) >= 0.36:
                ext += 1
            if ext > 0 and (out[idx_o - 1]["end"] - ext - out[idx_o - 1]["start"]) >= PHASE_MIN_DUR["taan"]:
                out[idx_o - 1]["end"] -= float(ext)
                r["start"] -= float(ext)
                ra -= ext
        if (r["end"] - r["start"]) < PHASE_MIN_DUR["bandish"] and idx_o + 1 < len(out) and out[idx_o + 1]["type"] in ("taan", "bol_taan", "gamak_taan") and rb == int(round(out[idx_o + 1]["start"])):
            ext = 0
            while ext < 2 and rb + ext < int(round(out[idx_o + 1]["end"])) and float(bw_score[rb + ext]) >= 0.36:
                ext += 1
            if ext > 0 and (out[idx_o + 1]["end"] - (out[idx_o + 1]["start"] + ext)) >= PHASE_MIN_DUR["taan"]:
                out[idx_o + 1]["start"] += float(ext)
                r["end"] += float(ext)

    merged = _merge_adj(_trim_silent_edges(out))
    for _ in range(2):
        # Absorb short A -> B -> A islands
        changed = False
        nxt: list[dict] = []
        i = 0
        while i < len(merged):
            mid_dur = merged[i]["end"] - merged[i]["start"]
            mid_a = max(0, int(round(merged[i]["start"])))
            mid_b = min(n_sec, int(round(merged[i]["end"])))
            mid_m = _phase_metrics(mid_a, mid_b) if (mid_b > mid_a and merged[i]["type"] in ("vistar", "taan")) else None
            is_articulated_sargam_dip = (
                mid_m is not None
                and mid_dur <= 18.0
                and mid_m["mp_r"] >= 0.30
                and mid_m["s_sh"] >= 0.72
                and mid_m["ou"] <= 0.075
                and mid_m["ho"] <= 0.18
                and mid_m["sync"] >= 1.15
            )
            is_short_sargam_dip = (
                i > 0
                and i + 1 < len(merged)
                and bool(nxt)
                and nxt[-1]["type"] in ("sargam", "sargam_taan")
                and merged[i + 1]["type"] == nxt[-1]["type"]
                and merged[i]["type"] == "vistar"
                and (mid_dur <= 8.0 or is_articulated_sargam_dip)
                and float(nxt[-1].get("conf", 0.0)) >= 0.70
                and float(merged[i + 1].get("conf", 0.0)) >= 0.70
                and (merged[i]["start"] - nxt[-1]["end"]) <= 2.0
                and (merged[i + 1]["start"] - merged[i]["end"]) <= 2.0
                and not np.any(bw_score[mid_a:mid_b] >= 0.36)
                and not np.any(utt_bol_guard[mid_a:mid_b] >= 1.5)
            )
            is_short_sargam_taan_dip = (
                mid_m is not None
                and merged[i]["type"] == "taan"
                and i > 0
                and i + 1 < len(merged)
                and bool(nxt)
                and nxt[-1]["type"] == "sargam_taan"
                and merged[i + 1]["type"] == "sargam_taan"
                and mid_dur <= 6.5
                and float(nxt[-1].get("conf", 0.0)) >= 0.75
                and float(merged[i + 1].get("conf", 0.0)) >= 0.75
                and (merged[i]["start"] - nxt[-1]["end"]) <= 2.0
                and (merged[i + 1]["start"] - merged[i]["end"]) <= 2.0
                and mid_m["ou"] <= 0.065
                and mid_m["s_sh"] >= 0.68
                and not np.any(bw_score[mid_a:mid_b] >= 0.36)
                and not np.any(utt_bol_guard[mid_a:mid_b] >= 1.5)
            )
            if is_short_sargam_dip or is_short_sargam_taan_dip or (
                i > 0
                and i + 1 < len(merged)
                and nxt
                and nxt[-1]["type"] == merged[i + 1]["type"]
                and merged[i]["type"] != "bandish"
                and not (merged[i]["type"] in ("sargam", "sargam_taan") and float(merged[i].get("conf", 0.0)) >= 0.85)
                and mid_dur < 4.5
                and (merged[i]["start"] - nxt[-1]["end"]) <= 2.0
                and (merged[i + 1]["start"] - merged[i]["end"]) <= 2.0
            ):
                nxt[-1]["end"] = merged[i + 1]["end"]
                i += 2
                changed = True
                continue
            nxt.append(merged[i])
            i += 1
        merged = _merge_adj(nxt)

        # Absorb remaining tiny stubs below PHASE_MIN_DUR into adjacent neighbor
        cleaned: list[dict] = []
        for idx, r in enumerate(merged):
            dur_r = r["end"] - r["start"]
            min_d = PHASE_MIN_DUR.get(r["type"], 3.5)
            if dur_r < min_d:
                prev_ok = bool(cleaned) and (r["start"] - cleaned[-1]["end"]) <= 2.0
                next_ok = (idx + 1 < len(merged)) and (merged[idx + 1]["start"] - r["end"]) <= 2.0
                # For >=3s vistar remainders, don't bleed into sargam/bol_alap/bandish without matching evidence
                if r["type"] == "vistar" and dur_r >= 3.0:
                    ra_i = max(0, int(round(r["start"])))
                    rb_i = min(n_sec, int(round(r["end"])))
                    bal_m = float(np.mean(utt_bol_alap[ra_i:rb_i])) if rb_i > ra_i else 0.0
                    bw_m_r = float(np.mean(bw_score[ra_i:rb_i])) if rb_i > ra_i else 0.0
                    if prev_ok:
                        pt = cleaned[-1]["type"]
                        if pt in ("sargam", "sargam_taan") or (pt == "bol_alap" and bal_m < 0.35) or (pt == "bandish" and bw_m_r < 0.25):
                            prev_ok = False
                    if next_ok:
                        nt = merged[idx + 1]["type"]
                        if nt in ("sargam", "sargam_taan") or (nt == "bol_alap" and bal_m < 0.35) or (nt == "bandish" and bw_m_r < 0.25):
                            next_ok = False
                elif r["type"] not in ("sargam", "sargam_taan") and prev_ok and next_ok:
                    prev_is_sarg = cleaned[-1]["type"] in ("sargam", "sargam_taan")
                    next_is_sarg = merged[idx + 1]["type"] in ("sargam", "sargam_taan")
                    if prev_is_sarg and not next_is_sarg:
                        prev_ok = False
                    elif next_is_sarg and not prev_is_sarg:
                        next_ok = False
                if prev_ok and (not next_ok or (cleaned[-1]["end"] - cleaned[-1]["start"]) >= (merged[idx + 1]["end"] - merged[idx + 1]["start"])):
                    cleaned[-1]["end"] = max(cleaned[-1]["end"], r["end"])
                    changed = True
                    continue
                if next_ok:
                    merged[idx + 1]["start"] = min(merged[idx + 1]["start"], r["start"])
                    changed = True
                    continue
            cleaned.append(r)
        merged = _merge_adj(cleaned)
        if not changed:
            break

    # Final silent-edge check and drop any isolated < 2.5s post-trim stub
    return [r for r in _trim_silent_edges(merged) if (r["end"] - r["start"]) >= 2.5]


# ---------------------------------------------------------------------------
# End-to-end recording analyzer
# ---------------------------------------------------------------------------

def analyze_recording(
    slug: str,
    *,
    model_ctx: tuple | None = None,
    events_only: bool = False,
    data_dir: Path | None = None,
) -> dict:
    """Run zero-override 3-modality phase and ornament analysis for a recording."""
    d = (data_dir or DATA) / slug
    p_path = d / "performance.json"
    if not p_path.exists():
        raise FileNotFoundError(f"Missing {p_path}")
    perf = json.loads(p_path.read_text())

    notes = perf.get("notes") or []
    contour = perf.get("contour") or {}
    env_arr, env_step = _decode_envelope(perf.get("envelope"))
    duration = max((n["t"] + n["dur"] for n in notes), default=0.0)
    if contour.get("runs"):
        c_step = float(contour.get("step", 0.01))
        duration = max(duration, max(float(t0) + len(arr) * c_step for t0, arr in contour["runs"]))
    if env_arr.size:
        duration = max(duration, env_arr.size * env_step)

    sam_entries: list[dict] = []
    if (d / "sam.json").exists():
        sam_entries = json.loads((d / "sam.json").read_text()).get("sams", [])
    sams = [float(s["t"]) for s in sam_entries]

    taal_sections: list[dict] = []
    if (d / "taal.json").exists():
        taal_sections = json.loads((d / "taal.json").read_text()).get("sections", [])

    # Load (or lazily build) persistent phonetic and rhythm rolls if stems exist
    phonetic_roll = None
    if (d / "work" / "phonetic_roll.npz").exists() or (d / "work" / "vocals.wav").exists():
        try:
            if data_dir is None:
                phonetic_roll = load_phonetic_roll(slug, model_ctx=model_ctx)
            else:
                from .phonetic_roll import build_phonetic_roll
                phonetic_roll = build_phonetic_roll(
                    d / "work" / "vocals.wav",
                    d / "work" / "phonetic_roll.npz",
                    model_ctx=model_ctx,
                )
        except Exception:
            phonetic_roll = None

    rhythm_roll = None
    if (d / "work" / "rhythm_roll.npz").exists() or (d / "work" / "no_vocals.wav").exists():
        try:
            if data_dir is None:
                rhythm_roll = load_rhythm_roll(slug)
            else:
                from .rhythm_roll import build_rhythm_roll
                rhythm_roll = build_rhythm_roll(
                    d / "work" / "no_vocals.wav",
                    d / "work" / "rhythm_roll.npz",
                )
        except Exception:
            rhythm_roll = None

    meends = detect_meends(contour)
    andolans = detect_andolans(contour, notes, perf)
    gamaks = detect_gamaks(contour, env_arr, env_step)
    pakads = detect_pakads(notes, perf)
    tihais = detect_tihais(
        contour,
        env_arr,
        env_step,
        sam_entries if sam_entries else sams,
        duration,
        phonetic_roll=phonetic_roll,
        rhythm_roll=rhythm_roll,
    )

    if events_only:
        e_path = d / "expression.json"
        if not e_path.exists():
            raise FileNotFoundError(f"Missing {e_path}; cannot run --events-only without existing phases")
        phases = json.loads(e_path.read_text()).get("phases", [])
    else:
        p_fps = float(phonetic_roll["fps"]) if phonetic_roll and "fps" in phonetic_roll else 50.0
        contour_feat = extract_contour_features(perf, duration, phonetic_fps=p_fps)
        phonetic_feat = extract_phonetic_features(
            phonetic_roll,
            contour_feat["sw_gi_grid"],
            duration,
            sams=sams,
            taal_sections=taal_sections,
        )
        rhythm_feat = extract_rhythm_features(rhythm_roll, sam_entries, taal_sections, duration)
        bw_spans, tarana_spans = bandish_word_ranges(d)
        mm_spans = mid_cycle_mukhda_ranges(d)
        # Load Layer-2 utterance roll if present (never reads `phase` -> zero circularity)
        utterance_roll = None
        ur_path = d / "work" / "utterance_roll.json"
        if ur_path.is_file():
            try:
                utterance_roll = json.loads(ur_path.read_text())
            except Exception:
                utterance_roll = None
        utt_priors = extract_utterance_priors(utterance_roll, duration)
        coarse_phases = detect_phases(
            perf,
            sam_entries,
            taal_sections,
            phonetic_feat,
            duration,
            rhythm=rhythm_feat,
            contour_feat=contour_feat,
            utterance_priors=utt_priors,
            bandish_words=bw_spans,
            tarana_ranges=tarana_spans,
        )
        phases = specialize_phases(
            coarse_phases,
            contour_feat,
            phonetic_feat,
            gamaks,
            utterance_priors=utt_priors,
            bandish_words=bw_spans,
            mid_mukhda_words=mm_spans,
            tarana_ranges=tarana_spans,
        )

    out = {
        "schema": "hindustani-expression-v1",
        "slug": slug,
        "mode": "zero-override-3mod",
        "phases": phases,
        "events": {
            "meend": meends,
            "andolan": andolans,
            "gamak": gamaks,
            "pakad": pakads,
            "tihai": tihais,
        },
        "stats": {
            "phases": {k: sum(1 for p in phases if p["type"] == k) for k in ALL_PHASE_TYPES},
            "events": {
                "meend": len(meends),
                "andolan": len(andolans),
                "gamak": len(gamaks),
                "pakad": len(pakads),
                "tihai": len(tihais),
            },
        },
    }
    (d / "expression.json").write_text(json.dumps(out, separators=(",", ":")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Detect Hindustani musical expression phases and ornaments (zero human overrides, 3-modality)."
    )
    ap.add_argument("slug", help="Recording folder name under data/, or 'all' for every catalog track")
    ap.add_argument(
        "--events-only",
        action="store_true",
        help="Keep existing phases in expression.json and only refresh events (meend/andolan/gamak/pakad/tihai)",
    )
    args = ap.parse_args()
    if args.slug == "all":
        cat = json.loads((DATA.parent / "player" / "catalog.json").read_text())
        for item in cat:
            res = analyze_recording(
                item["id"],
                events_only=args.events_only,
            )
            print(f"=== {item['id']} ===", res["stats"], flush=True)
    else:
        res = analyze_recording(
            args.slug,
            events_only=args.events_only,
        )
        print(f"=== {args.slug} ===", res["stats"])


if __name__ == "__main__":
    main()
