#!/usr/bin/env python3
"""Detect Hindustani musical expression phases and micro-ornaments for a recording.

Reads only automated pipeline artefacts (no human phase labels):
  data/<slug>/performance.json        (TorchFCPE 100 Hz contour, envelope, raga/ragas)
  data/<slug>/work/phonetic_roll.npz  (cached 50 Hz MMS_FA log-probabilities & vocal RMS)
  data/<slug>/sam.json                (tracked Sams and local avartan cycle_s, optional)
  data/<slug>/taal.json               (section boundaries, taal, matras, laya, optional)
  data/<slug>/bandish.json            (aligned Mukhda/Sthayi/Antara spans & tarana style, optional)

Writes:
  data/<slug>/expression.json         (macro phases + micro artistry events)

    .venv/bin/python -m pipeline.analyze_performance todi-ghulam-ali
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from .phonetic_roll import load_phonetic_roll, phonetic_roll_path
from .raga import ANDOLIT, PAKADS, RAGAS
from .run import DATA

STD_SWARA_CENTS: dict[str, float] = {
    "S": 0.0, "r": 100.0, "R": 200.0, "g": 300.0, "G": 400.0,
    "M": 500.0, "M+": 600.0, "P": 700.0, "d": 800.0, "D": 900.0,
    "n": 1000.0, "N": 1100.0,
}
SWARA_ORDER: tuple[str, ...] = tuple(STD_SWARA_CENTS.keys())

# Swara -> (primary MMS_FA consonant, confusable neighbor consonants)
# Dha frequently splits across d/t and Re flaps across r/l in fast singing.
SWARA_TO_CHARS: dict[str, tuple[str, ...]] = {
    "S": ("s",),
    "r": ("r", "l"), "R": ("r", "l"),
    "g": ("g",), "G": ("g",),
    "M": ("m",), "M+": ("m",),
    "P": ("p",),
    "d": ("d", "t"), "D": ("d", "t"),
    "n": ("n",), "N": ("n",),
}
SARGAM_CORE_CHARS: set[str] = set("srgmpdn")
SARGAM_EXT_CHARS: set[str] = set("srgmpdntl")
# Non-sargam consonants for Sargam gating (includes 'y' because Sa/Re/Ga/Ma/Pa/Dha/Ni never use 'y')
NON_SARGAM_CONS: set[str] = set("kcbjvyzfwq")
# Strict obstruents for Bol-Alap / Bol-Taan (excludes semivowel 'y' which MMS_FA emits on vowel glides)
BOL_OBSTRUENTS: set[str] = set("kcbjvzfwq")

# Avartan cycle cutoffs (seconds):
# - Cycles <= DRUT_SEGMENT_MAX_CYC_S keep each avartan body atomic (Drut & fast Madhya).
# - Cycles <= DRUT_TEMPO_MAX_CYC_S use stricter Drut tempo thresholds for Taan speed.
DRUT_SEGMENT_MAX_CYC_S: float = 9.5
DRUT_TEMPO_MAX_CYC_S: float = 6.5
ALAP_GAP_MIN_S: float = 12.0
ALAP_GAP_SILENCE_LEAD_S: float = 2.0

# Clean 10-phase taxonomy: type -> (display_label, parent_core_phase, min_dur_s)
PHASE_META: dict[str, tuple[str, str, float]] = {
    "alap":        ("Alap",        "alap",   2.5),
    "vistar":      ("Vistar",      "vistar", 3.0),
    "bol_alap":    ("Bol-Alap",    "vistar", 2.5),
    "bandish":     ("Bandish",     "vistar", 2.0),
    "tarana":      ("Tarana",      "vistar", 2.5),
    "taar":        ("Taar Saptak", "taar",   1.8),
    "sargam":      ("Sargam",      "sargam", 2.2),
    "sargam_taan": ("Sargam Taan", "sargam", 2.0),
    "taan":        ("Taan",        "taan",   1.8),
    "bol_taan":    ("Bol-Taan",    "taan",   1.8),
}
PHASE_ORDER: tuple[str, ...] = tuple(PHASE_META.keys())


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


def detect_tihais(contour: dict, env_arr: np.ndarray, env_step: float, sams: list[float], duration: float) -> list[dict]:
    """Detect high-confidence 3-fold melodic/rhythmic tihais resolving squarely onto a tracked Sam."""
    if not sams or not contour.get("runs"):
        return []
    fps = 20.0
    n_grid = int(np.ceil(duration * fps)) + 1
    pitch = np.full(n_grid, np.nan, dtype=np.float32)
    c_step = float(contour.get("step", 0.01))
    stride = max(1, int(round((1.0 / fps) / c_step)))
    for t0, arr in contour["runs"]:
        a = np.asarray(arr, dtype=np.float32)
        for k in range(0, a.size, stride):
            idx = int(round((t0 + k * c_step) * fps))
            if 0 <= idx < n_grid:
                pitch[idx] = a[k]

    def _seg_corr(s1: np.ndarray, s2: np.ndarray) -> float:
        valid = np.isfinite(s1) & np.isfinite(s2)
        if valid.mean() < 0.55:
            return 0.0
        a = s1[valid] - np.mean(s1[valid])
        b = s2[valid] - np.mean(s2[valid])
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-3 or nb < 1e-3:
            return 0.0
        if float(np.std(s1[valid])) < 65.0 or float(np.std(s2[valid])) < 65.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    out: list[dict] = []
    for t_sam in sams:
        if t_sam < 6.0:
            continue
        best = None
        for p_ms in range(700, 4050, 50):
            P = p_ms / 1000.0
            t3_end = t_sam + 0.15
            t0 = t3_end - 3.0 * P
            if t0 < 0:
                continue
            L = int(round(P * fps))
            i0 = int(round(t0 * fps))
            i1 = i0 + L
            i2 = i1 + L
            i3 = i2 + L
            if i3 >= n_grid:
                continue
            s1, s2, s3 = pitch[i0:i1], pitch[i1:i2], pitch[i2:i3]
            r12 = _seg_corr(s1, s2)
            if r12 < 0.72:
                continue
            r23 = _seg_corr(s2, s3)
            if r23 < 0.72:
                continue
            r13 = _seg_corr(s1, s3)
            if r13 < 0.65:
                continue
            score = min(r12, r23, r13)
            if best is None or score > best[0]:
                best = (score, P, t0, t3_end)
        if best is not None:
            score, P, t0, t3_end = best
            if not out or t0 >= out[-1]["end"] - 0.5:
                out.append({
                    "start": round(t0, 2),
                    "end": round(t3_end, 2),
                    "sam": round(t_sam, 3),
                    "period_s": round(P, 2),
                    "pulses": [round(t0, 2), round(t0 + P, 2), round(t0 + 2 * P, 2)],
                    "score": round(score, 3),
                })
    return out


# ---------------------------------------------------------------------------
# Clean-slate avartan + phrase-level phase identification
# ---------------------------------------------------------------------------

def _is_tarana_section(sec: dict) -> bool:
    if sec.get("kind") == "tarana" or sec.get("style") == "tarana":
        return True
    meaning = str(sec.get("meaning") or "").lower()
    mukhda = str(sec.get("mukhda") or "").lower()
    return ("tarana" in meaning) or ("tarana" in mukhda)


def _mukhda_line_index(sec: dict) -> int:
    """Index in `sec['sthayi']` matching `sec['mukhda']` (default 0)."""
    sthayi = sec.get("sthayi") or []
    mukh_words = set(str(sec.get("mukhda") or "").lower().split())
    if not sthayi or not mukh_words:
        return 0
    best_i, best_ov = 0, -1
    for i, item in enumerate(sthayi):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        ov = len(mukh_words & set(txt.lower().split()))
        if ov > best_ov:
            best_i, best_ov = i, ov
    return best_i


def _build_signal_tracks(
    perf: dict,
    roll: dict | None,
    duration: float,
) -> dict:
    """Align continuous pitch contour and cached 50 Hz phonetic roll onto one uniform grid.

    Reads `perf['contour']` (never `perf['notes']` count) so phase detection is
    completely invariant to `phase_notes` note merging. Falls back to synthesizing a
    contour from `perf['notes']` only when `contour.runs` is absent (e.g. unit tests).
    """
    fps = float(roll["fps"]) if (roll is not None and "fps" in roll) else 50.0
    dt = 1.0 / fps
    n = int(roll["log_probs"].shape[0]) if (roll is not None and "log_probs" in roll) else max(1, int(math.ceil(duration * fps)))
    if duration > n * dt:
        n = int(math.ceil(duration * fps))

    c_grid = np.full(n, np.nan, dtype=np.float32)
    vel_grid = np.full(n, np.nan, dtype=np.float32)
    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    c_step = max(1e-4, float(contour.get("step", 0.01)))

    if runs:
        for t0, arr in runs:
            a = np.asarray(arr, dtype=np.float32)
            if a.size < 2:
                continue
            # Use nearest-edge padding so run boundaries never pull toward 0 cents
            sm = ndi.uniform_filter1d(a, size=5, mode="nearest") if a.size >= 5 else a
            v = np.abs(np.gradient(sm, c_step)).astype(np.float32)
            # Exclude outer 2 frames of longer runs from velocity so F0 onset/offset transients don't skew med_vel
            if v.size >= 7:
                v[:2] = np.nan
                v[-2:] = np.nan
            ts = float(t0) + np.arange(a.size, dtype=np.float64) * c_step
            idxs = np.round(ts * fps).astype(int)
            ok = (idxs >= 0) & (idxs < n)
            c_grid[idxs[ok]] = sm[ok]
            vel_grid[idxs[ok]] = v[ok]
    else:
        # Fallback only when no continuous contour is provided (minimal synthetic fixtures)
        pos_map = perf.get("swara_positions") or {}
        for note in perf.get("notes") or []:
            t0 = float(note["t"])
            t1 = t0 + max(0.0, float(note["dur"]))
            i0 = max(0, int(round(t0 * fps)))
            i1 = min(n, int(round(t1 * fps)))
            if i1 <= i0:
                continue
            sw = str(note.get("swara", "S"))
            c_val = float(note.get("octave", 0)) * 1200.0 + float(pos_map.get(sw, STD_SWARA_CENTS.get(sw, 0.0)))
            c_grid[i0:i1] = c_val
        fin_fb = np.isfinite(c_grid)
        if np.any(fin_fb):
            pad = np.concatenate([[False], fin_fb, [False]])
            for s, e in zip(np.where(~pad[:-1] & pad[1:])[0], np.where(pad[:-1] & ~pad[1:])[0]):
                if e - s >= 2:
                    vel_grid[s:e] = np.abs(np.gradient(c_grid[s:e], dt))
                else:
                    vel_grid[s:e] = 0.0

    # Map voiced frames to nearest raga swara (if known) else chromatic 12
    pos_map = perf.get("swara_positions") or {}
    sw_grid = np.full(n, -1, dtype=np.int16)
    fin = np.isfinite(c_grid)
    ragas_secs = perf.get("ragas")
    if isinstance(ragas_secs, list) and ragas_secs:
        r_spans = [
            (
                float(s["start"]) if s.get("start") is not None else 0.0,
                float(s["end"]) if s.get("end") is not None else duration,
                str(s.get("raga") or "").lower(),
            )
            for s in ragas_secs
        ]
    else:
        r_spans = [(0.0, max(duration, n * dt), str(perf.get("raga") or "").lower())]

    for s0, s1, rk in r_spans:
        i0, i1 = max(0, int(round(s0 * fps))), min(n, int(round(s1 * fps)))
        if i1 <= i0:
            continue
        allowed_set = RAGAS.get(rk)
        allowed = [sw for sw in SWARA_ORDER if not allowed_set or sw in allowed_set] or list(SWARA_ORDER)
        a_idx = np.array([SWARA_ORDER.index(sw) for sw in allowed], dtype=np.int16)
        a_cents = np.array([float(pos_map.get(sw, STD_SWARA_CENTS[sw])) for sw in allowed], dtype=np.float32)
        sub_fin = fin[i0:i1]
        if np.any(sub_fin):
            mod_c = np.mod(c_grid[i0:i1][sub_fin], 1200.0)
            diff = np.abs(mod_c[:, None] - a_cents[None, :])
            diff = np.minimum(diff, 1200.0 - diff)
            sw_sub = sw_grid[i0:i1]
            sw_sub[sub_fin] = a_idx[np.argmin(diff, axis=1)]

    tracks: dict = {
        "fps": fps,
        "dt": dt,
        "n": n,
        "c": c_grid,
        "vel": vel_grid,
        "sw": sw_grid,
        "voiced": fin,
        "has_roll": False,
    }

    if roll is not None and "log_probs" in roll:
        lp_raw = np.asarray(roll["log_probs"], dtype=np.float32)
        m_roll = min(n, lp_raw.shape[0])
        probs = np.zeros((n, lp_raw.shape[1]), dtype=np.float32)
        probs[:, 0] = 1.0
        probs[:m_roll] = np.exp(np.clip(lp_raw[:m_roll], -15.0, 0.0))

        labels = [str(x) for x in roll["labels"]]
        idx_of = {ch: i for i, ch in enumerate(labels)}

        vrms_raw = np.asarray(roll.get("vocal_rms", np.ones(m_roll, dtype=np.float32)), dtype=np.float32)
        vrms = np.zeros(n, dtype=np.float32)
        vrms[: min(n, vrms_raw.size)] = vrms_raw[: min(n, vrms_raw.size)]

        sarg_ids = [idx_of[c] for c in SARGAM_CORE_CHARS if c in idx_of]
        ext_ids = [idx_of[c] for c in SARGAM_EXT_CHARS if c in idx_of]
        non_sarg_ids = [idx_of[c] for c in NON_SARGAM_CONS if c in idx_of]
        bol_obs_ids = [idx_of[c] for c in BOL_OBSTRUENTS if c in idx_of]
        ou_ids = [idx_of[c] for c in ("o", "u") if c in idx_of]
        a_id = idx_of.get("a", -1)

        tracks["has_roll"] = True
        tracks["vrms"] = vrms
        tracks["rms_ref"] = (
            float(np.percentile(vrms[fin], 90))
            if np.any(fin)
            else float(np.percentile(vrms, 90))
        )
        tracks["sarg_core"] = probs[:, sarg_ids].sum(axis=1) if sarg_ids else np.zeros(n, dtype=np.float32)
        tracks["sarg_ext"] = probs[:, ext_ids].sum(axis=1) if ext_ids else np.zeros(n, dtype=np.float32)
        tracks["non_sarg"] = probs[:, non_sarg_ids].sum(axis=1) if non_sarg_ids else np.zeros(n, dtype=np.float32)
        tracks["bol_obs"] = probs[:, bol_obs_ids].sum(axis=1) if bol_obs_ids else np.zeros(n, dtype=np.float32)
        tracks["ou"] = probs[:, ou_ids].sum(axis=1) if ou_ids else np.zeros(n, dtype=np.float32)
        tracks["vowel_a"] = probs[:, a_id] if a_id >= 0 else np.zeros(n, dtype=np.float32)
        tracks["nonblank"] = 1.0 - probs[:, 0]

        # Precompute multi-lag pitch-synchronized swara consonant expectations (60, 100, 140 ms)
        W_strict = np.zeros((12, probs.shape[1]), dtype=np.float32)
        W_ext = np.zeros((12, probs.shape[1]), dtype=np.float32)
        for si, sw in enumerate(SWARA_ORDER):
            c0 = SWARA_TO_CHARS[sw][0]
            if c0 in idx_of:
                W_strict[si, idx_of[c0]] = 1.0
            valid_cs = [idx_of[c] for c in SWARA_TO_CHARS[sw] if c in idx_of]
            for cid in valid_cs:
                W_ext[si, cid] = 1.0 / len(valid_cs)

        null_s_all = probs[:, sarg_ids].mean(axis=1) if sarg_ids else np.zeros(n, dtype=np.float32)
        null_e_all = probs[:, ext_ids].mean(axis=1) if ext_ids else np.zeros(n, dtype=np.float32)
        sync_lags: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for lag_ms in (60, 100, 140):
            lag = max(1, int(round((lag_ms / 1000.0) * fps)))
            es = np.zeros(n, dtype=np.float32)
            ee = np.zeros(n, dtype=np.float32)
            ns = np.zeros(n, dtype=np.float32)
            ne = np.zeros(n, dtype=np.float32)
            sw_aligned = np.full(n, -1, dtype=np.int16)
            if lag < n:
                idx_f = np.arange(n - lag)
                sw_l = sw_grid[idx_f + lag]
                ok = sw_l >= 0
                f_ok, s_ok = idx_f[ok], sw_l[ok]
                es[f_ok] = np.sum(probs[f_ok] * W_strict[s_ok], axis=1)
                ee[f_ok] = np.sum(probs[f_ok] * W_ext[s_ok], axis=1)
                ns[f_ok] = null_s_all[f_ok]
                ne[f_ok] = null_e_all[f_ok]
                sw_aligned[f_ok] = s_ok
            sync_lags.append((es, ns, ee, ne, sw_aligned))
        tracks["sync_lags"] = sync_lags

    return tracks


def _split_long_span(
    a: float,
    b: float,
    tracks: dict,
    *,
    max_len: float = 12.0,
    min_part: float = 3.5,
) -> list[tuple[float, float]]:
    """Subdivide an unbroken >max_len voiced Vilambit span at catch-breaths or acoustic shifts."""
    if b - a <= max_len:
        return [(a, b)]
    fps = tracks["fps"]
    i0 = max(0, int(round(a * fps)))
    i1 = min(tracks["n"], int(round(b * fps)))
    margin = int(round(min_part * fps))
    if i1 - i0 < 2 * margin:
        return [(a, b)]

    # 1. Prefer a genuine local vocal-RMS dip (catch-breath inside a long phrase)
    if tracks["has_roll"]:
        rms_s = ndi.uniform_filter1d(tracks["vrms"][i0:i1], size=max(1, int(round(0.25 * fps))))
        sub = rms_s[margin : len(rms_s) - margin]
        if sub.size > 0:
            k_min = int(np.argmin(sub)) + margin
            if float(rms_s[k_min]) < 0.22 * max(1e-5, tracks["rms_ref"]):
                t_split = (i0 + k_min) / fps
                return _split_long_span(a, t_split, tracks, max_len=max_len, min_part=min_part) + _split_long_span(
                    t_split, b, tracks, max_len=max_len, min_part=min_part
                )

    # 2. Otherwise split at the sharpest 2s-vs-2s velocity or upper-octave register shift
    win = int(round(2.0 * fps))
    vel_f = np.nan_to_num(tracks["vel"][i0:i1], nan=0.0)
    taar_f = (np.nan_to_num(tracks["c"][i0:i1], nan=0.0) >= 1150.0).astype(np.float32)
    best_k, best_sc = -1, -1.0
    step = max(1, int(round(0.25 * fps)))
    for k in range(margin, (i1 - i0) - margin, step):
        l0, r1 = max(0, k - win), min(i1 - i0, k + win)
        dv = abs(float(np.mean(vel_f[k:r1])) - float(np.mean(vel_f[l0:k]))) / 800.0
        dt_r = abs(float(np.mean(taar_f[k:r1])) - float(np.mean(taar_f[l0:k]))) * 2.5
        sc = dv + dt_r
        if sc > best_sc:
            best_sc, best_k = sc, k
    if best_k > 0 and best_sc >= 0.45:
        t_split = (i0 + best_k) / fps
        return _split_long_span(a, t_split, tracks, max_len=max_len, min_part=min_part) + _split_long_span(
            t_split, b, tracks, max_len=max_len, min_part=min_part
        )

    # 3. Steady throughout: split gently at midpoint so no 40s span acts as one monolith
    mid = 0.5 * (a + b)
    return _split_long_span(a, mid, tracks, max_len=max_len, min_part=min_part) + _split_long_span(
        mid, b, tracks, max_len=max_len, min_part=min_part
    )


def segment_avartan_phrases(
    tracks: dict,
    sams: list[float],
    taal_sections: list[dict],
    bandish_sections: list[dict] | None,
    duration: float,
) -> list[dict]:
    """Segment the recording into voiced avartan-anchored phrase units.

    - Outside taal sections / before first Sam: vocal breath phrases (Alap).
    - Inside taal sections, cycle by cycle (Sam_k -> Sam_{k+1}):
      1. Carve each verified Sam-anchored Mukhda/Antara occurrence intact (never bisecting Sam).
      2. Drut / fast Madhya (cycle <= 9.5 s): keep each avartan body atomic (split only on >=0.55 s silence).
      3. Vilambit / Ati-Vilambit / slow Madhya (cycle > 9.5 s): carve high-confidence non-mukhda
         bandish lines, then subdivide remaining body along natural vocal breath pauses.
    Every unit is trimmed strictly to voiced contour edges so silent rests are excluded.
    """
    fps = tracks["fps"]
    n = tracks["n"]
    voiced = tracks["voiced"].copy()
    if tracks["has_roll"]:
        voiced = voiced & (tracks["vrms"] >= 0.04 * max(1e-5, tracks["rms_ref"]))

    def trim_voiced(a: float, b: float) -> tuple[float, float] | None:
        i0 = max(0, int(round(a * fps)))
        i1 = min(n, int(round(b * fps)))
        if i1 <= i0:
            return None
        nz = np.flatnonzero(voiced[i0:i1])
        if nz.size < int(round(0.35 * fps)):
            return None
        return ((i0 + int(nz[0])) / fps, (i0 + int(nz[-1]) + 1) / fps)

    def split_breaths(a: float, b: float, min_gap_s: float = 0.38) -> list[tuple[float, float]]:
        i0 = max(0, int(round(a * fps)))
        i1 = min(n, int(round(b * fps)))
        if i1 - i0 < int(round(0.35 * fps)):
            return []
        v = voiced[i0:i1]
        if not np.any(v):
            return []
        gap_f = max(1, int(round(min_gap_s * fps)))
        closed = ndi.binary_closing(v, structure=np.ones(gap_f, dtype=bool))
        pad = np.concatenate([[False], closed, [False]])
        st = np.where(~pad[:-1] & pad[1:])[0]
        en = np.where(pad[:-1] & ~pad[1:])[0]
        out: list[tuple[float, float]] = []
        for s, e in zip(st, en):
            nz = np.flatnonzero(v[s:e])
            if nz.size == 0:
                continue
            t0 = (i0 + s + int(nz[0])) / fps
            t1 = (i0 + s + int(nz[-1]) + 1) / fps
            if t1 - t0 >= 0.50:
                out.append((t0, t1))
        return out

    b_secs = bandish_sections or []
    tarana_spans = [
        (float(s.get("start") or 0.0), float(s.get("end") or duration))
        for s in b_secs
        if _is_tarana_section(s)
    ]

    def in_tarana(a: float, b: float) -> bool:
        mid = 0.5 * (a + b)
        return any(ts0 <= mid <= ts1 for ts0, ts1 in tarana_spans)

    # Collect Sam-anchored Mukhda/Antara occurrences and standalone high-confidence non-mukhda lines
    sam_occ: dict[float, tuple[float, float, float, str, bool]] = {}
    line_anchors: list[tuple[float, float, float, str]] = []
    for sec in b_secs:
        mukh_idx = _mukhda_line_index(sec)
        for o in sec.get("occurrences") or []:
            if "sam" not in o:
                continue
            sam_t = round(float(o["sam"]), 3)
            sam_occ[sam_t] = (
                float(o["start"]),
                float(o["end"]),
                float(o.get("score", 0.0)),
                str(o.get("part", "sthayi")),
                bool(o.get("rescued", False)),
            )
        for lo in sec.get("line_occurrences") or []:
            if "sam" in lo:
                continue
            part = str(lo.get("part", "sthayi"))
            lidx = int(lo.get("line_idx", 0))
            sc = float(lo.get("score", 0.0))
            if (part == "antara" or lidx != mukh_idx) and sc >= 0.44:
                line_anchors.append((float(lo["start"]), float(lo["end"]), sc, part))
    line_anchors.sort(key=lambda x: x[0])

    def carve_lines(a: float, b: float, ctx: str, cyc: float | None, matras: int | None) -> list[dict]:
        hits = [la for la in line_anchors if min(b, la[1]) - max(a, la[0]) >= 0.8]
        out: list[dict] = []
        cur = a
        for la0, la1, sc, part in hits:
            la0c, la1c = max(cur, la0), min(b, la1)
            if la0c - cur >= 0.6:
                for ba, bb in split_breaths(cur, la0c):
                    for sa, sb in _split_long_span(ba, bb, tracks):
                        out.append({
                            "start": sa, "end": sb, "ctx": ctx, "cyc": cyc, "matras": matras,
                            "anchor": None, "tarana": in_tarana(sa, sb),
                        })
            tv = trim_voiced(la0c, la1c)
            if tv:
                out.append({
                    "start": tv[0], "end": tv[1], "ctx": ctx, "cyc": cyc, "matras": matras,
                    "anchor": ("line", sc, part, False), "tarana": in_tarana(tv[0], tv[1]),
                })
            cur = max(cur, la1c)
        if b - cur >= 0.6:
            for ba, bb in split_breaths(cur, b):
                for sa, sb in _split_long_span(ba, bb, tracks):
                    out.append({
                        "start": sa, "end": sb, "ctx": ctx, "cyc": cyc, "matras": matras,
                        "anchor": None, "tarana": in_tarana(sa, sb),
                    })
        return out

    units: list[dict] = []
    sec_bounds: list[tuple[float, float, dict]] = []
    if taal_sections:
        for sec in taal_sections:
            s0 = float(sec["start"]) if sec.get("start") is not None else 0.0
            s1 = float(sec["end"]) if sec.get("end") is not None else duration
            if s1 > s0:
                sec_bounds.append((s0, s1, sec))
        sec_bounds.sort(key=lambda x: x[0])
    elif sams:
        sec_bounds.append((max(0.0, sams[0] - 1.5), duration, {}))

    # Unmetered Alap intervals:
    # - Before first taal section: opening Alap (`alap_opening`)
    # - Between taal sections: only genuine interludes (>= ALAP_GAP_MIN_S) with >= ALAP_GAP_SILENCE_LEAD_S
    #   pause after the preceding section end (`alap_gap`), so singing carrying past a section end is never
    #   mislabeled as Alap.
    # - After the last taal section: never Alap (closing continuations are left unlabeled).
    # - No taal/sam metadata at all: `alap_unannotated` (requires slow dynamics to label Alap).
    if not sec_bounds:
        for ba, bb in split_breaths(0.0, duration, min_gap_s=0.55):
            units.append({
                "start": ba, "end": bb, "ctx": "alap_unannotated", "cyc": None, "matras": None,
                "anchor": None, "tarana": False,
            })
    else:
        first_s0 = sec_bounds[0][0]
        if first_s0 >= 1.5:
            for ba, bb in split_breaths(0.0, first_s0, min_gap_s=0.55):
                units.append({
                    "start": ba, "end": bb, "ctx": "alap_opening", "cyc": None, "matras": None,
                    "anchor": None, "tarana": False,
                })
        prev_s1 = sec_bounds[0][1]
        for s0, s1, _ in sec_bounds[1:]:
            if s0 - prev_s1 >= ALAP_GAP_MIN_S:
                for ba, bb in split_breaths(prev_s1, s0, min_gap_s=0.55):
                    # Require a genuine pause after the previous section ended before calling Alap
                    if ba - prev_s1 >= ALAP_GAP_SILENCE_LEAD_S:
                        units.append({
                            "start": ba, "end": bb, "ctx": "alap_gap", "cyc": None, "matras": None,
                            "anchor": None, "tarana": False,
                        })
            prev_s1 = max(prev_s1, s1)

    # Metered sections: avartan-by-avartan
    sorted_sams = sorted(float(t) for t in sams)
    used_sams: set[int] = set()
    for s0, s1, sec in sec_bounds:
        ss_idx = [idx for idx, t in enumerate(sorted_sams) if idx not in used_sams and s0 - 0.5 <= t <= s1 + 0.5]
        used_sams.update(ss_idx)
        ss = [sorted_sams[idx] for idx in ss_idx]
        matras = int(sec["matras"]) if sec.get("matras") else None
        if len(ss) < 2:
            units.extend(carve_lines(s0, s1, "metered", None, matras))
            continue

        # Pre-first-Sam pickup inside section
        first_occ = sam_occ.get(round(ss[0], 3))
        end0 = first_occ[0] if first_occ else ss[0]
        if end0 - s0 >= 0.7:
            units.extend(carve_lines(s0, end0, "body", ss[1] - ss[0], matras))

        for k, t_sam in enumerate(ss):
            occ = sam_occ.get(round(t_sam, 3))
            if occ is not None:
                tv = trim_voiced(max(s0, occ[0]), min(s1, occ[1]))
                if tv:
                    cyc_here = (ss[k + 1] - t_sam) if k + 1 < len(ss) else (t_sam - ss[k - 1])
                    units.append({
                        "start": tv[0], "end": tv[1], "ctx": "mukhda", "cyc": cyc_here,
                        "matras": matras, "anchor": ("occ", occ[2], occ[3], occ[4]),
                        "tarana": in_tarana(tv[0], tv[1]),
                    })
                body_start = occ[1]
            else:
                body_start = t_sam

            if k + 1 < len(ss):
                next_sam = ss[k + 1]
                cyc = next_sam - t_sam
                next_occ = sam_occ.get(round(next_sam, 3))
                body_end = next_occ[0] if next_occ else next_sam
                if body_end - body_start < 0.6:
                    continue
                if cyc <= DRUT_SEGMENT_MAX_CYC_S:
                    # Drut / fast Madhya: avartan body is atomic unless interrupted by >=0.55s silence
                    for ba, bb in split_breaths(body_start, body_end, min_gap_s=0.55):
                        units.append({
                            "start": ba, "end": bb, "ctx": "drut_body", "cyc": cyc,
                            "matras": matras, "anchor": None, "tarana": in_tarana(ba, bb),
                        })
                else:
                    # Vilambit / Ati-Vilambit / slow Madhya: subdivide by curated lines & vocal breaths
                    units.extend(carve_lines(body_start, body_end, "vil_body", cyc, matras))
            elif s1 - body_start >= 0.7:
                units.extend(carve_lines(body_start, s1, "tail", t_sam - ss[k - 1], matras))

    units.sort(key=lambda u: (u["start"], u["end"]))
    # Guarantee strictly disjoint, monotonic intervals (e.g. if fast Drut Mukhdas touch)
    disjoint: list[dict] = []
    for u in units:
        if disjoint and u["start"] < disjoint[-1]["end"]:
            u = {**u, "start": disjoint[-1]["end"]}
        if u["end"] - u["start"] >= 0.45:
            disjoint.append(u)
    return disjoint


def _distinct_matched_swaras(
    es: np.ndarray,
    ns: np.ndarray,
    sw_al: np.ndarray,
    i0: int,
    i1: int,
) -> int:
    """Count distinct pitch classes whose expected swara consonant exceeds null baseline."""
    sub_sw = sw_al[i0:i1]
    valid = sub_sw >= 0
    if not np.any(valid):
        return 0
    sub_es = es[i0:i1][valid]
    sub_ns = ns[i0:i1][valid]
    sw_v = sub_sw[valid]
    matched = 0
    for si in np.unique(sw_v):
        m = sw_v == si
        ns_sum = float(sub_ns[m].sum())
        es_sum = float(sub_es[m].sum())
        if es_sum >= 0.14 and ns_sum > 1e-4 and (es_sum / ns_sum) >= 1.45:
            matched += 1
    return matched


def _classify_unit(
    unit: dict,
    tracks: dict,
    rec_med_cons: float,
    gamak_mask: np.ndarray,
) -> dict:
    """Precision-first, confidence-gated classification for one avartan/phrase unit.

    Returns a copy of `unit` enriched with `type` (str or None when ambiguous),
    `conf`, and key diagnostics used for conservative phrase continuity.
    """
    fps = tracks["fps"]
    a, b = float(unit["start"]), float(unit["end"])
    i0 = max(0, int(round(a * fps)))
    i1 = min(tracks["n"], int(round(b * fps)))
    dur_u = b - a
    v_mask = tracks["voiced"][i0:i1]
    vdur = float(v_mask.sum()) / fps
    vfrac = vdur / max(1e-4, dur_u)

    base = {**unit, "type": None, "conf": 0.0, "sync_ext": 0.0, "ou": 0.0, "med_vel": 0.0, "sc_rate": 0.0}
    if dur_u < 0.75 or vdur < 0.60 or vfrac < 0.45:
        return base

    cv = tracks["c"][i0:i1][v_mask]
    vv_raw = tracks["vel"][i0:i1][v_mask]
    vv = vv_raw[np.isfinite(vv_raw)]
    med_vel = float(np.median(vv)) if vv.size > 0 else 0.0
    span_c = float(np.percentile(cv, 95) - np.percentile(cv, 5))
    taar_s = float(np.sum(cv >= 1150.0)) / fps
    taar_frac = taar_s / max(0.1, vdur)
    gamak_frac = float(gamak_mask[i0:i1][v_mask].mean()) if gamak_mask.size >= i1 else 0.0

    sw_v = tracks["sw"][i0:i1][v_mask]
    if sw_v.size >= 3:
        sw_sm = ndi.median_filter(sw_v, size=3)
        trans_rate = float(np.sum(sw_sm[1:] != sw_sm[:-1])) / max(0.2, vdur)
        n_uniq_sw = int(np.unique(sw_sm[sw_sm >= 0]).size)
    else:
        trans_rate, n_uniq_sw = 0.0, 0

    ctx = unit["ctx"]
    if ctx == "alap_opening":
        if vdur >= 1.5 and med_vel <= 1200.0:
            base["type"], base["conf"] = "alap", 0.90
        return base
    if ctx in ("alap_gap", "alap_unannotated"):
        if vdur >= 1.5 and med_vel <= 1050.0 and trans_rate <= 4.2:
            base["type"], base["conf"] = "alap", 0.85
        return base

    cons_rate = sc_rate = hard_rate = sarg_share = sarg_ext_share = ou_frac = a_frac = 0.0
    sync_strict = sync_ext = null_s_rate = 0.0
    matched_swaras = 0

    if tracks["has_roll"]:
        sc_m = float(tracks["sarg_core"][i0:i1].sum())
        se_m = float(tracks["sarg_ext"][i0:i1].sum())
        ns_m = float(tracks["non_sarg"][i0:i1].sum())
        bo_m = float(tracks["bol_obs"][i0:i1].sum())
        nb_m = float(tracks["nonblank"][i0:i1].sum())

        sc_rate = sc_m / max(0.2, vdur)
        cons_rate = (se_m + bo_m) / max(0.2, vdur)
        hard_rate = bo_m / max(0.2, vdur)
        sarg_share = sc_m / max(1e-4, sc_m + ns_m)
        sarg_ext_share = se_m / max(1e-4, se_m + ns_m)
        ou_frac = float(tracks["ou"][i0:i1].sum()) / max(1e-4, nb_m)
        a_frac = float(tracks["vowel_a"][i0:i1].sum()) / max(1e-4, nb_m)

        best_lag_idx = -1
        for li, (es, ns, ee, ne, sw_al) in enumerate(tracks["sync_lags"]):
            ns_w = float(ns[i0:i1].sum())
            ne_w = float(ne[i0:i1].sum())
            ns_r = ns_w / max(0.2, vdur)
            if ns_w >= 0.14 and ns_r >= 0.09:
                s_val = float(es[i0:i1].sum()) / ns_w
                null_s_rate = max(null_s_rate, ns_r)
                if s_val > sync_strict:
                    sync_strict = s_val
                    best_lag_idx = li
            if ne_w >= 0.14 and (ne_w / max(0.2, vdur)) >= 0.09:
                sync_ext = max(sync_ext, float(ee[i0:i1].sum()) / ne_w)

        if best_lag_idx >= 0:
            es_b, ns_b, _, _, sw_al_b = tracks["sync_lags"][best_lag_idx]
            matched_swaras = _distinct_matched_swaras(es_b, ns_b, sw_al_b, i0, i1)

    base["sync_ext"] = sync_ext
    base["ou"] = ou_frac
    base["med_vel"] = med_vel
    base["sc_rate"] = sc_rate

    is_drut_tempo = unit["cyc"] is not None and float(unit["cyc"]) <= DRUT_TEMPO_MAX_CYC_S

    # Tempo-aware sustained melodic dynamics (deliberate gray zone between slow & fast -> None)
    med_v_fast = 1550.0 if is_drut_tempo else 1400.0
    tr_fast = 5.5 if is_drut_tempo else 4.8
    is_fast = (
        (med_vel >= med_v_fast and span_c >= 520.0 and trans_rate >= tr_fast)
        or (med_vel >= med_v_fast + 450.0 and span_c >= 450.0 and trans_rate >= tr_fast - 0.6)
    )
    is_slow = (med_vel <= 880.0 and trans_rate <= 4.2)

    # High-precision vocal modes
    is_sargam = (
        not unit["tarana"]
        and tracks["has_roll"]
        and null_s_rate >= 0.10
        and sc_rate >= 0.90
        and n_uniq_sw >= 3
        and matched_swaras >= 2
        and trans_rate >= 2.2
        and ou_frac <= 0.045
        and (
            (sync_strict >= 2.15 and sarg_share >= 0.65)
            or (sync_strict >= 1.90 and sync_ext >= 1.80 and sarg_ext_share >= 0.76 and ou_frac <= 0.035)
        )
    )
    is_bol_fast = (
        tracks["has_roll"]
        and not is_sargam
        and gamak_frac < 0.35
        and (
            (hard_rate >= 0.65 and cons_rate >= max(2.2, 1.25 * rec_med_cons) and a_frac <= 0.34)
            or (ou_frac >= 0.080 and cons_rate >= 2.0 and hard_rate >= 0.35)
        )
    )
    is_bol_slow = (
        tracks["has_roll"]
        and not is_sargam
        and cons_rate >= max(2.15, 1.25 * rec_med_cons)
        and (hard_rate >= 0.55 or ou_frac >= 0.075)
        and a_frac <= 0.34
    )

    lbl: str | None = None
    conf = 0.0
    anc = unit["anchor"]

    # 1. Tarana sections: Bandish (mukhda/antara) or Taan or Tarana (never Sargam)
    if unit["tarana"]:
        if anc is not None and anc[1] >= 0.30 and not is_fast:
            lbl, conf = "bandish", min(0.95, 0.55 + anc[1])
        elif is_fast and (not tracks["has_roll"] or a_frac >= 0.28 or hard_rate <= 0.50):
            lbl, conf = "taan", 0.85
        elif vdur >= 1.0:
            lbl, conf = "tarana", 0.85

    # 2. Verified Bandish / Mukhda anchors from bandish.json
    elif anc is not None:
        a_kind, a_sc, _a_part, a_resc = anc
        # Weak rescued Mukhda can yield to unmistakable multi-swara Sargam
        if a_resc and is_sargam and sync_strict >= 2.30:
            lbl = "sargam_taan" if is_fast else "sargam"
            conf = min(0.94, 0.55 + 0.12 * sync_strict)
        elif a_kind == "occ" and (a_sc >= 0.28 or (a_resc and not is_fast)) and not (is_fast and a_sc < 0.35):
            lbl, conf = "bandish", min(0.95, 0.45 + a_sc)
        elif a_kind == "line" and a_sc >= 0.44 and not is_sargam and not is_fast:
            lbl, conf = "bandish", min(0.92, 0.45 + a_sc)

    # 3. Unanchored phrases: classify only when confident, else stay unlabeled (None)
    if lbl is None:
        if is_sargam:
            if is_fast or (med_vel >= 1300.0 and span_c >= 650.0 and trans_rate >= 4.8):
                lbl = "sargam_taan"
            else:
                lbl = "sargam"
            conf = min(0.95, 0.55 + 0.12 * sync_strict)
        elif is_fast:
            if is_bol_fast:
                lbl, conf = "bol_taan", 0.82
            elif not tracks["has_roll"] or hard_rate <= 0.50 or a_frac >= 0.28 or gamak_frac >= 0.30:
                lbl, conf = "taan", 0.85
        elif taar_frac >= 0.58 and taar_s >= 1.6 and med_vel <= 1150.0:
            lbl, conf = "taar", min(0.94, 0.55 + 0.40 * taar_frac)
        elif is_slow:
            if is_bol_slow:
                lbl, conf = "bol_alap", 0.78
            elif med_vel <= 800.0 and trans_rate <= 3.8 and vdur >= 1.2:
                lbl, conf = "vistar", 0.82

    base["type"] = lbl
    base["conf"] = round(conf, 2)
    return base


def detect_phases(
    perf: dict,
    sams: list[float],
    taal_sections: list[dict],
    roll: dict | None,
    duration: float,
    *,
    bandish_sections: list[dict] | None = None,
    gamaks: list[dict] | None = None,
) -> list[dict]:
    """Detect smooth, high-precision macro phases at avartan & breath-phrase granularity.

    Uses only automated pipeline signals (`performance.json` contour, `phonetic_roll.npz`,
    `sam.json`, `taal.json`, `bandish.json`, and detected `gamak` events). Ambiguous
    phrases remain unlabeled rather than risking false-positive phase tags.
    """
    if duration <= 0.0:
        return []

    tracks = _build_signal_tracks(perf, roll, duration)
    units = segment_avartan_phrases(tracks, sams, taal_sections, bandish_sections, duration)
    if not units:
        return []

    fps = tracks["fps"]
    # Per-recording consonant baseline so muted vintage tape and bright modern audio both calibrate cleanly
    unit_cons: list[float] = []
    if tracks["has_roll"]:
        for u in units:
            i0 = max(0, int(round(u["start"] * fps)))
            i1 = min(tracks["n"], int(round(u["end"] * fps)))
            vdur = float(tracks["voiced"][i0:i1].sum()) / fps
            if vdur >= 1.0:
                cm = float(tracks["sarg_ext"][i0:i1].sum() + tracks["bol_obs"][i0:i1].sum())
                unit_cons.append(cm / vdur)
    rec_med_cons = float(np.median(unit_cons)) if unit_cons else 1.8

    gamak_mask = np.zeros(tracks["n"], dtype=bool)
    for g in gamaks or []:
        g0 = max(0, int(round(float(g["start"]) * fps)))
        g1 = min(tracks["n"], int(round(float(g["end"]) * fps)))
        gamak_mask[g0:g1] = True

    classified = [_classify_unit(u, tracks, rec_med_cons, gamak_mask) for u in units]

    # Conservative phrase-level continuity: carry Sargam across a single borderline phrase
    # sitting directly between two confident Sargam/Sargam-Taan phrases.
    for i in range(1, len(classified) - 1):
        c = classified[i]
        if c["type"] is None and not c["tarana"] and c["anchor"] is None:
            prev_u, next_u = classified[i - 1], classified[i + 1]
            if prev_u["type"] in ("sargam", "sargam_taan") and next_u["type"] in ("sargam", "sargam_taan"):
                if c["start"] - prev_u["end"] <= 2.2 and next_u["start"] - c["end"] <= 2.2:
                    if c["sync_ext"] >= 1.40 and c["sc_rate"] >= 0.65 and c["ou"] <= 0.045:
                        c["type"] = "sargam_taan" if c["med_vel"] >= 1350.0 else "sargam"
                        c["conf"] = 0.72

    # Calm Drut display: omit brief <2.2s Bandish blips sandwiched inside identical Taan/Sargam runs
    # (the bottom #bandish-line still lights up on Sam independently).
    for i in range(1, len(classified) - 1):
        c = classified[i]
        if c["type"] == "bandish" and (c["end"] - c["start"]) < 2.2 and c["cyc"] is not None and float(c["cyc"]) <= 6.0:
            prev_u, next_u = classified[i - 1], classified[i + 1]
            if prev_u["type"] == next_u["type"] and prev_u["type"] in ("taan", "bol_taan", "sargam", "sargam_taan"):
                c["type"] = None

    # Merge immediately adjacent identical phrases across short breath pauses (<=1.6s).
    # Never merge across an abstained (None) phrase in between.
    merged: list[dict] = []
    prev_merged_idx = -2
    for ci, c in enumerate(classified):
        t_lbl = c["type"]
        if t_lbl is None:
            continue
        if (
            merged
            and prev_merged_idx == ci - 1
            and merged[-1]["type"] == t_lbl
            and (c["start"] - merged[-1]["end"]) <= 1.6
        ):
            merged[-1]["end"] = round(float(c["end"]), 2)
            merged[-1]["conf"] = round(max(float(merged[-1]["conf"]), float(c["conf"])), 2)
        else:
            disp, parent, _ = PHASE_META[t_lbl]
            merged.append({
                "start": round(float(c["start"]), 2),
                "end": round(float(c["end"]), 2),
                "type": t_lbl,
                "label": disp,
                "parent": parent,
                "conf": round(float(c["conf"]), 2),
            })
        prev_merged_idx = ci

    return [m for m in merged if (m["end"] - m["start"]) >= PHASE_META[m["type"]][2]]


def merge_curated_tihais(detected: list[dict], d: Path) -> list[dict]:
    """Merge listener-confirmed tihais from corrections.json into detected tihais.
    Curated entries override any overlapping automatic detection and keep start-order."""
    cp = d / "corrections.json"
    if not cp.exists():
        return detected
    raw = json.loads(cp.read_text()).get("tihai", [])
    if not raw:
        return detected
    curated: list[dict] = []
    for c in raw:
        pulses = [round(float(p), 2) for p in c["pulses"]]
        if len(pulses) < 2:
            continue
        period = round(float(c.get("period_s", (pulses[-1] - pulses[0]) / (len(pulses) - 1))), 2)
        sam = round(float(c["sam"]), 3) if c.get("sam") is not None else None
        start = round(float(c.get("start", max(0.0, pulses[0] - 0.1))), 2)
        default_end = max(pulses[-1] + period, (sam + 0.15) if sam is not None else 0.0)
        end = round(float(c.get("end", default_end)), 2)
        entry = {
            "start": start,
            "end": end,
            "period_s": period,
            "pulses": pulses,
            "score": round(float(c.get("score", 1.0)), 3),
            "source": "listener",
        }
        if sam is not None:
            entry["sam"] = sam
        curated.append(entry)
    kept = [
        t for t in detected
        if not any(not (t["end"] < c["start"] or t["start"] > c["end"]) for c in curated)
    ]
    return sorted(kept + curated, key=lambda x: x["start"])


def _load_roll_for_dir(slug: str, d: Path, *, data_dir: Path | None, model_ctx=None) -> dict | None:
    rp = phonetic_roll_path(d)
    wav = d / "work" / "vocals.wav"
    if rp.is_file():
        if data_dir is None and wav.is_file():
            return load_phonetic_roll(slug, model_ctx=model_ctx)
        z = np.load(rp, allow_pickle=False)
        return {k: (float(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files}
    if wav.is_file():
        if data_dir is None:
            return load_phonetic_roll(slug, model_ctx=model_ctx)
        from .phonetic_roll import build_phonetic_roll
        return build_phonetic_roll(wav, rp, model_ctx=model_ctx)
    return None


def analyze_recording(
    slug: str,
    *,
    aligner_bundle=None,
    events_only: bool = False,
    refresh_events: bool = False,
    data_dir: Path | None = None,
) -> dict:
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

    sams: list[float] = []
    if (d / "sam.json").exists():
        sams = [float(s["t"]) for s in json.loads((d / "sam.json").read_text()).get("sams", [])]
    taal_sections: list[dict] = []
    if (d / "taal.json").exists():
        taal_sections = json.loads((d / "taal.json").read_text()).get("sections", [])
    bandish_sections: list[dict] = []
    if (d / "bandish.json").exists():
        bandish_sections = json.loads((d / "bandish.json").read_text()).get("sections", [])

    e_path = d / "expression.json"
    existing_expr = json.loads(e_path.read_text()) if e_path.exists() else None

    # When performance.json already has phase_notes applied, preserve existing raw-note events
    # (pakad/andolan) unless --events-only or --refresh-events is explicitly requested.
    reuse_events = (
        not events_only
        and not refresh_events
        and bool(perf.get("phase_notes"))
        and isinstance(existing_expr, dict)
        and isinstance(existing_expr.get("events"), dict)
    )
    if reuse_events:
        ev = existing_expr["events"]
        meends = ev.get("meend", [])
        andolans = ev.get("andolan", [])
        gamaks = ev.get("gamak", [])
        pakads = ev.get("pakad", [])
        tihais = ev.get("tihai", [])
    else:
        meends = detect_meends(contour)
        andolans = detect_andolans(contour, notes, perf)
        gamaks = detect_gamaks(contour, env_arr, env_step)
        pakads = detect_pakads(notes, perf)
        tihais = merge_curated_tihais(detect_tihais(contour, env_arr, env_step, sams, duration), d)

    if events_only:
        if existing_expr is None:
            raise FileNotFoundError(f"Missing {e_path}; cannot run --events-only without existing phases")
        phases = existing_expr.get("phases", [])
    else:
        roll = _load_roll_for_dir(slug, d, data_dir=data_dir, model_ctx=aligner_bundle)
        if roll is not None and "dur" in roll:
            duration = max(duration, float(roll["dur"]))
        phases = detect_phases(
            perf,
            sams,
            taal_sections,
            roll,
            duration,
            bandish_sections=bandish_sections,
            gamaks=gamaks,
        )

    out = {
        "schema": "hindustani-expression-v1",
        "slug": slug,
        "phases": phases,
        "events": {
            "meend": meends,
            "andolan": andolans,
            "gamak": gamaks,
            "pakad": pakads,
            "tihai": tihais,
        },
        "stats": {
            "phases": {k: sum(1 for p in phases if p["type"] == k) for k in PHASE_ORDER},
            "events": {
                "meend": len(meends),
                "andolan": len(andolans),
                "gamak": len(gamaks),
                "pakad": len(pakads),
                "tihai": len(tihais),
            },
        },
    }
    e_path.write_text(json.dumps(out, separators=(",", ":")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect Hindustani musical expression phases and ornaments.")
    ap.add_argument("slug", help="Recording folder name under data/, or 'all' for every catalog track")
    ap.add_argument(
        "--events-only",
        action="store_true",
        help="Keep existing phases in expression.json and only refresh events (meend/andolan/gamak/pakad/tihai)",
    )
    ap.add_argument(
        "--refresh-events",
        action="store_true",
        help="Recompute ornament events even when performance.json already has phase_notes applied",
    )
    args = ap.parse_args()
    if args.slug == "all":
        cat = json.loads((DATA.parent / "player" / "catalog.json").read_text())
        for item in cat:
            res = analyze_recording(
                item["id"],
                events_only=args.events_only,
                refresh_events=args.refresh_events,
            )
            print(f"=== {item['id']} ===", res["stats"]["phases"], flush=True)
    else:
        res = analyze_recording(
            args.slug,
            events_only=args.events_only,
            refresh_events=args.refresh_events,
        )
        print(f"=== {args.slug} ===", res["stats"])


if __name__ == "__main__":
    main()
