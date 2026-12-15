#!/usr/bin/env python3
"""Detect Hindustani musical expression phases and micro-ornaments for a recording.

Reads:
  data/<slug>/performance.json  (TorchFCPE contour, calibrated notes, envelope, raga/ragas)
  data/<slug>/sam.json          (tracked Sams, optional)
  data/<slug>/taal.json         (section boundaries, optional)
  data/<slug>/work/vocals.wav   (isolated vocal stem, for MMS_FA phonetic Sargam check)

Writes:
  data/<slug>/expression.json   (macro phases + micro artistry events)

    .venv/bin/python -m pipeline.analyze_performance todi-ghulam-ali
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .raga import ANDOLIT, PAKADS
from .run import DATA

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


def extract_phonetic_grid(
    wav_path: Path,
    notes: list[dict],
    duration: float,
    *,
    aligner_bundle=None,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Run MMS_FA once in <=12s chunks over vocals.wav to produce 1-second phonetic features.

    Returns dict of 1-second arrays (length = ceil(duration)):
      sargam_pulses: consonant pulses in {s,r,g,m,p,d,n}
      other_pulses:  consonant pulses outside {s,r,g,m,p,d,n}
      match_pulses:  sargam consonant pulses whose heard letter matches TorchFCPE swara
      vowel_a_frac:  fraction of active phonetic frames on open vowel 'a'
    """
    n_sec = max(1, int(np.ceil(duration)))
    sargam_pulses = np.zeros(n_sec, dtype=np.float32)
    other_pulses = np.zeros(n_sec, dtype=np.float32)
    match_pulses = np.zeros(n_sec, dtype=np.float32)
    vowel_a_cnt = np.zeros(n_sec, dtype=np.float32)
    active_cnt = np.zeros(n_sec, dtype=np.float32)

    if not wav_path.exists():
        return {
            "sargam_pulses": sargam_pulses,
            "other_pulses": other_pulses,
            "match_pulses": match_pulses,
            "vowel_a_frac": np.zeros(n_sec, dtype=np.float32),
        }

    wav_mtime = wav_path.stat().st_mtime
    if cache_path is not None and cache_path.exists():
        try:
            z = np.load(cache_path)
            if (
                abs(float(z["wav_mtime"]) - wav_mtime) < 1.0
                and int(z["sargam_pulses"].size) == n_sec
            ):
                return {
                    "sargam_pulses": z["sargam_pulses"].astype(np.float32),
                    "other_pulses": z["other_pulses"].astype(np.float32),
                    "match_pulses": z["match_pulses"].astype(np.float32),
                    "vowel_a_frac": z["vowel_a_frac"].astype(np.float32),
                }
        except Exception:
            pass

    import subprocess
    import torch
    import torchaudio

    if aligner_bundle is None:
        bundle = torchaudio.pipelines.MMS_FA
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        model = bundle.get_model(with_star=False).to(device)
        model.eval()
        labels = bundle.get_labels(star=None)
    else:
        bundle, device, model, labels = aligner_bundle

    idx_of = {ch: i for i, ch in enumerate(labels)}
    char_of = {i: ch for i, ch in enumerate(labels)}
    sargam_ids = {idx_of[c] for c in SARGAM_CHAR_TO_SWARAS if c in idx_of}
    other_cons_ids = {
        i for i, ch in enumerate(labels)
        if ch.isalpha() and ch not in set("aeiouy") and i not in sargam_ids
    }
    vowel_a_id = idx_of.get("a", -1)

    # Read and resample once to MMS_FA 16 kHz mono via ffmpeg (~0.4s for a 30-min track)
    target_sr = int(bundle.sample_rate)
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(wav_path), "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"],
            check=True,
            capture_output=True,
        )
        y_full = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except Exception:
        y_full, sr = sf.read(wav_path, dtype="float32")
        if y_full.ndim > 1:
            y_full = y_full.mean(axis=1)
        if sr != target_sr:
            y_full = torchaudio.functional.resample(torch.from_numpy(y_full), sr, target_sr).numpy()

    note_times = np.array([n["t"] for n in notes], dtype=np.float64)
    # Precompute 1s note density: MMS_FA is only needed on chunks with active fast articulation
    # (Sargam requires >=7.5 notes/s, Taan >=10.0 notes/s; keep a generous 5.5 notes/s safety margin).
    note_sec = np.zeros(n_sec, dtype=np.float32)
    for n in notes:
        bi = min(n_sec - 1, max(0, int(n["t"])))
        note_sec[bi] += 1.0
    fast_sec = np.convolve(note_sec, np.ones(5, dtype=np.float32) / 5.0, mode="same") >= 5.5

    chunk_n = int(round(12.0 * target_sr))  # safely below Apple MPS conv1d 65536 limit
    min_n = int(round(0.35 * target_sr))
    i0 = 0
    total_n = y_full.size
    while i0 < total_n - min_n:
        i1 = min(total_n, i0 + chunk_n)
        s0 = max(0, int(i0 / target_sr) - 2)
        s1 = min(n_sec, int(np.ceil(i1 / target_sr)) + 2)
        if not np.any(fast_sec[s0:s1]):
            i0 = i1
            continue
        y = y_full[i0:i1]
        if float(np.sqrt(np.mean(y * y))) < 0.006:
            i0 = i1
            continue
        wf = torch.from_numpy(y).unsqueeze(0).to(device)
        with torch.inference_mode():
            em, _ = model(wf)
            probs = torch.softmax(em[0].cpu(), dim=-1).numpy()
        actual_t0 = i0 / target_sr
        actual_dur = (i1 - i0) / target_sr
        T = probs.shape[0]
        dt = actual_dur / max(1, T)

        top = probs[:, 1:].argmax(axis=1) + 1
        top_p = probs[:, 1:].max(axis=1)
        prev_tok = -1
        for fi in range(T):
            p = float(top_p[fi])
            t_frame = actual_t0 + (fi + 0.5) * dt
            bi = min(n_sec - 1, max(0, int(t_frame)))
            if p <= 0.25:
                prev_tok = -1
                continue
            tok = int(top[fi])
            active_cnt[bi] += 1.0
            if tok == vowel_a_id:
                vowel_a_cnt[bi] += 1.0
            if tok != prev_tok:
                if tok in sargam_ids:
                    sargam_pulses[bi] += 1.0
                    ch = char_of[tok]
                    # Consonant onset often leads the sung pitch by 20-120 ms
                    sw = _note_swara_at(notes, note_times, t_frame + 0.06, tol=0.14)
                    if sw and sw in SARGAM_CHAR_TO_SWARAS[ch]:
                        match_pulses[bi] += 1.0
                elif tok in other_cons_ids:
                    other_pulses[bi] += 1.0
            prev_tok = tok
        i0 = i1

    vowel_a_frac = vowel_a_cnt / np.maximum(1.0, active_cnt)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            wav_mtime=np.array(wav_mtime, dtype=np.float64),
            sargam_pulses=sargam_pulses,
            other_pulses=other_pulses,
            match_pulses=match_pulses,
            vowel_a_frac=vowel_a_frac,
        )
    return {
        "sargam_pulses": sargam_pulses,
        "other_pulses": other_pulses,
        "match_pulses": match_pulses,
        "vowel_a_frac": vowel_a_frac,
    }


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
        # Light 70 ms smoothing removes tiny jitter while preserving true glide shape
        k = 7
        sm = np.convolve(a, np.ones(k) / k, mode="valid")
        off_t = t0 + (k // 2) * step
        diffs = np.diff(sm)
        i = 0
        n = sm.size
        while i < n - min_f:
            # Find maximal monotonic run (allowing up to 12% tiny opposite-sign wobble)
            # Check both ascending and descending candidates starting at i
            if abs(diffs[i]) < 1.2:
                i += 1
                continue
            sgn = 1.0 if diffs[i] > 0 else -1.0
            j = i + 1
            best_j = -1
            best_span = 0.0
            bad = 0
            while j < n and (j - i) <= max_f:
                d = diffs[j - 1] * sgn
                if d < -2.0:
                    bad += 1
                    if bad > max(4, int(0.14 * (j - i))):
                        break
                elif d < 0:
                    bad += 0.35
                span = (sm[j] - sm[i]) * sgn
                if (j - i) >= min_f and span >= 280.0:
                    # Average speed must stay liquid (220..1500 cents/s), not a sudden jump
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
            # Smooth slightly to count genuine oscillation zero-crossings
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

    # Merge contiguous hits on the same swara
    merged: list[dict] = []
    for h in raw_hits:
        if merged and h["swara"] == merged[-1]["swara"] and h["start"] <= merged[-1]["end"] + 0.35:
            merged[-1]["end"] = max(merged[-1]["end"], h["end"])
        else:
            merged.append(h)
    return [m for m in merged if m["end"] - m["start"] >= 0.55]


def detect_gamaks(contour: dict, env_arr: np.ndarray, env_step: float) -> list[dict]:
    """Detect heavy, rapid vocal oscillations (4.6..8.8 Hz, >=100c peak-to-peak, strong voice)."""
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
            # Check oscillatory regularity: RMS should be a real wave, not a single spike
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
    # Collapse consecutive identical swaras and filter ultra-tiny ticks (< 0.05s)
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
                # Must be a connected phrase (no inter-note silence > 0.6s, total 0.45..8.5s)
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
        # Test candidate repeat periods P in [0.70s .. 4.00s] (3 pulses end on t_sam + 0.15s)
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


def detect_phases(
    perf: dict,
    sams: list[float],
    taal_sections: list[dict],
    phonetic: dict[str, np.ndarray],
    duration: float,
    sahitya: list[tuple[float, float]] | None = None,
    sargam: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Build smooth, non-flickering macro phases: alap, sargam, taar, taan, vistar.

    `sahitya` lists ranges where words are sung (spotted bandish lines, tarana,
    listener notes). The sargam test counts consonants that start sargam syllables
    (s r g m p d n), and bandish words are full of them ("mere man", "begun gun",
    tarana "dim ta na"), so no Sargam phase is formed in or next to these ranges:
    any Sargam run within 2 s of one is classified again without the sargam test.
    """
    n_sec = max(1, int(np.ceil(duration)))
    notes = perf.get("notes") or []

    note_cnt = np.zeros(n_sec, dtype=np.float32)
    voiced_s = np.zeros(n_sec, dtype=np.float32)
    taar_s = np.zeros(n_sec, dtype=np.float32)
    min_c = np.full(n_sec, 1e9, dtype=np.float32)
    max_c = np.full(n_sec, -1e9, dtype=np.float32)
    pos_map = perf.get("swara_positions") or {}

    for n in notes:
        t0 = float(n["t"])
        dur = float(n["dur"])
        t1 = t0 + max(0.0, dur)
        bi0 = min(n_sec - 1, max(0, int(t0)))
        bi1 = min(n_sec - 1, max(bi0, int(math.floor(max(t0, t1 - 1e-6)))))
        note_cnt[bi0] += 1.0
        c = n["octave"] * 1200.0 + float(pos_map.get(n["swara"], 0.0))
        for bi in range(bi0, bi1 + 1):
            ov = min(float(bi + 1), t1) - max(float(bi), t0)
            if ov <= 0.0:
                continue
            voiced_s[bi] = min(1.0, voiced_s[bi] + ov)
            if n["octave"] >= 1:
                taar_s[bi] = min(1.0, taar_s[bi] + ov)
            if c < min_c[bi]:
                min_c[bi] = c
            if c > max_c[bi]:
                max_c[bi] = c

    # Identify unmetered (alap) windows: before first Sam and long inter-section gaps (>= 25s)
    metered = np.zeros(n_sec, dtype=bool)
    if taal_sections:
        for sec in taal_sections:
            raw_s0 = sec.get("start")
            raw_s1 = sec.get("end")
            s0 = max(0, int(raw_s0 if raw_s0 is not None else 0))
            s1 = min(n_sec, int(raw_s1 if raw_s1 is not None else n_sec))
            metered[s0:s1] = True
    elif sams:
        metered[max(0, int(sams[0]) - 2) :] = True

    sp = phonetic["sargam_pulses"]
    op = phonetic["other_pulses"]
    mp = phonetic["match_pulses"]

    words = np.zeros(n_sec, dtype=bool)
    for a, b in sahitya or []:
        words[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    curated_sargam = np.zeros(n_sec, dtype=bool)
    for a, b in sargam or []:
        curated_sargam[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    # Classify each second using a 5-second centered rolling context
    def classify(t: int, allow_sargam: bool) -> str | None:
        lo = max(0, t - 2)
        hi = min(n_sec, t + 3)
        w = max(1, hi - lo)
        v = float(np.mean(voiced_s[lo:hi]))
        if v < 0.22:
            return None
        if not metered[t]:
            return "alap"

        # 1. Sargam check: phonetic sargam consonant rate + dominance + note speed / pitch match
        sp_w = float(np.sum(sp[lo:hi]))
        op_w = float(np.sum(op[lo:hi]))
        mp_w = float(np.sum(mp[lo:hi]))
        sp_rate = sp_w / w
        s_share = sp_w / max(1.0, sp_w + op_w)
        m_rate = mp_w / max(1.0, sp_w)
        n_rate = float(np.mean(note_cnt[lo:hi]))

        if allow_sargam and (
            (sp_rate >= 1.00 and s_share >= 0.65 and n_rate >= 8.0)
            or (sp_rate >= 0.55 and s_share >= 0.80 and n_rate >= 9.0)
            or (sp_rate >= 0.70 and s_share >= 0.58 and m_rate >= 0.20 and n_rate >= 7.5)
        ):
            return "sargam"

        # 2. Taar Saptak climax: sustained upper-octave dwell (>= 55% of voiced time in octave >= 1)
        taar_frac = float(np.sum(taar_s[lo:hi])) / max(0.2, float(np.sum(voiced_s[lo:hi])))
        if taar_frac >= 0.55 and float(np.sum(taar_s[lo:hi])) >= 1.4:
            return "taar"

        # 3. Aakaar Taan: fast scalar runs with wide pitch range and low consonant clutter
        valid_lo = min_c[lo:hi]
        valid_hi = max_c[lo:hi]
        has_p = valid_hi > -1e8
        span_c = float(np.max(valid_hi[has_p]) - np.min(valid_lo[has_p])) if np.any(has_p) else 0.0
        if n_rate >= 10.0 and span_c >= 480.0 and (sp_rate + op_w / w) < 0.85:
            return "taan"

        # 3b. Listener-confirmed sargam (e.g. slow vilambit sargam below fast note-rate thresholds),
        #     still respecting sahitya/mukhda words and preserving faster Taan / Taar runs above.
        if allow_sargam and curated_sargam[t]:
            return "sargam"

        # 4. Vistar: calm, unhurried elaboration
        if n_rate <= 8.0:
            return "vistar"
        return None

    raw_lbl: list[str | None] = [classify(t, not words[t]) for t in range(n_sec)]
    if words.any():
        # A Sargam run (gaps <= 3.5 s) within 2 s of sung words is the words, not sargam,
        # unless the listener explicitly confirmed sargam in that span.
        t = 0
        while t < n_sec:
            if raw_lbl[t] != "sargam":
                t += 1
                continue
            a = b = t
            # Same reach as the later bridging of Sargam runs (gaps up to ~3.5 s, any label).
            while b + 1 < n_sec and any(x == "sargam" for x in raw_lbl[b + 1 : b + 5]):
                b += 1
            if not curated_sargam[a : b + 1].any() and words[max(0, a - 2) : min(n_sec, b + 3)].any():
                for u in range(a, b + 1):
                    raw_lbl[u] = classify(u, False)
            t = b + 1

    # Convert to runs, bridge brief <= 2s gaps of the same label, drop short flickers
    LABEL_TEXT = {
        "alap": "Alap",
        "sargam": "Sargam",
        "taar": "Taar Saptak",
        "taan": "Taan",
        "vistar": "Vistar",
    }
    MIN_DUR = {"alap": 3.0, "sargam": 2.5, "taar": 2.0, "taan": 2.2, "vistar": 5.0}

    runs: list[dict] = []
    for t, lbl in enumerate(raw_lbl):
        if lbl is None:
            continue
        if (
            runs
            and runs[-1]["type"] == lbl
            and t <= runs[-1]["end"] + 2.0
            and not (lbl == "sargam" and words[int(runs[-1]["end"]) : t].any())
        ):
            runs[-1]["end"] = float(t + 1)
        else:
            runs.append({"start": float(t), "end": float(t + 1), "type": lbl, "label": LABEL_TEXT[lbl]})

    # Second pass: bridge tiny breath/pause interruptions inside continuous phases
    cleaned: list[dict] = []
    for r in runs:
        if r["end"] - r["start"] < MIN_DUR[r["type"]]:
            continue
        bridge = 3.5 if r["type"] == "sargam" else 2.5
        if (
            cleaned
            and cleaned[-1]["type"] == r["type"]
            and r["start"] - cleaned[-1]["end"] <= bridge
            and not (r["type"] == "sargam" and words[int(cleaned[-1]["end"]) : int(r["start"])].any())
        ):
            cleaned[-1]["end"] = r["end"]
        else:
            cleaned.append(r)
    return cleaned


def sahitya_ranges(d: Path) -> list[tuple[float, float]]:
    """Where words are sung: ear-audited bandish/tarana phases (expression.json),
    tarana sections or legacy spotted lines (bandish.json), plus listener-marked
    ranges (corrections.json "sahitya")."""
    out: list[tuple[float, float]] = []
    ep = d / "expression.json"
    if ep.exists():
        try:
            e_obj = json.loads(ep.read_text())
            for ph in e_obj.get("phases") or []:
                if ph.get("type") in ("bandish", "tarana"):
                    out.append((float(ph["start"]), float(ph["end"])))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    bp = d / "bandish.json"
    if bp.exists():
        for sec in json.loads(bp.read_text()).get("sections", []):
            if sec.get("kind") == "tarana":
                out.append((float(sec["start"]), float(sec["end"])))
            out.extend((float(o["start"]), float(o["end"])) for o in sec.get("occurrences", []))
    cp = d / "corrections.json"
    if cp.exists():
        out.extend((float(c["start"]), float(c["end"])) for c in json.loads(cp.read_text()).get("sahitya", []))
    return out


def sargam_ranges(d: Path) -> list[tuple[float, float]]:
    """Listener-marked ranges where swara names (sargam / sargam taans) are sung,
    from corrections.json "sargam"."""
    cp = d / "corrections.json"
    if not cp.exists():
        return []
    return [(float(c["start"]), float(c["end"])) for c in json.loads(cp.read_text()).get("sargam", [])]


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


ALL_PHASE_TYPES = (
    "alap",
    "vistar",
    "bol_alap",
    "bandish",
    "tarana",
    "taar",
    "sargam",
    "sargam_taan",
    "taan",
    "bol_taan",
)
EAR_AUDIT_SOURCES = ("ear-audit", "ear-audit-phases")


def analyze_recording(
    slug: str,
    *,
    aligner_bundle=None,
    events_only: bool = False,
    allow_cleaned: bool = False,
    force: bool = False,
    data_dir: Path | None = None,
) -> dict:
    d = (data_dir or DATA) / slug
    p_path = d / "performance.json"
    if not p_path.exists():
        raise FileNotFoundError(f"Missing {p_path}")
    e_path = d / "expression.json"
    existing_expr = None
    if e_path.exists():
        try:
            loaded = json.loads(e_path.read_text())
            if isinstance(loaded, dict):
                existing_expr = loaded
        except (ValueError, OSError):
            if events_only:
                raise
    existing_source = existing_expr.get("source") if isinstance(existing_expr, dict) else None
    if not force and existing_source in EAR_AUDIT_SOURCES:
        if not events_only:
            return existing_expr
        if existing_source == "ear-audit":
            events = dict(existing_expr.get("events") or {})
            orig_tihais = list(events.get("tihai") or [])
            merged_tihais = merge_curated_tihais(list(orig_tihais), d)
            if merged_tihais == orig_tihais:
                return existing_expr
            events["tihai"] = merged_tihais
            updated = dict(existing_expr)
            updated["events"] = events
            stats = dict(updated.get("stats") or {})
            ev_stats = dict(stats.get("events") or {})
            ev_stats["tihai"] = len(merged_tihais)
            stats["events"] = ev_stats
            updated["stats"] = stats
            e_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
            return updated
    perf = json.loads(p_path.read_text())
    if not events_only and not allow_cleaned and perf.get("phase_notes"):
        types = ", ".join(perf["phase_notes"].get("types") or [])
        raise RuntimeError(
            f"{slug}: performance.json already has phase_notes applied ({types}); "
            "re-running phase detection on merged notes drops Taan phases. "
            f"Run `python3 -m pipeline.retranscribe {slug}` to rebuild phases from raw notes, "
            "pass --events-only to refresh ornaments/curated tihais while keeping existing phases, "
            "or pass --allow-cleaned to override."
        )
    notes = perf.get("notes") or []
    contour = perf.get("contour") or {}
    env_arr, env_step = _decode_envelope(perf.get("envelope"))
    duration = max(
        (n["t"] + n["dur"] for n in notes),
        default=0.0,
    )
    if env_arr.size:
        duration = max(duration, env_arr.size * env_step)

    sams: list[float] = []
    if (d / "sam.json").exists():
        sams = [float(s["t"]) for s in json.loads((d / "sam.json").read_text()).get("sams", [])]
    taal_sections: list[dict] = []
    if (d / "taal.json").exists():
        taal_sections = json.loads((d / "taal.json").read_text()).get("sections", [])

    if events_only:
        e_path = d / "expression.json"
        if not e_path.exists():
            raise FileNotFoundError(f"Missing {e_path}; cannot run --events-only without existing phases")
        phases = json.loads(e_path.read_text()).get("phases", [])
    else:
        phonetic = extract_phonetic_grid(
            d / "work" / "vocals.wav",
            notes,
            duration,
            aligner_bundle=aligner_bundle,
            cache_path=d / "work" / "phonetic_grid.npz",
        )
        phases = detect_phases(
            perf,
            sams,
            taal_sections,
            phonetic,
            duration,
            sahitya=sahitya_ranges(d),
            sargam=sargam_ranges(d),
        )
    meends = detect_meends(contour)
    andolans = detect_andolans(contour, notes, perf)
    gamaks = detect_gamaks(contour, env_arr, env_step)
    pakads = detect_pakads(notes, perf)
    tihais = merge_curated_tihais(detect_tihais(contour, env_arr, env_step, sams, duration), d)

    out: dict = {
        "schema": "hindustani-expression-v1",
        "slug": slug,
    }
    if events_only and existing_source in EAR_AUDIT_SOURCES:
        out["source"] = "ear-audit-phases"
    out["phases"] = phases
    out["events"] = {
        "meend": meends,
        "andolan": andolans,
        "gamak": gamaks,
        "pakad": pakads,
        "tihai": tihais,
    }
    out["stats"] = {
        "phases": {k: sum(1 for p in phases if p["type"] == k) for k in ALL_PHASE_TYPES},
        "events": {
            "meend": len(meends),
            "andolan": len(andolans),
            "gamak": len(gamaks),
            "pakad": len(pakads),
            "tihai": len(tihais),
        },
    }
    (d / "expression.json").write_text(json.dumps(out, separators=(",", ":")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect Hindustani musical expression phases and ornaments.")
    ap.add_argument("slug", help="Recording folder name under data/, or 'all' for every catalog track")
    ap.add_argument(
        "--events-only",
        action="store_true",
        help="Keep existing phases in expression.json and only refresh events (on ear-audit tracks without --force, preserves audited events and merges curated tihais)",
    )
    ap.add_argument(
        "--allow-cleaned",
        action="store_true",
        help="Allow full phase re-detection even when performance.json already has phase_notes applied",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an ear-audited expression.json (source='ear-audit') with automated output",
    )
    args = ap.parse_args()
    if args.slug == "all":
        shared = None
        if not args.events_only:
            import torch
            import torchaudio

            bundle = torchaudio.pipelines.MMS_FA
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
            model = bundle.get_model(with_star=False).to(device)
            model.eval()
            shared = (bundle, device, model, bundle.get_labels(star=None))
        cat = json.loads((DATA.parent / "player" / "catalog.json").read_text())
        for item in cat:
            res = analyze_recording(
                item["id"],
                aligner_bundle=shared,
                events_only=args.events_only,
                allow_cleaned=args.allow_cleaned,
                force=args.force,
            )
            note = " (preserved ear-audit, nothing written)" if (not args.force and not args.events_only and res.get("source") in EAR_AUDIT_SOURCES) else ""
            print(f"=== {item['id']} ==={note}", res["stats"], flush=True)
    else:
        res = analyze_recording(
            args.slug,
            events_only=args.events_only,
            allow_cleaned=args.allow_cleaned,
            force=args.force,
        )
        note = " (preserved ear-audit, nothing written)" if (not args.force and not args.events_only and res.get("source") in EAR_AUDIT_SOURCES) else ""
        print(f"=== {args.slug} ==={note}", res["stats"])


if __name__ == "__main__":
    main()
