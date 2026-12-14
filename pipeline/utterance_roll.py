"""In-memory breath segmentation and unified vocal-mode classifier.

Single source of truth for classifying any vocal span (a breath phrase, a sliding
phase window, or a detected Taan/Vistar block) into:
  `sargam` | `bol` | `aakaar` | `tarana` | `mixed`

Shared by `pipeline.align_bandish` and `pipeline.analyze_performance` so all stages
use the exact same Sargam / Bol / Aakaar thresholds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.ndimage as ndi

MIN_UTT_DUR_S = 0.35
MAX_BREATH_DUR_S = 9.0
MERGE_GAP_S = 0.26


def segment_breaths(
    perf: dict,
    phonetic_roll: dict | None,
    sams: list[float],
    duration: float,
    mukhda_starts: list[float] | None = None,
) -> list[tuple[float, float]]:
    """Segment continuous singing into breath-bounded vocal phrases.

    Closes brief <= 260 ms intra-phrase stops, splits unbroken pre-Mukhda breaths at
    verified Mukhda starts (when >= 1.8 s of singing precedes the Mukhda), and splits
    > 9 s legato breaths at post-Sam resolutions (Sam + 0.45 s) or vocal RMS valleys.
    """
    fps = 50.0
    n_f = max(1, int(math.ceil(duration * fps)))
    voiced = np.zeros(n_f, dtype=bool)

    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    c_step = float(contour.get("step", 0.01))
    if runs:
        for t0_raw, arr in runs:
            t0 = float(t0_raw)
            t1 = t0 + len(arr) * c_step
            i0 = max(0, int(round(t0 * fps)))
            i1 = min(n_f, max(i0 + 1, int(round(t1 * fps))))
            voiced[i0:i1] = True
    else:
        for n in perf.get("notes") or []:
            i0 = max(0, int(round(float(n["t"]) * fps)))
            i1 = min(n_f, max(i0 + 1, int(round((float(n["t"]) + float(n["dur"])) * fps))))
            voiced[i0:i1] = True

    rms = np.ones(n_f, dtype=np.float32)
    if phonetic_roll and "vocal_rms" in phonetic_roll:
        r_raw = np.asarray(phonetic_roll["vocal_rms"], dtype=np.float32)
        p_fps = float(phonetic_roll.get("fps", 50.0))
        if r_raw.size >= 5:
            t_grid = np.arange(n_f, dtype=np.float64) / fps
            idx = np.clip(np.round(t_grid * p_fps).astype(np.int32), 0, r_raw.size - 1)
            rms = ndi.gaussian_filter1d(r_raw[idx], sigma=2.0).astype(np.float32)

    gap_f = max(1, int(round(MERGE_GAP_S * fps)))
    closed = ndi.binary_closing(voiced, structure=np.ones(gap_f, dtype=bool))
    pad = np.concatenate([[False], closed, [False]])
    starts = np.where(~pad[:-1] & pad[1:])[0]
    ends = np.where(pad[:-1] & ~pad[1:])[0]

    raw_spans = [(s / fps, e / fps) for s, e in zip(starts, ends) if (e - s) / fps >= MIN_UTT_DUR_S]

    mk_arr = np.asarray(sorted(mukhda_starts), dtype=np.float64) if mukhda_starts else np.empty(0, dtype=np.float64)
    if mk_arr.size:
        split_spans: list[tuple[float, float]] = []
        for t0, t1 in raw_spans:
            in_mk = mk_arr[(mk_arr >= t0 + 1.8) & (mk_arr <= t1 - 1.2)]
            if in_mk.size:
                pts_m = sorted(set([t0] + [float(x) for x in in_mk] + [t1]))
                for a, b in zip(pts_m[:-1], pts_m[1:]):
                    if b - a >= MIN_UTT_DUR_S:
                        split_spans.append((a, b))
            else:
                split_spans.append((t0, t1))
        raw_spans = split_spans

    sam_arr = np.asarray(sorted(sams), dtype=np.float64) if sams else np.empty(0, dtype=np.float64)
    out: list[tuple[float, float]] = []
    for t0, t1 in raw_spans:
        if t1 - t0 <= MAX_BREATH_DUR_S:
            out.append((t0, t1))
            continue
        cuts: list[float] = []
        if sam_arr.size:
            in_sams = sam_arr[(sam_arr >= t0 + 1.2) & (sam_arr <= t1 - 1.6)]
            cuts = [float(ts) + 0.45 for ts in in_sams]
        pts = sorted(set([t0] + [c for c in cuts if t0 + 1.2 < c < t1 - 1.2] + [t1]))
        queue = list(zip(pts[:-1], pts[1:]))
        while queue:
            a, b = queue.pop(0)
            if b - a <= MAX_BREATH_DUR_S:
                if b - a >= MIN_UTT_DUR_S:
                    out.append((a, b))
                continue
            ia = max(0, int(round((a + 0.20 * (b - a)) * fps)))
            ib = min(n_f, int(round((b - 0.20 * (b - a)) * fps)))
            if ib - ia < 10:
                out.append((a, b))
                continue
            t_cut = (ia + int(np.argmin(rms[ia:ib]))) / fps
            queue.insert(0, (t_cut, b))
            queue.insert(0, (a, t_cut))

    out.sort(key=lambda x: x[0])
    return out


def span_phonetic_stats(
    a: float,
    b: float,
    pf: dict[str, np.ndarray],
    *,
    pulse_a: float | None = None,
    pulse_b: float | None = None,
    sync_pseudo: float = 0.30,
) -> dict[str, float]:
    """Aggregate Layer-1 phonetic stats over [a, b] (optionally using [pulse_a, pulse_b] for pulse rates)."""
    n_sec = pf["sargam_pulses"].size
    b0 = max(0, min(n_sec - 1, int(math.floor(a))))
    b1 = max(b0 + 1, min(n_sec, int(math.ceil(b))))
    dur = max(0.35, b - a)

    if pulse_a is not None and pulse_b is not None:
        p0 = max(0, min(n_sec - 1, int(math.floor(pulse_a))))
        p1 = max(p0 + 1, min(n_sec, int(math.ceil(pulse_b))))
        p_dur = max(0.35, pulse_b - pulse_a)
    else:
        p0, p1, p_dur = b0, b1, dur

    exp_s = float(np.sum(pf["exp_mass"][b0:b1]))
    nul_s = float(np.sum(pf["null_mass"][b0:b1]))
    sp = float(np.sum(pf["sargam_pulses"][p0:p1]))
    op = float(np.sum(pf["other_pulses"][p0:p1]))
    mp = float(np.sum(pf["match_pulses"][p0:p1]))
    cr = float(np.mean(pf["cons_rate"][b0:b1]))
    va = float(np.mean(pf["vowel_a_frac"][b0:b1]))
    ou = float(np.mean(pf["ou_vowel_frac"][b0:b1]))
    ho = float(np.mean(pf["hard_other_frac"][b0:b1]))

    return {
        "sync": (exp_s + sync_pseudo) / (nul_s + sync_pseudo),
        "hit_s": exp_s / dur,
        "sp_r": sp / p_dur,
        "op_r": op / p_dur,
        "mp_r": mp / p_dur,
        "s_share": sp / max(1.0, sp + op),
        "m_rate": mp / max(1.0, sp),
        "cons_s": cr,
        "vowel_a": va,
        "ou": ou,
        "ho": ho,
    }


def classify_vocal_mode(
    st: dict[str, float],
    *,
    is_slow: bool = False,
    bandish_score: float = 0.0,
    in_tarana: bool = False,
    allow_fast_slurred: bool = False,
) -> tuple[str, float]:
    """Unified vocal-mode classifier: returns (mode, confidence) for any phonetic stats dict.

    Modes: 'tarana' | 'sargam' | 'bol' | 'aakaar' | 'mixed'.
    Single source of truth shared by breath classification, Viterbi phase detection,
    and Taan/Vistar specialization.
    """
    if in_tarana:
        return "tarana", 0.90

    sync = st["sync"]
    hit_s = st["hit_s"]
    sp_r = st["sp_r"]
    op_r = st["op_r"]
    mp_r = st["mp_r"]
    s_share = st["s_share"]
    cr = st["cons_s"]
    ou = st["ou"]
    ho = st["ho"]
    tot_p_r = sp_r + op_r

    # 1. Pitch-synchronized Sargam (hard o/u ceiling blocks Hindi lyrics; verified Bandish blocks Mukhdas)
    not_bandish = bandish_score < 0.45
    if not_bandish and ou <= 0.20:
        s_share_ok = (s_share >= 0.60) or (mp_r >= 1.05)
        if s_share >= 0.90 and sync >= 1.38 and (hit_s >= 0.40 or mp_r >= 0.70):
            ou_max = 0.195
        elif s_share >= 0.75 and hit_s >= 0.36 and sync >= 1.38:
            ou_max = 0.145
        else:
            ou_max = 0.11

        is_sync = (
            sync >= 1.36
            and s_share_ok
            and sp_r >= 0.55
            and (hit_s >= 0.34 or mp_r >= 0.62)
            and ou <= ou_max
            and ho <= (0.28 if s_share >= 0.90 else 0.25)
        )
        is_slow_held = (
            ((is_slow and sync >= 1.48 and sp_r >= 0.45 and hit_s >= 0.24) or (sync >= 2.00 and sp_r >= 0.40 and hit_s >= 0.20))
            and s_share >= 0.65
            and ou <= 0.075
            and ho <= 0.25
        )
        is_dense_fast = (
            (
                (hit_s >= 0.55 and mp_r >= 0.75 and s_share >= 0.72 and ou <= 0.06 and ho <= 0.25)
                or (hit_s >= 0.70 and mp_r >= 0.75 and s_share >= 0.65 and ou <= 0.07 and ho <= 0.25)
                or (
                    allow_fast_slurred
                    and hit_s >= 0.45
                    and mp_r >= 0.58
                    and (sync >= 1.32 or s_share >= 0.72)
                    and ou <= 0.075
                    and ho <= 0.30
                    and (bandish_score < 0.18 or (hit_s >= 0.80 and s_share >= 0.90 and ou <= 0.04))
                )
            )
        )
        is_rep = (
            s_share >= 0.95
            and sp_r >= 0.70
            and mp_r >= 0.80 * sp_r
            and sync >= 1.25
            and ou <= 0.11
            and ho <= 0.25
        )
        if is_sync or is_slow_held or is_dense_fast or is_rep:
            conf = min(0.98, 0.65 + 0.15 * min(1.5, max(0.0, sync - 1.20)) + 0.15 * min(1.0, hit_s / 0.8))
            return "sargam", round(conf, 3)

    # 2. Pure Aakaar (open vowel, very low consonant articulation)
    if tot_p_r < 0.45 and cr < 1.35 and bandish_score < 0.32:
        conf = min(0.96, 0.70 + 0.25 * max(0.0, 1.0 - tot_p_r / 0.45))
        return "aakaar", round(conf, 3)

    # 3. Bol (words / sahitya — either aligned bandish or clear non-sargam consonant articulation)
    has_bandish = bandish_score >= 0.30
    has_word_phon = (
        (tot_p_r >= 0.85 and (ou >= 0.07 or ho >= 0.20 or op_r >= 0.35 or cr >= 1.75))
        or (tot_p_r >= 1.25 and sync < 1.30)
    )
    if has_bandish or has_word_phon:
        base = 0.72 + (0.16 if has_bandish else 0.0) + 0.10 * min(1.0, tot_p_r / 2.0)
        return "bol", round(min(0.97, base), 3)

    # 4. Borderline / light consonant onset inside stretched vowel
    if tot_p_r >= 0.45 or cr >= 1.35:
        return "mixed", 0.58
    return "aakaar", 0.65


def classify_breath_mode(
    a: float,
    b: float,
    pf: dict[str, np.ndarray],
    tarana_spans: list[tuple[float, float]],
    bandish_hit: dict | None,
) -> tuple[str, float, dict[str, float]]:
    """Classify one breath span [a, b] via the unified vocal-mode classifier."""
    st = span_phonetic_stats(a, b, pf)
    in_tarana = any(not (b <= ta or a >= tb) for ta, tb in tarana_spans)
    b_sc = float(bandish_hit["score"]) if bandish_hit is not None else 0.0
    mode, conf = classify_vocal_mode(st, bandish_score=b_sc, in_tarana=in_tarana)
    metrics = {
        "sync": round(st["sync"], 2),
        "hit_s": round(st["hit_s"], 2),
        "s_share": round(st["s_share"], 2),
        "cons_s": round(st["cons_s"], 2),
        "vowel_a": round(st["vowel_a"], 2),
        "ou": round(st["ou"], 2),
    }
    return mode, conf, metrics


def extract_utterances(
    perf: dict,
    phonetic_roll: dict | None,
    phonetic_feat: dict[str, np.ndarray],
    sams: list[float],
    duration: float,
    *,
    bandish_occs: list[dict[str, Any]] | None = None,
    tarana_spans: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Compute breath-segmented utterances and vocal modes entirely in memory."""
    occs = bandish_occs or []
    t_spans = tarana_spans or []
    mukhda_starts = [float(o["start"]) for o in occs if float(o.get("score", 0.0)) >= 0.30]
    spans = segment_breaths(perf, phonetic_roll, sams, duration, mukhda_starts=mukhda_starts)

    out: list[dict[str, Any]] = []
    for a, b in spans:
        bhit = None
        best_ov = 0.0
        for o in occs:
            ov = min(b, float(o["end"])) - max(a, float(o["start"]))
            if ov > best_ov and ov >= min(0.8, 0.35 * (float(o["end"]) - float(o["start"]))):
                best_ov = ov
                bhit = o
        mode, conf, pm = classify_breath_mode(a, b, phonetic_feat, t_spans, bhit)
        rec: dict[str, Any] = {
            "start": round(a, 2),
            "end": round(b, 2),
            "mode": mode,
            "mode_conf": conf,
            "phonetic_metrics": pm,
        }
        if bhit is not None:
            rec["bandish"] = {"score": round(float(bhit.get("score", 0.4)), 3)}
        out.append(rec)
    return out
