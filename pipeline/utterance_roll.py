#!/usr/bin/env python3
"""Build a discrete breath-segmented Voiced Words / Swars / Utterances Roll.

Writes:
  data/<slug>/work/utterance_roll.json

Fuses Layer-1 continuous acoustic rolls (zero audio re-reading once rolls exist):
  1. Pitch roll    (data/<slug>/performance.json — 100 Hz continuous f0 + calibrated swaras)
  2. Phonetic roll (data/<slug>/work/phonetic_roll.npz — 50 Hz MMS_FA character posteriors)
  3. Rhythm roll   (data/<slug>/work/rhythm_roll.npz — 100 Hz tabla envelopes)
  4. Sam grid      (data/<slug>/sam.json) and optional bandish.json / expression.json

Each utterance captures one breath-bounded (or phrase-valley / post-Sam split) vocal phrase
with its sung swaras, vocal mode (`sargam` | `bol` | `aakaar` | `tarana` | `mixed`),
CTC-decoded phonetic skeleton, pitch-sync metrics, and Sam alignment.

Usage:
    .venv/bin/python -m pipeline.utterance_roll malkauns-prabha-atre
    .venv/bin/python -m pipeline.utterance_roll all
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from .analyze_performance import (
    AEI_VOWELS,
    HARD_OTHER_CONS,
    OU_VOWELS,
    SARGAM_CORE_CHARS,
    STD_SWARA_CENTS,
    SWARA_GROUP_CHARS,
    SWARA_TO_GROUP,
    VOWEL_CHARS,
    bandish_word_ranges,
    extract_contour_features,
    extract_phonetic_features,
)
from .phonetic_roll import load_phonetic_roll
from .run import DATA

SCHEMA = "hindustani-utterance-roll-v1"
MIN_UTT_DUR_S = 0.35
MAX_BREATH_DUR_S = 9.0
MERGE_GAP_S = 0.26


def _swara_label(sw: str, octave: int) -> str:
    if octave > 0:
        return sw + ("'" * octave)
    if octave < 0:
        return sw + ("." * (-octave))
    return sw


def _segment_utterances(
    perf: dict,
    phonetic_roll: dict | None,
    sams: list[float],
    duration: float,
    mukhda_starts: list[float] | None = None,
) -> list[tuple[float, float]]:
    """Segment continuous singing into breath-bounded vocal phrases.

    Starts from voiced pitch contour runs (backed by phonetic vocal_rms), closes brief
    <= 260 ms intra-phrase stops, splits unbroken pre-Mukhda breaths cleanly at verified
    Mukhda starts (when >= 1.8 s of singing precedes the Mukhda), and splits overly long
    legato breaths (> 9 s) at post-Sam resolutions (Sam + 0.45 s) or local vocal RMS valleys.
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

    # Pull 50 Hz vocal RMS for breath-valley splitting
    rms = np.ones(n_f, dtype=np.float32)
    if phonetic_roll and "vocal_rms" in phonetic_roll:
        r_raw = np.asarray(phonetic_roll["vocal_rms"], dtype=np.float32)
        p_fps = float(phonetic_roll.get("fps", 50.0))
        if r_raw.size >= 5:
            t_grid = np.arange(n_f, dtype=np.float64) / fps
            idx = np.clip(np.round(t_grid * p_fps).astype(np.int32), 0, r_raw.size - 1)
            rms = ndi.gaussian_filter1d(r_raw[idx], sigma=2.0).astype(np.float32)

    # Close tiny consonant/glottal gaps <= MERGE_GAP_S inside a single breath phrase
    gap_f = max(1, int(round(MERGE_GAP_S * fps)))
    closed = ndi.binary_closing(voiced, structure=np.ones(gap_f, dtype=bool))
    pad = np.concatenate([[False], closed, [False]])
    starts = np.where(~pad[:-1] & pad[1:])[0]
    ends = np.where(pad[:-1] & ~pad[1:])[0]

    raw_spans: list[tuple[float, float]] = []
    for s, e in zip(starts, ends):
        t0, t1 = s / fps, e / fps
        if t1 - t0 >= MIN_UTT_DUR_S:
            raw_spans.append((t0, t1))

    # Split unbroken pre-Mukhda breaths cleanly at verified Mukhda starts (e.g. Sargam running
    # directly into the Mukhda without a breath pause), then split > MAX_BREATH_DUR_S spans.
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

    # Split long legato breaths (> MAX_BREATH_DUR_S) at post-Sam resolution or deep RMS valleys
    sam_arr = np.asarray(sorted(sams), dtype=np.float64) if sams else np.empty(0, dtype=np.float64)
    out: list[tuple[float, float]] = []
    for t0, t1 in raw_spans:
        if t1 - t0 <= MAX_BREATH_DUR_S:
            out.append((t0, t1))
            continue
        # Candidate split points inside [t0 + 1.5, t1 - 1.5]:
        # 1. Post-Sam resolutions (Sam + 0.45s: mukhda resolves onto Sam, next phrase departs after)
        cuts: list[float] = []
        if sam_arr.size:
            in_sams = sam_arr[(sam_arr >= t0 + 1.2) & (sam_arr <= t1 - 1.6)]
            for ts in in_sams:
                cuts.append(float(ts) + 0.45)

        # Recursively split any sub-span still > MAX_BREATH_DUR_S at its deepest interior RMS valley
        pts = sorted(set([t0] + [c for c in cuts if t0 + 1.2 < c < t1 - 1.2] + [t1]))
        queue = list(zip(pts[:-1], pts[1:]))
        final_sub: list[tuple[float, float]] = []
        while queue:
            a, b = queue.pop(0)
            if b - a <= MAX_BREATH_DUR_S:
                if b - a >= MIN_UTT_DUR_S:
                    final_sub.append((a, b))
                continue
            # Find deepest RMS valley in middle 60% of [a, b]
            ia = max(0, int(round((a + 0.20 * (b - a)) * fps)))
            ib = min(n_f, int(round((b - 0.20 * (b - a)) * fps)))
            if ib - ia < 10:
                final_sub.append((a, b))
                continue
            v_idx = ia + int(np.argmin(rms[ia:ib]))
            t_cut = v_idx / fps
            queue.insert(0, (t_cut, b))
            queue.insert(0, (a, t_cut))
        out.extend(final_sub)

    out.sort(key=lambda x: x[0])
    return out


def _extract_swara_phrase(perf: dict, a: float, b: float) -> tuple[str, int]:
    """Build a concise, deduplicated swara phrase string for [a, b] from perf['notes']."""
    notes = perf.get("notes") or []
    seq: list[tuple[str, float, float]] = []
    for n in notes:
        t0 = float(n["t"])
        dur = float(n["dur"])
        t1 = t0 + dur
        if t1 < a or t0 > b or dur < 0.045:
            continue
        lbl = _swara_label(str(n["swara"]), int(n.get("octave", 0)))
        if seq and seq[-1][0] == lbl and t0 - seq[-1][2] <= 0.12:
            seq[-1] = (lbl, seq[-1][1], max(seq[-1][2], t1))
        else:
            seq.append((lbl, t0, t1))
    return "-".join(x[0] for x in seq), len(seq)


def _decode_phonetic_span(
    probs: np.ndarray,
    labels: list[str],
    fps: float,
    a: float,
    b: float,
    min_p: float = 0.20,
) -> str:
    """Greedy CTC non-blank character string for [a, b]."""
    T = probs.shape[0]
    i0 = max(0, int(round(a * fps)))
    i1 = min(T, int(round(b * fps)))
    if i1 <= i0:
        return ""
    sub = probs[i0:i1, 1:]
    top = sub.argmax(axis=1) + 1
    tp = sub.max(axis=1)
    chars: list[str] = []
    prev = -1
    for k in range(len(top)):
        p = float(tp[k])
        if p <= min_p:
            prev = -1
            continue
        tok = int(top[k])
        if tok != prev:
            ch = labels[tok]
            if ch.isalpha():
                chars.append(ch)
        prev = tok
    return "".join(chars)


def _classify_utterance_mode(
    a: float,
    b: float,
    pf: dict[str, np.ndarray],
    tarana_spans: list[tuple[float, float]],
    bandish_hit: dict | None,
) -> tuple[str, float, dict[str, float]]:
    """Classify one breath-bounded utterance into sargam | bol | aakaar | tarana | mixed."""
    n_sec = pf["sargam_pulses"].size
    b0 = max(0, min(n_sec - 1, int(math.floor(a))))
    b1 = max(b0 + 1, min(n_sec, int(math.ceil(b))))
    dur = max(0.35, b - a)

    exp_s = float(np.sum(pf["exp_mass"][b0:b1]))
    nul_s = float(np.sum(pf["null_mass"][b0:b1]))
    sp = float(np.sum(pf["sargam_pulses"][b0:b1]))
    op = float(np.sum(pf["other_pulses"][b0:b1]))
    mp = float(np.sum(pf["match_pulses"][b0:b1]))
    cr = float(np.mean(pf["cons_rate"][b0:b1]))
    va = float(np.mean(pf["vowel_a_frac"][b0:b1]))
    ou = float(np.mean(pf["ou_vowel_frac"][b0:b1]))
    ho = float(np.mean(pf["hard_other_frac"][b0:b1]))

    sp_r = sp / dur
    op_r = op / dur
    mp_r = mp / dur
    hit_s = exp_s / dur
    sync = (exp_s + 0.30) / (nul_s + 0.30)
    s_share = sp / max(1.0, sp + op)
    tot_p_r = sp_r + op_r

    metrics = {
        "sync": round(sync, 2),
        "hit_s": round(hit_s, 2),
        "s_share": round(s_share, 2),
        "cons_s": round(cr, 2),
        "vowel_a": round(va, 2),
        "ou": round(ou, 2),
    }

    in_tarana = any(not (b <= ta or a >= tb) for ta, tb in tarana_spans)
    if in_tarana:
        return "tarana", 0.90, metrics

    # 1. Strong pitch-synchronized Sargam (even in slow vilambit or fast repeated-tetrachord runs).
    #    Allow slightly rounded vowels (ou <= 0.14-0.15) when consonants are strong pitch-synced Sargam
    #    (e.g. Bengali-inflected Pa/Ma/Ga), and allow lower hit_s (>= 0.20) on held slow/soft Sargam
    #    when pitch-sync is overwhelmingly strong (sync >= 2.0, clean vowels).
    s_share_ok = (s_share >= 0.60) or (mp_r >= 1.05)
    not_bandish = not (bandish_hit is not None and bandish_hit["score"] >= 0.45)
    if s_share >= 0.95 and ((sync >= 1.55 and mp_r >= 0.85) or (sync >= 1.38 and hit_s >= 0.45)):
        ou_max = 0.155
    elif s_share >= 0.80 and hit_s >= 0.40 and sync >= 1.38:
        ou_max = 0.135
    else:
        ou_max = 0.11
    is_sync_sargam = (
        sync >= 1.38
        and s_share_ok
        and sp_r >= 0.55
        and (hit_s >= 0.34 or mp_r >= 0.62)
        and ou <= ou_max
        and ho <= 0.28
        and not_bandish
    )
    is_high_sync_held_sargam = (
        sync >= 2.00
        and s_share >= 0.65
        and sp_r >= 0.40
        and hit_s >= 0.20
        and ou <= 0.075
        and ho <= 0.25
        and not_bandish
    )
    # Fast repeated-tetrachord Sargam can have a high shifted null (lower sync ratio)
    # while still maintaining very high absolute pitch-matched swara hit density & clean vowels.
    is_dense_sargam = (
        (
            (hit_s >= 0.55 and mp_r >= 0.75 and s_share >= 0.72 and ou <= 0.06)
            or (hit_s >= 0.70 and mp_r >= 0.75 and s_share >= 0.65 and ou <= 0.07)
        )
        and ho <= 0.25
        and not_bandish
    )
    # Repeated-swara Sargam (e.g. "Pa Ma Ga Ga Ga Re Dha") raises the shifted null baseline
    # slightly while keeping 100% pure Sargam consonants matching their exact underlying swaras.
    is_rep_sargam = (
        s_share >= 0.95
        and sp_r >= 0.70
        and mp_r >= 0.80 * sp_r
        and sync >= 1.25
        and ou <= 0.11
        and ho <= 0.25
        and not_bandish
    )
    if is_sync_sargam or is_high_sync_held_sargam or is_dense_sargam or is_rep_sargam:
        conf = min(0.98, 0.65 + 0.15 * min(1.5, max(0.0, sync - 1.20)) + 0.15 * min(1.0, hit_s / 0.8))
        return "sargam", round(conf, 3), metrics

    # 2. Pure Aakaar (open vowel, very low consonant articulation)
    if tot_p_r < 0.45 and cr < 1.35 and (bandish_hit is None or bandish_hit["score"] < 0.32):
        conf = min(0.96, 0.70 + 0.25 * max(0.0, 1.0 - tot_p_r / 0.45))
        return "aakaar", round(conf, 3), metrics

    # 3. Bol (words / sahitya — either aligned bandish or clear non-sargam consonant articulation)
    has_bandish = bandish_hit is not None and bandish_hit["score"] >= 0.30
    has_word_phon = (
        (tot_p_r >= 0.85 and (ou >= 0.07 or ho >= 0.20 or op_r >= 0.35 or cr >= 1.75))
        or (tot_p_r >= 1.25 and sync < 1.30)
    )
    if has_bandish or has_word_phon:
        base = 0.72 + (0.16 if has_bandish else 0.0) + 0.10 * min(1.0, tot_p_r / 2.0)
        return "bol", round(min(0.97, base), 3), metrics

    # 4. Borderline / light consonant onset inside stretched vowel (mixed / bol-alap)
    if tot_p_r >= 0.45 or cr >= 1.35:
        return "mixed", 0.58, metrics
    return "aakaar", 0.65, metrics


def build_utterance_roll(
    slug: str,
    *,
    data_dir: Path | None = None,
    write: bool = True,
) -> dict:
    """Build (and optionally write data/<slug>/work/utterance_roll.json) for a recording."""
    d = (data_dir or DATA) / slug
    perf = json.loads((d / "performance.json").read_text())
    sam_entries: list[dict] = []
    if (d / "sam.json").exists():
        sam_entries = json.loads((d / "sam.json").read_text()).get("sams", [])
    sams = sorted(float(s["t"]) for s in sam_entries)
    taal_sections: list[dict] = []
    if (d / "taal.json").exists():
        taal_sections = json.loads((d / "taal.json").read_text()).get("sections", [])
    expr_phases: list[dict] = []
    if (d / "expression.json").exists():
        expr_phases = json.loads((d / "expression.json").read_text()).get("phases", [])

    # Bandish occurrences with line text (for optional cross-reference)
    bandish_occs: list[dict] = []
    tarana_spans: list[tuple[float, float]] = []
    if (d / "bandish.json").exists():
        for sec in json.loads((d / "bandish.json").read_text()).get("sections", []):
            if sec.get("kind") == "tarana":
                tarana_spans.append((float(sec["start"]), float(sec["end"])))
            line = str(sec.get("mukhda") or sec.get("spot_bol") or "")
            for o in sec.get("occurrences", []):
                bandish_occs.append({
                    "start": float(o["start"]),
                    "end": float(o["end"]),
                    "sam": float(o["sam"]),
                    "score": float(o.get("score", 0.4)),
                    "line": line,
                })

    contour = perf.get("contour") or {}
    notes = perf.get("notes") or []
    duration = max((float(n["t"]) + float(n["dur"]) for n in notes), default=0.0)
    if contour.get("runs"):
        c_step = float(contour.get("step", 0.01))
        duration = max(duration, max(float(t0) + len(arr) * c_step for t0, arr in contour["runs"]))

    phonetic_roll = None
    if (d / "work" / "phonetic_roll.npz").exists() or (d / "work" / "vocals.wav").exists():
        try:
            if data_dir is None:
                phonetic_roll = load_phonetic_roll(slug)
            else:
                from .phonetic_roll import build_phonetic_roll
                phonetic_roll = build_phonetic_roll(d / "work" / "vocals.wav", d / "work" / "phonetic_roll.npz")
        except Exception:
            phonetic_roll = None

    p_fps = float(phonetic_roll["fps"]) if phonetic_roll and "fps" in phonetic_roll else 50.0
    cf = extract_contour_features(perf, duration, phonetic_fps=p_fps)
    pf = extract_phonetic_features(
        phonetic_roll,
        cf["sw_gi_grid"],
        duration,
        sams=sams,
        taal_sections=taal_sections,
    )

    probs: np.ndarray | None = None
    labels: list[str] = []
    if phonetic_roll and "log_probs" in phonetic_roll:
        lp = np.asarray(phonetic_roll["log_probs"], dtype=np.float32)
        probs = np.exp(np.clip(lp, -15.0, 0.0))
        labels = [str(x) for x in phonetic_roll["labels"]]

    mk_starts = [bo["start"] for bo in bandish_occs if bo["score"] >= 0.25]
    spans = _segment_utterances(perf, phonetic_roll, sams, duration, mukhda_starts=mk_starts)
    sam_arr = np.asarray(sams, dtype=np.float64) if sams else np.empty(0, dtype=np.float64)
    n_sec = cf["voiced_s"].size

    utterances: list[dict] = []
    for uid, (a, b) in enumerate(spans):
        dur_u = b - a
        b0 = max(0, min(n_sec - 1, int(math.floor(a))))
        b1 = max(b0 + 1, min(n_sec, int(math.ceil(b))))

        # Nearest tracked Sam & avartan index
        avartan: int | None = None
        sam_rel_s: float | None = None
        if sam_arr.size:
            mid = 0.5 * (a + b)
            if mid >= sam_arr[0] - 4.0:
                av = int(np.searchsorted(sam_arr, mid, side="right")) - 1
                avartan = max(0, av)
            # Distance from utterance end (resolution point) to nearest Sam
            idx_n = int(np.argmin(np.abs(sam_arr - b)))
            diff_s = float(b - sam_arr[idx_n])
            if abs(diff_s) <= 20.0:
                sam_rel_s = round(diff_s, 2)

        # Dominant macro phase from expression.json
        dom_phase: str | None = None
        best_ov = 0.0
        for ep in expr_phases:
            ov = min(b, float(ep["end"])) - max(a, float(ep["start"]))
            if ov > best_ov:
                best_ov = ov
                dom_phase = str(ep["type"])

        # Best overlapping bandish.json occurrence
        b_hit: dict | None = None
        best_b_ov = 0.0
        for bo in bandish_occs:
            ov = min(b, bo["end"]) - max(a, bo["start"])
            if ov >= 0.4 and ov > best_b_ov:
                best_b_ov = ov
                b_hit = {"line": bo["line"], "score": round(bo["score"], 3), "sam": round(bo["sam"], 2)}

        mode, mode_conf, p_metrics = _classify_utterance_mode(a, b, pf, tarana_spans, b_hit)
        swaras_str, sw_cnt = _extract_swara_phrase(perf, a, b)
        phon_str = _decode_phonetic_span(probs, labels, p_fps, a, b) if probs is not None else ""

        v_sum = float(np.sum(cf["voiced_s"][b0:b1]))
        vc = float(np.sum(cf["vel_c"][b0:b1] * cf["voiced_s"][b0:b1]) / max(0.1, v_sum))
        has_p = cf["max_c"][b0:b1] > -1e8
        span_c = float(np.max(cf["max_c"][b0:b1][has_p]) - np.min(cf["min_c"][b0:b1][has_p])) if np.any(has_p) else 0.0
        taar_f = float(np.sum(cf["taar_s"][b0:b1]) / max(0.1, v_sum))

        row: dict = {
            "id": uid,
            "start": round(a, 2),
            "end": round(b, 2),
            "dur": round(dur_u, 2),
            "avartan": avartan,
            "sam_rel_s": sam_rel_s,
            "mode": mode,
            "mode_conf": mode_conf,
            "phase": dom_phase,
            "swaras": swaras_str,
            "swara_count": sw_cnt,
            "vel_c": int(round(vc)),
            "span_c": int(round(span_c)),
            "taar_frac": round(taar_f, 2),
            "phonetic": phon_str,
            "phonetic_metrics": p_metrics,
        }
        if b_hit is not None:
            row["bandish"] = b_hit
        utterances.append(row)

    mode_counts = {m: 0 for m in ("sargam", "bol", "aakaar", "tarana", "mixed")}
    mode_durs = {m: 0.0 for m in ("sargam", "bol", "aakaar", "tarana", "mixed")}
    for u in utterances:
        m = u["mode"]
        mode_counts[m] = mode_counts.get(m, 0) + 1
        mode_durs[m] = round(mode_durs.get(m, 0.0) + u["dur"], 1)

    payload = {
        "schema": SCHEMA,
        "slug": slug,
        "raga": perf.get("raga"),
        "duration": round(duration, 2),
        "stats": {
            "utterances": len(utterances),
            "voiced_dur_s": round(sum(u["dur"] for u in utterances), 1),
            "mode_counts": mode_counts,
            "mode_durs_s": mode_durs,
        },
        "utterances": utterances,
    }
    if write:
        out_path = d / "work" / "utterance_roll.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Build breath-segmented Voiced Words / Swars / Utterances Roll.")
    ap.add_argument("slug", help="Recording folder name under data/, or 'all' for every catalog track")
    args = ap.parse_args()
    if args.slug == "all":
        slugs = [c["id"] for c in json.loads((DATA.parent / "player" / "catalog.json").read_text())]
    else:
        slugs = [args.slug]
    for slug in slugs:
        res = build_utterance_roll(slug)
        p = DATA / slug / "work" / "utterance_roll.json"
        kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
        st = res["stats"]
        print(
            f"=== {slug:30s}: {st['utterances']:3d} utts ({kb:5.1f} KB) | "
            f"modes={st['mode_counts']} ===",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
