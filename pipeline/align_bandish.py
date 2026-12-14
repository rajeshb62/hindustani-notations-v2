#!/usr/bin/env python3
"""Bandish / Sahitya alignment powered by cached `work/phonetic_roll.npz`.

Reads:
  data/<slug>/bandish.json           (curated mukhda / sthayi / antara lines per section)
  data/<slug>/sam.json               (tracked Sam timestamps)
  data/<slug>/work/phonetic_roll.npz (cached 50 Hz MMS_FA log-probabilities & utterances)
  data/<slug>/performance.json       (optional: pitch contour for melodic mukhda verification)
  data/<slug>/corrections.json       (optional: `no_voice` & `sargam` masks)

Writes back into `data/<slug>/bandish.json`:
  - `occurrences`: Sam-anchored Mukhda / Antara returns (used by player & phase detection)
  - `line_occurrences`: full-bandish Sthayi & Antara line spans across utterances
  - `stats`: detection summary per section (including `antara_start_auto` suggestion when detected)

Usage:
    .venv/bin/python -m pipeline.align_bandish todi-paluskar-side-a
    .venv/bin/python -m pipeline.align_bandish --all
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from .phonetic_roll import (
    build_phonetic_roll,
    clean_words,
    load_phonetic_roll,
    phonetic_roll_path,
    spot_phrase_on_roll,
)
from .run import DATA

_PHONETIC_SUBS: tuple[tuple[str, str], ...] = (
    ("chh", "c"),
    ("ch", "c"),
    ("sh", "s"),
    ("kh", "k"),
    ("gh", "g"),
    ("bh", "b"),
    ("dh", "d"),
    ("th", "t"),
    ("ph", "p"),
    ("jh", "j"),
    ("aa", "a"),
    ("ee", "i"),
    ("oo", "u"),
)


def phonetic_words(text: str) -> list[str]:
    """Normalize romanized Hindustani text to MMS_FA-friendly phonetic ASCII tokens."""
    s = text.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    for src, dst in _PHONETIC_SUBS:
        s = s.replace(src, dst)
    return [w for w in s.split() if w]


def _line_variants(text: str) -> list[list[str]]:
    """Build full-line, clause, and 3-4 word breath sub-phrase variants for line alignment."""
    full = phonetic_words(text)
    if not full:
        return []
    variants: list[list[str]] = [full]
    parts = [p.strip() for p in re.split(r"[,;/|]+", text) if p.strip()]
    clauses = [phonetic_words(p) for p in parts] if len(parts) > 1 else [full]
    for ws in clauses:
        if len(ws) >= 2 and ws not in variants:
            variants.append(ws)
        if len(ws) >= 6:
            win = 4
            for i in range(0, len(ws) - win + 1, 2):
                sub = ws[i : i + win]
                if sub not in variants:
                    variants.append(sub)
            tail = ws[-win:]
            if tail not in variants:
                variants.append(tail)
    return variants


def _mukhda_line_idx(sec: dict) -> int:
    """Return index in `sec['sthayi']` that best matches `sec['mukhda']` (default 0)."""
    sthayi = sec.get("sthayi") or []
    mukh_words = set(phonetic_words(sec.get("mukhda") or ""))
    if not sthayi or not mukh_words:
        return 0
    best_i, best_ov = 0, -1
    for i, item in enumerate(sthayi):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        ov = len(mukh_words & set(phonetic_words(txt)))
        if ov > best_ov:
            best_i, best_ov = i, ov
    return best_i


def _build_pitch_grid(perf: dict | None, duration: float, dt: float = 0.1) -> np.ndarray:
    """Downsample performance.json pitch contour onto a uniform `dt`-second median grid (cents)."""
    n = max(10, int(math.ceil(duration / dt)) + 5)
    grid = np.full(n, np.nan, dtype=np.float32)
    if not perf:
        return grid
    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    step = max(1e-4, float(contour.get("step", 0.01)))
    buckets: dict[int, list[np.ndarray]] = {}
    for t0_raw, arr in runs:
        a = np.asarray(arr, dtype=np.float32)
        if a.size == 0:
            continue
        ts = float(t0_raw) + np.arange(a.size, dtype=np.float64) * step
        idxs = np.floor(ts / dt + 0.5).astype(np.int64)
        valid = (idxs >= 0) & (idxs < n) & np.isfinite(a)
        if not np.any(valid):
            continue
        iv, av = idxs[valid], a[valid]
        splits = np.flatnonzero(np.diff(iv)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [iv.size]))
        for s0, s1 in zip(starts, ends):
            buckets.setdefault(int(iv[s0]), []).append(av[s0:s1])
    for idx, parts in buckets.items():
        vals = parts[0] if len(parts) == 1 else np.concatenate(parts)
        grid[idx] = float(np.median(vals))
    return grid


def _compute_local_cycles(sec_sams: list[float]) -> list[float]:
    """Smoothed local avartan duration (seconds) at each tracked Sam via ±3-cycle rolling median."""
    n = len(sec_sams)
    if n < 2:
        return [5.0] * n
    diffs = [sec_sams[i] - sec_sams[i - 1] for i in range(1, n)]
    med = float(np.median(diffs))
    if med <= 0.1:
        return [5.0] * n
    lo, hi = 0.45 * med, 1.55 * med
    out: list[float] = []
    for i in range(n):
        win = [diffs[j] for j in range(max(0, i - 3), min(len(diffs), i + 3)) if lo <= diffs[j] <= hi]
        out.append(float(np.median(win)) if win else med)
    return out


def _tempo_scale(local_cyc: float, anchor_cyc: float) -> float:
    """Tempo ratio with ±8% deadband so steady sections avoid resampling jitter."""
    if anchor_cyc <= 0.1:
        return 1.0
    s = float(np.clip(local_cyc / anchor_cyc, 0.65, 1.35))
    return 1.0 if abs(s - 1.0) <= 0.08 else s


def _pitch_slice(
    pgrid: np.ndarray,
    t_sam: float,
    pre_s: float,
    post_s: float,
    scale: float,
    n_pts: int,
    dt: float = 0.1,
) -> np.ndarray:
    ts = np.linspace(t_sam - pre_s * scale, t_sam + post_s * scale, n_pts, endpoint=False)
    idx = np.round(ts / dt).astype(int)
    out = np.full(n_pts, np.nan, dtype=np.float32)
    ok = (idx >= 0) & (idx < pgrid.size)
    out[ok] = pgrid[idx[ok]]
    return out


def _phrase_phon_vec(
    probs: np.ndarray,
    fps: float,
    t0: float,
    t1: float,
    n_bins: int = 4,
) -> np.ndarray | None:
    """L2-normalized temporal-bin + bag non-blank character posterior profile over [t0, t1]."""
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(probs.shape[0], int(round(t1 * fps)))
    if i1 - i0 < n_bins:
        return None
    sub = probs[i0:i1, 1:]
    edges = np.linspace(0, sub.shape[0], n_bins + 1).astype(int)
    bins = np.zeros((n_bins, sub.shape[1]), dtype=np.float32)
    for k in range(n_bins):
        s0, s1 = edges[k], max(edges[k] + 1, edges[k + 1])
        bins[k] = sub[s0:s1].mean(axis=0)
    bag = sub.mean(axis=0) * math.sqrt(n_bins * 0.75)
    v = np.concatenate([bins.ravel(), bag])
    nrm = float(np.linalg.norm(v))
    return (v / nrm) if nrm > 1e-6 else None


def _overlaps_any(t0: float, t1: float, spans: list[tuple[float, float]], *, min_frac: float = 0.5) -> bool:
    """Return True if at least `min_frac` of [t0, t1] overlaps any span in `spans`."""
    if not spans or t1 <= t0:
        return False
    ov = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in spans)
    return (ov / (t1 - t0)) >= min_frac


def _utterance_windows(
    utterances: np.ndarray,
    s_start: float,
    s_end: float,
    *,
    max_win_s: float = 9.0,
    sub_win_s: float = 7.0,
    sub_hop_s: float = 3.5,
) -> list[tuple[float, float]]:
    """Slice cached phonetic-roll utterances within [s_start, s_end] into alignment windows."""
    windows: list[tuple[float, float]] = []
    if utterances is None or len(utterances) == 0:
        return windows
    for row in utterances:
        ua = max(s_start, float(row[0]))
        ub = min(s_end, float(row[1]))
        dur = ub - ua
        if dur < 0.8:
            continue
        if dur <= max_win_s:
            windows.append((ua, ub))
        else:
            t = ua
            while t < ub - 1.2:
                w_end = min(ub, t + sub_win_s)
                if w_end - t >= 1.2:
                    windows.append((t, w_end))
                if w_end >= ub:
                    break
                t += sub_hop_s
    return windows


def _align_section_sams(
    sec: dict,
    sec_sams: list[float],
    roll: dict,
    probs: np.ndarray,
    fps: float,
    pgrid: np.ndarray,
    s_start: float,
    s_end: float,
    no_voice: list[tuple[float, float]],
    verified_sams: list[dict] | None = None,
    rejected_sams: list[dict] | None = None,
) -> tuple[list[dict], list[float], np.ndarray | None, list[tuple[float, float]], int, int, int]:
    """Pass 1 & 2: Spot Mukhda / Antara around tracked Sams with 2-modality template verification."""
    spot_text = sec.get("spot_bol") or sec.get("mukhda") or ""
    words = phonetic_words(spot_text)
    if not words:
        return [], [], None, [], 0, 0, 0
    ant_words = phonetic_words(sec.get("antara_spot_bol") or "")
    ant_start = sec.get("antara_start")
    pre_s = float(sec.get("pre_sam_s", 3.5))
    post_s = float(sec.get("post_sam_s", 1.2))
    # Phonetic-roll log-probs (12 s chunk context) sit ~0.03 below tight-crop WAV scores
    min_score = max(0.18, float(sec.get("min_score", 0.28)) - 0.03)

    sec_cycs = _compute_local_cycles(sec_sams)
    cands: list[dict] = []
    all_scores: list[float] = []

    for t_sam, local_cyc in zip(sec_sams, sec_cycs):
        if any(a <= t_sam <= b for a, b in no_voice):
            all_scores.append(0.0)
            continue
        # Cap window only when fast cycles would spill across adjacent Sams; preserve pre/post asymmetry
        pre_eff = min(pre_s, max(1.2, 0.90 * local_cyc))
        post_eff = min(post_s, max(0.8, 0.85 * local_cyc))
        w0 = max(s_start - 1.0, t_sam - pre_eff)
        w1 = min(s_end + 1.0, t_sam + post_eff)

        res = spot_phrase_on_roll(roll, w0, w1, words, min_rms=0.006, min_dur_s=0.35)
        sc = float(res["mean_score"]) if res is not None else 0.0
        ws = float(res["start"]) if res is not None else w0
        we = float(res["end"]) if res is not None else w1
        w_scores = [float(w["score"]) for w in res["words"]] if res is not None else []
        best_words = words
        is_ant = False

        if ant_words and (ant_start is None or t_sam >= float(ant_start) - 18.0):
            ares = spot_phrase_on_roll(roll, w0, w1, ant_words, min_rms=0.006, min_dur_s=0.35)
            if ares is not None and float(ares["mean_score"]) > sc:
                astrong = sum(1 for w in ares["words"] if float(w["score"]) >= 0.22)
                if astrong >= max(1, (len(ant_words) + 1) // 2):
                    sc = float(ares["mean_score"])
                    ws = float(ares["start"])
                    we = float(ares["end"])
                    w_scores = [float(w["score"]) for w in ares["words"]]
                    best_words = ant_words
                    is_ant = True

        all_scores.append(sc)
        strong = sum(1 for x in w_scores if x >= 0.22)
        need = max(1, (len(best_words) + 1) // 2)
        # For pre-Sam mukhdas (resolving onto Sam), reject phrases that start after Sam
        if pre_s >= post_s and ws > t_sam + 0.15:
            continue
        cands.append(
            {
                "sam": t_sam,
                "cyc": local_cyc,
                "ws": ws,
                "we": we,
                "score": sc,
                "strong": strong,
                "need": need,
                "is_ant": is_ant,
            }
        )

    # Self-calibrated Mukhda template from the top 3..8 strongest Sam hits
    anchor_floor = max(min_score + 0.03, 0.26)
    anchors = sorted(
        [c for c in cands if not c["is_ant"] and c["score"] >= anchor_floor and c["strong"] >= c["need"]],
        key=lambda x: -x["score"],
    )[:8]
    if len(anchors) < 3:
        anchors = sorted(
            [c for c in cands if not c["is_ant"] and c["score"] >= min_score and c["strong"] >= c["need"]],
            key=lambda x: -x["score"],
        )[:8]

    tpl_pre = min(4.2, pre_s)
    tpl_post = min(1.4, post_s)
    n_tpl = max(6, int(round((tpl_pre + tpl_post) / 0.1)))
    anc_cyc = float(np.median([a["cyc"] for a in anchors])) if anchors else 5.0
    ref_pitch: np.ndarray | None = None
    ref_phon: np.ndarray | None = None

    if len(anchors) >= 3:
        pstack = [
            _pitch_slice(pgrid, a["sam"], tpl_pre, tpl_post, _tempo_scale(a["cyc"], anc_cyc), n_tpl)
            for a in anchors
        ]
        pmat = np.vstack(pstack)
        has_any = np.any(np.isfinite(pmat), axis=0)
        rp = np.full(n_tpl, np.nan, dtype=np.float32)
        if np.any(has_any):
            rp[has_any] = np.nanmedian(pmat[:, has_any], axis=0)
        if int(np.isfinite(rp).sum()) >= 10:
            ref_pitch = rp

        ph_list = [
            v
            for a in anchors
            if (v := _phrase_phon_vec(probs, fps, a["ws"], max(a["we"], a["ws"] + 0.45))) is not None
        ]
        if len(ph_list) >= 3:
            rph = np.mean(np.vstack(ph_list), axis=0)
            nrm = float(np.linalg.norm(rph))
            if nrm > 1e-6:
                ref_phon = rph / nrm

    occs: list[dict] = []
    rejected_windows: list[tuple[float, float]] = []
    rejected_tpl = 0
    rescued_tpl = 0
    verified_added = 0
    jitter_shifts = (-0.2, -0.1, 0.0, 0.1, 0.2)
    rej_list = [float(r["sam"]) for r in (rejected_sams or []) if "sam" in r]
    ver_list = [v for v in (verified_sams or []) if "sam" in v]
    has_antara = bool(sec.get("antara"))
    score_by_sam = {round(t, 3): sc for t, sc in zip(sec_sams, all_scores)}

    # Block standalone mukhda line matches over any ear-rejected Sam window
    if rej_list:
        for t_sam, local_cyc in zip(sec_sams, sec_cycs):
            if any(abs(t_sam - rt) <= 0.35 for rt in rej_list):
                pre_eff = min(pre_s, max(1.2, 0.90 * local_cyc))
                post_eff = min(post_s, max(0.8, 0.85 * local_cyc))
                rejected_windows.append((max(s_start, t_sam - pre_eff), min(s_end, t_sam + post_eff)))

    for c in cands:
        t_sam = c["sam"]
        if any(abs(t_sam - rt) <= 0.35 for rt in rej_list):
            continue
        sc = c["score"]
        passed_raw = sc >= min_score and c["strong"] >= c["need"]
        scale = _tempo_scale(c["cyc"], anc_cyc)

        p_mae = 999.0
        ph_cos = 1.0
        if ref_pitch is not None:
            for sh in jitter_shifts:
                wp = _pitch_slice(pgrid, t_sam + sh, tpl_pre, tpl_post, scale, n_tpl)
                val = np.isfinite(wp) & np.isfinite(ref_pitch)
                if int(val.sum()) >= 8:
                    m = float(np.mean(np.abs(wp[val] - ref_pitch[val])))
                    if m < p_mae:
                        p_mae = m
        if ref_phon is not None:
            vph = _phrase_phon_vec(probs, fps, c["ws"], max(c["we"], c["ws"] + 0.45))
            ph_cos = float(np.dot(vph, ref_phon)) if vph is not None else 0.0

        was_rescued = False
        if passed_raw:
            if not c["is_ant"] and ref_phon is not None and sc < max(0.45, min_score + 0.18):
                if ph_cos < 0.40 or (ref_pitch is not None and p_mae > 260.0 and ph_cos < 0.58):
                    rejected_tpl += 1
                    rejected_windows.append((c["ws"] - 0.2, max(c["we"], t_sam + 0.5)))
                    continue
        else:
            if c["is_ant"] or ref_phon is None or ref_pitch is None:
                continue
            if sc < max(0.14, min_score - 0.10):
                continue
            rescued = (p_mae <= 185.0 and ph_cos >= 0.72) or (p_mae <= 95.0 and ph_cos >= 0.60)
            if not rescued:
                continue
            rescued_tpl += 1
            was_rescued = True

        o_start = max(s_start, c["ws"] - 0.15)
        if pre_s >= post_s:
            o_start = min(o_start, t_sam)
        o_end = min(s_end, max(c["we"], t_sam + 0.65) + 0.35)
        if o_end <= o_start + 0.15:
            o_end = min(s_end, o_start + 0.5)
        entry: dict = {
            "sam": round(t_sam, 3),
            "start": round(o_start, 3),
            "end": round(o_end, 3),
            "score": round(sc, 3),
        }
        if c["is_ant"]:
            entry["part"] = "antara"
        if was_rescued:
            entry["rescued"] = True
        occs.append(entry)

    # Merge ear-verified Sam occurrences from corrections.json (idempotent, never duplicates)
    if ver_list:
        med_pre = (
            float(np.median([o["sam"] - o["start"] for o in occs]))
            if occs
            else min(2.2, pre_s)
        )
        med_post = (
            float(np.median([o["end"] - o["sam"] for o in occs]))
            if occs
            else min(1.0, post_s)
        )
        med_pre = float(np.clip(med_pre, 0.8, max(0.8, pre_s)))
        med_post = float(np.clip(med_post, 0.4, max(0.4, post_s + 0.35)))
        for t_sam, local_cyc in zip(sec_sams, sec_cycs):
            if any(a <= t_sam <= b for a, b in no_voice):
                continue
            if any(abs(t_sam - rt) <= 0.35 for rt in rej_list):
                continue
            match_v = next((v for v in ver_list if abs(t_sam - float(v["sam"])) <= 0.35), None)
            if match_v is None:
                continue
            want_ant = match_v.get("part") == "antara"
            existing = next((o for o in occs if abs(t_sam - float(o["sam"])) <= 0.35), None)
            if existing is not None:
                existing["verified"] = True
                if want_ant and has_antara:
                    existing["part"] = "antara"
                continue
            # Do not tag or emit an antara occurrence when the section has no curated antara lines
            if want_ant and not has_antara:
                continue
            pre_v = min(med_pre, max(0.8, 0.72 * local_cyc))
            post_v = min(med_post, max(0.35, 0.22 * local_cyc))
            o_start = max(s_start, t_sam - pre_v)
            if pre_s >= post_s:
                o_start = min(o_start, t_sam)
            o_end = min(s_end, t_sam + post_v)
            if o_end <= o_start + 0.15:
                o_end = min(s_end, o_start + 0.5)
            entry = {
                "sam": round(t_sam, 3),
                "start": round(o_start, 3),
                "end": round(o_end, 3),
                "score": round(float(score_by_sam.get(round(t_sam, 3), 0.0)), 3),
                "verified": True,
            }
            if want_ant:
                entry["part"] = "antara"
            occs.append(entry)
            verified_added += 1
        if verified_added:
            occs.sort(key=lambda o: o["sam"])

    return occs, all_scores, ref_phon, rejected_windows, rejected_tpl, rescued_tpl, verified_added


def _align_section_lines(
    sec: dict,
    occs: list[dict],
    roll: dict,
    probs: np.ndarray,
    fps: float,
    s_start: float,
    s_end: float,
    *,
    no_voice: list[tuple[float, float]],
    sargam_spans: list[tuple[float, float]],
    ref_phon: np.ndarray | None = None,
    rejected_windows: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Pass 3: Align curated Sthayi & Antara lines across cached phonetic-roll utterances."""
    if sec.get("kind") == "tarana":
        return []

    sthayi_raw = sec.get("sthayi") or []
    if not sthayi_raw and sec.get("mukhda"):
        sthayi_raw = [{"text": sec["mukhda"], "dev": sec.get("devanagari", "")}]
    antara_raw = sec.get("antara") or []
    mukhda_idx = _mukhda_line_idx(sec)

    catalog: list[tuple[str, int, list[list[str]]]] = []
    for idx, item in enumerate(sthayi_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        vs = _line_variants(txt)
        if idx == mukhda_idx:
            sb = phonetic_words(sec.get("spot_bol") or "")
            if sb and sb not in vs:
                vs.append(sb)
        if vs:
            catalog.append(("sthayi", idx, vs))
    for idx, item in enumerate(antara_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        vs = _line_variants(txt)
        if idx == 0:
            asb = phonetic_words(sec.get("antara_spot_bol") or "")
            if asb and asb not in vs:
                vs.append(asb)
        if vs:
            catalog.append(("antara", idx, vs))

    if not catalog:
        return []

    windows = _utterance_windows(roll.get("utterances"), s_start, s_end)
    sec_dur = max(1.0, s_end - s_start)
    line_occs: list[dict] = []
    covered_occ_idx: set[int] = set()

    for ua, ub in windows:
        if _overlaps_any(ua, ub, no_voice, min_frac=0.4) or _overlaps_any(ua, ub, sargam_spans, min_frac=0.5):
            continue

        # Check if a verified Sam occurrence already sits inside this window
        ov_occ = None
        ov_occ_idx = -1
        for oi, o in enumerate(occs):
            o_dur = max(0.1, float(o["end"]) - float(o["start"]))
            ov = min(ub, float(o["end"])) - max(ua, float(o["start"]))
            if ov >= min(0.9, 0.5 * o_dur):
                ov_occ = o
                ov_occ_idx = oi
                break

        w0, w1 = max(s_start, ua - 0.15), min(s_end, ub + 0.15)
        scored: list[tuple[float, str, int, float, float, int, float]] = []
        for part, lidx, variants in catalog:
            best_v = None
            for ws in variants:
                res = spot_phrase_on_roll(roll, w0, w1, ws, min_rms=0.008, min_dur_s=0.35)
                if res is None:
                    continue
                sc = float(res["mean_score"])
                strong = sum(1 for w in res["words"] if float(w["score"]) >= 0.25)
                need = max(2 if len(ws) >= 2 else 1, int(math.ceil(0.60 * len(ws))))
                if strong < need:
                    continue
                # Mild preference for longer full-phrase matches over short fragments
                eff = sc + 0.012 * min(4, len(ws) - 2)
                if best_v is None or eff > best_v[0]:
                    best_v = (eff, sc, float(res["start"]), float(res["end"]), len(ws))
            if best_v is not None:
                scored.append((best_v[0], part, lidx, best_v[2], best_v[3], best_v[4], best_v[1]))

        if ov_occ is not None:
            occ_part = "antara" if (ov_occ.get("part") == "antara" and antara_raw) else "sthayi"
            occ_lidx = 0 if occ_part == "antara" else mukhda_idx
            other_lines = [x for x in scored if not (x[1] == occ_part and x[2] == occ_lidx)]
            best_ol = max(other_lines, key=lambda x: x[0]) if other_lines else None
            if best_ol is None or best_ol[6] < float(ov_occ["score"]) + 0.14:
                covered_occ_idx.add(ov_occ_idx)
                line_occs.append(
                    {
                        "start": round(float(ov_occ["start"]), 3),
                        "end": round(float(ov_occ["end"]), 3),
                        "part": occ_part,
                        "line_idx": occ_lidx,
                        "score": round(float(ov_occ["score"]), 3),
                        "sam": round(float(ov_occ["sam"]), 3),
                    }
                )
                continue

        if not scored:
            continue
        scored.sort(key=lambda x: -x[0])
        top = scored[0]
        _, part, lidx, rs, re_s, nw, raw_sc = top

        # Margin check against competing line from the other part (sthayi vs antara)
        other_part = [x for x in scored[1:] if x[1] != part]
        if other_part and (top[0] - other_part[0][0]) < 0.035:
            continue

        # Calibrated precision floor for standalone mid-cycle lines
        min_line_sc = 0.38 if nw >= 4 else 0.44
        if part == "sthayi" and lidx == mukhda_idx:
            if rejected_windows and any(not (ub <= ra or ua >= rb) for ra, rb in rejected_windows):
                continue
            min_line_sc = max(0.38, float(sec.get("min_score", 0.28)) + 0.12)
            if raw_sc < min_line_sc:
                continue
            if ref_phon is not None and raw_sc < 0.52:
                vph = _phrase_phon_vec(probs, fps, rs, max(re_s, rs + 0.45))
                if vph is None or float(np.dot(vph, ref_phon)) < 0.60:
                    continue
        elif raw_sc < min_line_sc:
            continue

        # Antara rarely opens a long khayal section without very clean phonetic certainty
        if (
            part == "antara"
            and sec_dur >= 120.0
            and ua < s_start + min(35.0, 0.10 * sec_dur)
            and raw_sc < 0.48
        ):
            continue

        a_out = max(s_start, rs - 0.15)
        b_out = min(s_end, re_s + 0.25)
        if b_out <= a_out + 0.20:
            a_out, b_out = max(s_start, ua), min(s_end, ub)
        line_occs.append(
            {
                "start": round(a_out, 3),
                "end": round(b_out, 3),
                "part": part,
                "line_idx": lidx,
                "score": round(raw_sc, 3),
            }
        )

    # Guarantee every verified Sam occurrence appears in line_occurrences
    for oi, o in enumerate(occs):
        if oi not in covered_occ_idx:
            occ_part = "antara" if (o.get("part") == "antara" and antara_raw) else "sthayi"
            occ_lidx = 0 if occ_part == "antara" else mukhda_idx
            line_occs.append(
                {
                    "start": round(float(o["start"]), 3),
                    "end": round(float(o["end"]), 3),
                    "part": occ_part,
                    "line_idx": occ_lidx,
                    "score": round(float(o["score"]), 3),
                    "sam": round(float(o["sam"]), 3),
                }
            )

    # Sort chronologically, merge adjacent identical-line hits (gap <= 1.2 s), and keep disjoint
    line_occs.sort(key=lambda x: (x["start"], x["end"]))
    merged: list[dict] = []
    for item in line_occs:
        if (
            merged
            and merged[-1]["part"] == item["part"]
            and merged[-1]["line_idx"] == item["line_idx"]
            and item["start"] <= merged[-1]["end"] + 1.2
            and not ("sam" in merged[-1] and "sam" in item and abs(merged[-1]["sam"] - item["sam"]) > 1.0)
        ):
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
            merged[-1]["score"] = round(max(merged[-1]["score"], item["score"]), 3)
            if "sam" in item and "sam" not in merged[-1]:
                merged[-1]["sam"] = item["sam"]
        else:
            if merged and item["start"] < merged[-1]["end"]:
                distinct_sams = (
                    "sam" in item
                    and "sam" in merged[-1]
                    and abs(merged[-1]["sam"] - item["sam"]) > 1.0
                )
                if not distinct_sams and item["end"] <= merged[-1]["end"] + 0.1:
                    # Contained overlap: keep Sam-anchored or higher-scoring entry
                    if ("sam" in item and "sam" not in merged[-1]) or (
                        ("sam" in item) == ("sam" in merged[-1]) and item["score"] > merged[-1]["score"]
                    ):
                        merged[-1] = item
                    continue
                lo_b = merged[-1]["start"] + 0.05
                hi_b = item["end"] - 0.05
                if hi_b <= lo_b:
                    continue
                anchor_mid = (
                    0.5 * (merged[-1]["sam"] + item["sam"])
                    if distinct_sams
                    else 0.5 * (merged[-1]["end"] + item["start"])
                )
                mid = round(float(np.clip(anchor_mid, lo_b, hi_b)), 3)
                merged[-1]["end"] = mid
                item = {**item, "start": mid}
            if item["end"] > item["start"]:
                merged.append(item)
    return merged


def _discover_antara_start(
    sec: dict,
    line_occs: list[dict],
    s_start: float,
    s_end: float,
) -> float | None:
    """Suggest Antara onset timestamp from high-confidence curated Antara line matches."""
    sec_dur = s_end - s_start
    if sec_dur < 50.0 or sec.get("kind") == "tarana" or not sec.get("antara"):
        return None
    min_t = s_start + min(35.0, max(15.0, 0.10 * sec_dur))
    ant_hits = [lo for lo in line_occs if lo["part"] == "antara" and lo["start"] >= min_t and lo["score"] >= 0.38]
    if not ant_hits:
        return None
    for i, h in enumerate(ant_hits):
        # Require either a crisp standalone match (>= 0.44) or an independent repeat >= 10 s later
        corroborated = any(
            10.0 <= (ant_hits[j]["start"] - h["start"]) <= 90.0 for j in range(i + 1, len(ant_hits))
        )
        if corroborated or h["score"] >= 0.44:
            return round(float(h["start"]), 1)
    return None


def align_bandish(
    slug: str,
    *,
    data_dir: Path | None = None,
    write: bool = True,
) -> dict:
    """Align bandish mukhdas and curated Sthayi/Antara lines for one recording."""
    d = (data_dir or DATA) / slug
    bpath = d / "bandish.json"
    spath = d / "sam.json"
    wav = d / "work" / "vocals.wav"
    if not bpath.exists():
        raise FileNotFoundError(f"Missing {bpath}")
    if not spath.exists():
        raise FileNotFoundError(f"Missing {spath}")

    bandish = json.loads(bpath.read_text())
    sams = [float(s["t"]) for s in json.loads(spath.read_text()).get("sams", [])]
    perf_path = d / "performance.json"
    perf = json.loads(perf_path.read_text()) if perf_path.exists() else None

    no_voice: list[tuple[float, float]] = []
    sargam_spans: list[tuple[float, float]] = []
    verified_sams: list[dict] = []
    rejected_sams: list[dict] = []
    corr_path = d / "corrections.json"
    if corr_path.exists():
        corr = json.loads(corr_path.read_text())
        no_voice = [(float(r["start"]), float(r["end"])) for r in corr.get("no_voice", [])]
        sargam_spans = [(float(r["start"]), float(r["end"])) for r in corr.get("sargam", [])]
        verified_sams = [r for r in corr.get("mukhda_verified", []) if isinstance(r, dict) and "sam" in r]
        rejected_sams = [r for r in corr.get("mukhda_rejected", []) if isinstance(r, dict) and "sam" in r]

    roll_path = phonetic_roll_path(d)
    roll = None
    if roll_path.is_file():
        if data_dir is None and wav.is_file():
            roll = load_phonetic_roll(slug)
        else:
            z = np.load(roll_path, allow_pickle=False)
            roll = {k: (float(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files}
    elif wav.is_file():
        roll = load_phonetic_roll(slug) if data_dir is None else build_phonetic_roll(wav, roll_path)

    if roll is None or "log_probs" not in roll:
        raise FileNotFoundError(f"Missing phonetic roll ({roll_path}) and vocal stem ({wav})")

    log_probs = np.asarray(roll["log_probs"], dtype=np.float32)
    fps = float(roll.get("fps", 50.0))
    probs = np.exp(np.clip(log_probs, -15.0, 0.0))
    duration = log_probs.shape[0] / fps
    pgrid = _build_pitch_grid(perf, duration, dt=0.1)

    for sec in bandish.get("sections", []):
        if sec.get("kind") in ("tarana", "chhota-khayal") and not sec.get("spot_bol"):
            continue
        s_start = float(sec.get("start", 0.0))
        s_end = float(sec.get("end", duration))
        sec_sams = [t for t in sams if s_start <= t <= s_end]

        occs, all_scores, ref_phon, rejected_windows, rej_n, resc_n, ver_n = _align_section_sams(
            sec,
            sec_sams,
            roll,
            probs,
            fps,
            pgrid,
            s_start,
            s_end,
            no_voice,
            verified_sams=verified_sams,
            rejected_sams=rejected_sams,
        )
        line_occs = _align_section_lines(
            sec,
            occs,
            roll,
            probs,
            fps,
            s_start,
            s_end,
            no_voice=no_voice,
            sargam_spans=sargam_spans,
            ref_phon=ref_phon,
            rejected_windows=rejected_windows,
        )

        # Keep auto Antara onset strictly advisory in stats (never overwrite curated antara_start)
        auto_ant = _discover_antara_start(sec, line_occs, s_start, s_end)

        sec["occurrences"] = occs
        sec["line_occurrences"] = line_occs
        sec["stats"] = {
            "sams_checked": len(sec_sams),
            "detected": len(occs),
            "line_detected": len(line_occs),
            "rejected_template": rej_n,
            "rescued_template": resc_n,
            "verified_added": ver_n,
            "median_detected_score": round(float(np.median([o["score"] for o in occs])), 3) if occs else 0.0,
            "median_all_score": round(float(np.median(all_scores)), 3) if all_scores else 0.0,
        }
        if auto_ant is not None:
            sec["stats"]["antara_start_auto"] = auto_ant

    if write:
        bpath.write_text(json.dumps(bandish, indent=1, ensure_ascii=False) + "\n")
    return bandish


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Align bandish mukhdas and curated Sthayi/Antara lines on work/phonetic_roll.npz."
    )
    ap.add_argument("slugs", nargs="*", help="Recording folder name(s) under data/")
    ap.add_argument("--all", action="store_true", help="Run on all recordings with bandish.json")
    ap.add_argument("--dry-run", action="store_true", help="Compute alignments without writing bandish.json")
    args = ap.parse_args()

    slugs = list(args.slugs)
    if args.all:
        slugs = sorted(p.parent.name for p in DATA.glob("*/bandish.json"))
    if not slugs:
        ap.error("Provide one or more recording slugs or --all")

    for slug in slugs:
        out = align_bandish(slug, write=not args.dry_run)
        print(f"=== {slug} bandish alignment ===", flush=True)
        for sec in out.get("sections", []):
            st = sec.get("stats", {})
            if not st:
                continue
            print(
                f"  {sec.get('laya', '?'):12s} · \"{sec.get('mukhda', '')}\" · "
                f"mukhda={st.get('detected', 0)}/{st.get('sams_checked', 0)} "
                f"(rej={st.get('rejected_template', 0)}, resc={st.get('rescued_template', 0)}, ver={st.get('verified_added', 0)}) · "
                f"lines={st.get('line_detected', 0)} · ant={sec.get('antara_start')}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
