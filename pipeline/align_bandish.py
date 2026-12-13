#!/usr/bin/env python3
"""Layer-3 Bandish / Sahitya alignment powered by Layer-1 rolls & Layer-2 utterances.

Reads:
  data/<slug>/bandish.json           (curated mukhda / sthayi / antara lines per section)
  data/<slug>/sam.json               (tracked Sam timestamps)
  data/<slug>/performance.json       (pitch contour for melodic mukhda verification)
  data/<slug>/work/phonetic_roll.npz (Layer-1 cached 50 Hz MMS_FA log-probabilities)
  data/<slug>/work/utterance_roll.json (Layer-2 breath-segmented utterances & bol clusters)
  data/<slug>/work/vocals.wav        (fallback only when phonetic_roll.npz is absent)

Upgrades over raw Sam-window forced alignment:
  1. Instant forced alignment directly on Layer-1 `phonetic_roll.npz` (~50x faster, zero GPU).
  2. Layer-2 Sargam/Aakaar guard prevents Sargam runs from falsely matching bandish words.
  3. Self-calibrated 2-modality (melodic pitch + end-anchored phonetic) Mukhda verifier
     rejects non-mukhda lyric collisions (e.g. Antara/bol-alap near Sam) and rescues
     slightly slurred real Mukhda returns.
  4. Full-bandish line-level tracking (`line_occurrences`) aligns every Layer-2 `bol`
     utterance across ALL Sthayi and Antara lines — including mid-avartan Bol-Alap & Bol-Taan.
  5. Automated `antara_start` discovery for sections missing an Antara onset timestamp.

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
import soundfile as sf

from .phonetic_roll import build_phonetic_roll, load_phonetic_roll
from .run import DATA


def _clean_words(text: str) -> list[str]:
    """Normalize romanized bol text to MMS_FA lowercase ASCII word tokens."""
    s = text.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    return [w for w in s.split() if w]


def _extract_line_variants(text: str) -> list[list[str]]:
    """Return full-line word list, comma/semicolon clauses, and 3-4 word breath sub-phrases."""
    full = _clean_words(text)
    if not full:
        return []
    variants: list[list[str]] = [full]
    parts = [p.strip() for p in re.split(r"[,;/|]+", text) if p.strip()]
    clauses = [_clean_words(p) for p in parts] if len(parts) > 1 else [full]
    for ws in clauses:
        if len(ws) >= 2 and ws not in variants:
            variants.append(ws)
        # For long poetic lines (>= 5 words), add natural 3-4 word breath sub-phrases
        # so mid-avartan bol-alap / bol-taan statements of half a line still align cleanly.
        if len(ws) >= 5:
            win = 3 if len(ws) <= 6 else 4
            stride = max(2, win - 1)
            for i in range(0, len(ws) - win + 1, stride):
                sub = ws[i : i + win]
                if sub not in variants:
                    variants.append(sub)
            tail = ws[-win:]
            if tail not in variants:
                variants.append(tail)
    return variants


def _find_mukhda_line_idx(sec: dict, sthayi_raw: list) -> int:
    """Identify which index in `sthayi` corresponds to `sec['mukhda']` (usually 0, sometimes 1)."""
    mk_ws = set(_clean_words(sec.get("mukhda") or sec.get("spot_bol") or ""))
    if not mk_ws or len(sthayi_raw) <= 1:
        return 0
    best_idx, best_ov = 0, -1.0
    for idx, item in enumerate(sthayi_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        ws = set(_clean_words(txt))
        if not ws:
            continue
        ov = len(mk_ws & ws) / max(1, len(mk_ws))
        if ov > best_ov:
            best_ov = ov
            best_idx = idx
    return best_idx


def _load_roll_aligner():
    """Lightweight MMS_FA tokenizer + forced aligner (no neural weights loaded)."""
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    return bundle, None, None, bundle.get_tokenizer(), bundle.get_aligner()


def _load_aligner():
    """Full MMS_FA neural aligner context (fallback when phonetic_roll.npz is missing)."""
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = bundle.get_model(with_star=True).to(device)
    model.eval()
    return bundle, device, model, bundle.get_tokenizer(), bundle.get_aligner()


def _spot_roll_window(
    log_probs: np.ndarray,
    vocal_rms: np.ndarray | None,
    fps: float,
    t0: float,
    t1: float,
    words: list[str],
    tokenizer,
    aligner,
) -> tuple[float, float, float, list[float]]:
    """Run exact MMS_FA wildcard forced alignment directly on Layer-1 log_probs."""
    T = log_probs.shape[0]
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(T, int(round(t1 * fps)))
    min_frames = max(12, int(round(0.35 * fps)))
    if i1 - i0 < min_frames or not words:
        return 0.0, t0, t1, []
    if vocal_rms is not None and vocal_rms.size >= i1:
        seg_rms = vocal_rms[i0:i1]
        if float(np.sqrt(np.mean(seg_rms * seg_rms))) < 0.008:
            return 0.0, t0, t1, []

    import torch

    lp = np.asarray(log_probs[i0:i1], dtype=np.float32)
    # Exact match to torchaudio MMS_FA `append_star=True` (zero column in log-prob space)
    if lp.shape[1] == 28:
        em = torch.cat([torch.from_numpy(lp), torch.zeros((lp.shape[0], 1), dtype=torch.float32)], dim=-1)
    else:
        em = torch.from_numpy(lp)

    toks = tokenizer(["*"] + words + ["*"])
    n_toks = sum(len(t) for t in toks[1:-1])
    if n_toks == 0 or em.shape[0] < n_toks + 2:
        return 0.0, t0, t1, []

    try:
        spans = aligner(em, toks)[1:-1]
    except Exception:
        return 0.0, t0, t1, []

    actual_t0 = i0 / fps
    w_scores: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    for sp in spans:
        if not sp:
            w_scores.append(0.0)
            continue
        w_scores.append(float(np.mean([s.score for s in sp])))
        starts.append(actual_t0 + sp[0].start / fps)
        ends.append(actual_t0 + sp[-1].end / fps)
    if not starts:
        return 0.0, actual_t0, i1 / fps, w_scores
    return float(np.mean(w_scores)), min(starts), max(ends), w_scores


def _spot_window(
    wav_path: Path,
    t0: float,
    t1: float,
    words: list[str],
    bundle,
    device,
    model,
    tokenizer,
    aligner,
    info_sr: int,
    info_frames: int,
) -> tuple[float, float, float, list[float]]:
    """Legacy fallback: run MMS_FA directly on vocals.wav slice [t0, t1]."""
    i0 = max(0, int(round(t0 * info_sr)))
    i1 = min(info_frames, int(round(t1 * info_sr)))
    if i1 - i0 < int(0.35 * info_sr) or not words:
        return 0.0, t0, t1, []
    y, _ = sf.read(wav_path, start=i0, stop=i1, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if float(np.sqrt(np.mean(y * y))) < 0.008:
        return 0.0, t0, t1, []
    import torch
    import torchaudio

    wf = torch.from_numpy(y).unsqueeze(0)
    if info_sr != bundle.sample_rate:
        wf = torchaudio.functional.resample(wf, info_sr, bundle.sample_rate)
    with torch.inference_mode():
        emission, _ = model(wf.to(device))
        emission = emission[0].cpu()
    toks = tokenizer(["*"] + words + ["*"])
    spans = aligner(emission, toks)[1:-1]
    actual_t0 = i0 / info_sr
    actual_dur = (i1 - i0) / info_sr
    ratio = actual_dur / max(1, emission.shape[0])
    w_scores: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    for sp in spans:
        if not sp:
            w_scores.append(0.0)
            continue
        w_scores.append(float(np.mean([s.score for s in sp])))
        starts.append(actual_t0 + sp[0].start * ratio)
        ends.append(actual_t0 + sp[-1].end * ratio)
    if not starts:
        return 0.0, actual_t0, actual_t0 + actual_dur, w_scores
    return float(np.mean(w_scores)), min(starts), max(ends), w_scores


def _build_pitch_grid(perf: dict | None, duration: float, dt: float = 0.1) -> np.ndarray:
    """Sample performance.json pitch contour onto a uniform dt-second grid (NaN unvoiced)."""
    n = max(10, int(math.ceil(duration / dt)) + 5)
    grid = np.full(n, np.nan, dtype=np.float32)
    if not perf:
        return grid
    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    step = float(contour.get("step", 0.01))
    stride = max(1, int(round(dt / max(1e-4, step))))
    for t0, arr in runs:
        a = np.asarray(arr, dtype=np.float32)
        for k in range(0, a.size, stride):
            idx = int(round((float(t0) + k * step) / dt))
            if 0 <= idx < n:
                grid[idx] = a[k]
    return grid


def _pitch_slice(pgrid: np.ndarray, t0: float, t1: float, dt: float = 0.1) -> np.ndarray:
    L = max(4, int(round((t1 - t0) / dt)))
    out = np.full(L, np.nan, dtype=np.float32)
    i0 = int(round(t0 / dt))
    for k in range(L):
        idx = i0 + k
        if 0 <= idx < pgrid.size:
            out[k] = pgrid[idx]
    return out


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
    """Cycle-length ratio with a ±6% steady-tempo deadband so steady sections avoid resampling jitter."""
    if anchor_cyc <= 0.1:
        return 1.0
    s = float(np.clip(local_cyc / anchor_cyc, 0.55, 1.45))
    return 1.0 if abs(s - 1.0) <= 0.06 else s


def _pitch_slice_scaled(
    pgrid: np.ndarray,
    t_sam: float,
    pre_s: float,
    post_s: float,
    scale: float = 1.0,
    n_pts: int | None = None,
    dt: float = 0.1,
) -> np.ndarray:
    """Sample pitch contour over [t_sam - pre_s*scale, t_sam + post_s*scale) onto fixed n_pts grid."""
    if n_pts is None:
        n_pts = max(4, int(round((pre_s + post_s) / dt)))
    ts = np.linspace(t_sam - pre_s * scale, t_sam + post_s * scale, n_pts, endpoint=False)
    idx = np.round(ts / dt).astype(int)
    out = np.full(n_pts, np.nan, dtype=np.float32)
    ok = (idx >= 0) & (idx < pgrid.size)
    out[ok] = pgrid[idx[ok]]
    return out


def _phon_profile(probs: np.ndarray | None, fps: float, t0: float, t1: float, n_bins: int = 5) -> np.ndarray | None:
    """Time-warped phrase phonetic profile (temporal bins + bag) for [t0, t1], L2-normalized."""
    if probs is None:
        return None
    T = probs.shape[0]
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(T, int(round(t1 * fps)))
    if i1 - i0 < n_bins:
        return None
    sub = probs[i0:i1, 1:].astype(np.float32)
    edges = np.linspace(0, sub.shape[0], n_bins + 1).astype(int)
    bins = np.zeros((n_bins, sub.shape[1]), dtype=np.float32)
    for k in range(n_bins):
        s0, s1 = edges[k], max(edges[k] + 1, edges[k + 1])
        bins[k] = sub[s0:s1].mean(axis=0)
    bag = sub.mean(axis=0) * math.sqrt(n_bins * 0.75)
    v = np.concatenate([bins.ravel(), bag])
    nrm = float(np.linalg.norm(v))
    return (v / nrm) if nrm > 1e-6 else None


def _l2_window_is_non_bol(utts: list[dict], t0: float, t1: float) -> bool:
    """Return True if Layer-2 utterances strongly identify [t0, t1] as Sargam or Aakaar."""
    if not utts:
        return False
    tot_ov = 0.0
    non_bol_ov = 0.0
    for u in utts:
        ua, ub = float(u["start"]), float(u["end"])
        if ub <= t0:
            continue
        if ua >= t1:
            break
        ov = max(0.0, min(t1, ub) - max(t0, ua))
        if ov <= 0.0:
            continue
        tot_ov += ov
        mode = str(u.get("mode") or "")
        conf = float(u.get("mode_conf", 0.5))
        if mode in ("sargam", "aakaar") and conf >= 0.72:
            non_bol_ov += ov
    return tot_ov >= 0.6 and (non_bol_ov / tot_ov) >= 0.68


def _overlapping_utts(utts: list[dict], t0: float, t1: float) -> list[dict]:
    out: list[dict] = []
    for u in utts:
        if float(u["end"]) <= t0:
            continue
        if float(u["start"]) >= t1:
            break
        out.append(u)
    return out


def _align_section_lines(
    sec: dict,
    utts: list[dict],
    occs: list[dict],
    log_probs: np.ndarray | None,
    probs: np.ndarray | None,
    vocal_rms: np.ndarray | None,
    fps: float,
    tokenizer,
    aligner,
    s_start: float,
    s_end: float,
    *,
    ref_phon: np.ndarray | None = None,
    rejected_windows: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Align every Layer-2 `bol`/`mixed` utterance against ALL Sthayi & Antara lines."""
    if log_probs is None or not utts:
        return []
    if sec.get("kind") == "tarana":
        return []

    sthayi_raw = sec.get("sthayi") or []
    if not sthayi_raw and sec.get("mukhda"):
        sthayi_raw = [{"text": sec["mukhda"], "dev": sec.get("devanagari", "")}]
    antara_raw = sec.get("antara") or []
    mukhda_idx = _find_mukhda_line_idx(sec, sthayi_raw)

    # Build normalized line catalog: (part, line_idx, variants)
    catalog: list[tuple[str, int, list[list[str]]]] = []
    for idx, item in enumerate(sthayi_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        vs = _extract_line_variants(txt)
        # For mukhda line, also include spot_bol (+ sam_word) if distinct
        if idx == mukhda_idx:
            sb = _clean_words(sec.get("spot_bol") or "")
            sw = _clean_words(sec.get("sam_word") or "")
            if sb and sb not in vs:
                vs.append(sb)
            if sb and sw and sw[-1] not in sb:
                sb_full = sb + sw
                if sb_full not in vs:
                    vs.append(sb_full)
        if vs:
            catalog.append(("sthayi", idx, vs))
    for idx, item in enumerate(antara_raw):
        txt = item.get("text", "") if isinstance(item, dict) else str(item)
        vs = _extract_line_variants(txt)
        if idx == 0:
            asb = _clean_words(sec.get("antara_spot_bol") or "")
            if asb and asb not in vs:
                vs.append(asb)
        if vs:
            catalog.append(("antara", idx, vs))

    if not catalog:
        return []

    sec_dur = max(1.0, s_end - s_start)
    has_antara_lines = any(p == "antara" for p, _, _ in catalog)
    line_occs: list[dict] = []
    covered_occ_idx: set[int] = set()

    for u in utts:
        ua, ub = float(u["start"]), float(u["end"])
        if ub < s_start - 0.5 or ua > s_end + 0.5:
            continue
        mode = str(u.get("mode") or "")
        if mode not in ("bol", "mixed"):
            continue
        dur = ub - ua
        pm = u.get("phonetic_metrics") or {}
        if dur < 1.0 or float(pm.get("cons_s", 0.0)) < 0.70:
            continue

        # Check if this utterance already hosts a verified Mukhda occurrence
        ov_occ = None
        ov_occ_idx = -1
        for oi, o in enumerate(occs):
            ov = min(ub, float(o["end"])) - max(ua, float(o["start"]))
            if ov >= min(0.9, 0.45 * (float(o["end"]) - float(o["start"]))):
                ov_occ = o
                ov_occ_idx = oi
                break

        # Score all curated lines on this exact breath utterance
        w0 = max(s_start, ua - 0.15)
        w1 = min(s_end, ub + 0.15)
        scored: list[tuple[float, str, int, float, float, int, int]] = []
        for part, lidx, variants in catalog:
            best_v = None
            for ws in variants:
                sc, rs, re_s, w_scs = _spot_roll_window(
                    log_probs, vocal_rms, fps, w0, w1, ws, tokenizer, aligner
                )
                strong = sum(1 for x in w_scs if x >= 0.25)
                need = max(2 if len(ws) >= 2 else 1, int(math.ceil(0.55 * len(ws))))
                if strong < need:
                    continue
                # Slight bonus for longer phrase matches so a 4-word line beats a 2-word fragment
                eff = sc + 0.012 * min(4, len(ws) - 2)
                if best_v is None or eff > best_v[0]:
                    best_v = (eff, sc, rs, re_s, strong, len(ws))
            if best_v is not None:
                scored.append((best_v[0], part, lidx, best_v[2], best_v[3], best_v[4], best_v[5], best_v[1]))

        if ov_occ is not None:
            occ_part = "antara" if ov_occ.get("part") == "antara" else "sthayi"
            occ_lidx = 0 if occ_part == "antara" else mukhda_idx
            # Prefer verified Sam occurrence unless another line overwhelmingly beats it on this utterance
            other_lines = [x for x in scored if not (x[1] == occ_part and x[2] == occ_lidx)]
            best_ol = max(other_lines, key=lambda x: x[0]) if other_lines else None
            if best_ol is None or best_ol[7] < float(ov_occ["score"]) + 0.14:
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
        _, part, lidx, rs, re_s, strong, nw, raw_sc = top

        # Margin check against the best competing line from the OTHER part (sthayi vs antara)
        other_part = [x for x in scored[1:] if x[1] != part]
        if other_part and (top[0] - other_part[0][0]) < 0.035:
            continue

        # Calibrated threshold for standalone mid-cycle lines vs Sam-anchored mukhdas.
        # Short <= 3-word sub-phrases away from Sam need crisp phonetic certainty (>= 0.44)
        # so unrelated bol-alap words don't falsely match common short word triples.
        min_line_sc = 0.38 if nw >= 4 else 0.44
        if part == "sthayi" and lidx == mukhda_idx:
            # Never re-admit a Sam window already rejected by Pass-2 2-modality template verifier
            if rejected_windows and any(not (ub <= ra or ua >= rb) for ra, rb in rejected_windows):
                continue
            # Mukhda away from Sam needs crisp phonetic evidence + phrase-template agreement
            min_line_sc = max(0.38, float(sec.get("min_score", 0.28)) + 0.14)
            if raw_sc < min_line_sc:
                continue
            if ref_phon is not None and raw_sc < 0.54:
                vph = _phon_profile(probs, fps, rs, max(re_s, rs + 0.45))
                if vph is None or float(np.dot(vph, ref_phon)) < 0.62:
                    continue
        elif raw_sc < min_line_sc:
            continue

        # Khayal structure guard: Antara almost never appears in the opening 12% of a long section
        # unless the singer is already dwelling in the upper octave or scores very cleanly.
        if (
            part == "antara"
            and sec_dur >= 120.0
            and ua < s_start + min(40.0, 0.12 * sec_dur)
            and float(u.get("taar_frac", 0.0)) < 0.15
            and raw_sc < 0.48
        ):
            continue

        a_out = max(s_start, min(ua, rs) if rs - ua <= 0.6 else max(ua, rs - 0.15))
        b_out = min(s_end, max(ub, re_s) if ub - re_s <= 0.6 else min(ub, re_s + 0.25))
        if b_out <= a_out + 0.25:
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

    # Guarantee every verified Sam occurrence also appears in line_occurrences
    for oi, o in enumerate(occs):
        if oi not in covered_occ_idx:
            occ_part = "antara" if o.get("part") == "antara" else "sthayi"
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

    # Sort chronologically and cleanly merge adjacent identical-line hits (gap <= 1.2s)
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
            # Trim tiny overlap with a different preceding line so intervals stay cleanly disjoint
            if merged and item["start"] < merged[-1]["end"]:
                mid = round(0.5 * (merged[-1]["end"] + item["start"]), 3)
                merged[-1]["end"] = max(merged[-1]["start"] + 0.1, mid)
                item = {**item, "start": min(item["end"] - 0.1, mid)}
            merged.append(item)

    return merged


def _discover_antara_start(
    sec: dict,
    line_occs: list[dict],
    utts: list[dict],
    occs: list[dict],
    s_start: float,
    s_end: float,
) -> float | None:
    """Automatically estimate Antara onset timestamp from Antara line hits or Taar bol onset."""
    sec_dur = s_end - s_start
    if sec_dur < 50.0 or sec.get("kind") == "tarana":
        return None
    min_t = s_start + min(40.0, max(20.0, 0.12 * sec_dur))

    # Case A: Antara lyrics exist -> first high-confidence Antara line match past opening Sthayi
    ant_hits = [lo for lo in line_occs if lo["part"] == "antara" and lo["start"] >= min_t and lo["score"] >= 0.37]
    if ant_hits:
        for i, h in enumerate(ant_hits):
            # Prefer a hit corroborated by another Antara hit within 90s or strong score >= 0.44
            corroborated = any(
                0.0 < (ant_hits[j]["start"] - h["start"]) <= 90.0 for j in range(i + 1, len(ant_hits))
            )
            if corroborated or h["score"] >= 0.44:
                return round(float(h["start"]), 1)
        return round(float(ant_hits[0]["start"]), 1)

    # Case B: No Antara text curated -> detect first sustained Taar-register bol arrival (not Mukhda, not fast Taan)
    if utts:
        min_taar_t = s_start + max(35.0, 0.15 * sec_dur)
        taar_bols: list[dict] = []
        for u in utts:
            ua, ub = float(u["start"]), float(u["end"])
            if ua < min_taar_t or ub > s_end - 10.0:
                continue
            if u.get("mode") not in ("bol", "mixed"):
                continue
            if float(u.get("taar_frac", 0.0)) < 0.28 or float(u.get("vel_c", 0.0)) >= 1950.0:
                continue
            # Exclude verified Mukhda occurrences
            if any(not (ub <= float(o["start"]) or ua >= float(o["end"])) for o in occs):
                continue
            taar_bols.append(u)
        for i, u in enumerate(taar_bols):
            ua = float(u["start"])
            # Require either a long sustained Taar bol (>= 4.5s) or a pair within 45s
            dur_near = sum(float(v["dur"]) for v in taar_bols[i:] if float(v["start"]) - ua <= 45.0)
            cnt_near = sum(1 for v in taar_bols[i:] if float(v["start"]) - ua <= 45.0)
            if dur_near >= 4.5 and (cnt_near >= 2 or float(u["dur"]) >= 4.5):
                return round(ua, 1)
    return None


def align_bandish(
    slug: str,
    *,
    aligner_ctx=None,
    data_dir: Path | None = None,
) -> dict:
    """Align bandish mukhdas and full Sthayi/Antara lines for one recording."""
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
    perf = json.loads((d / "performance.json").read_text()) if (d / "performance.json").exists() else None
    corr_path = d / "corrections.json"
    no_voice: list[tuple[float, float]] = []
    if corr_path.exists():
        no_voice = [
            (float(r["start"]), float(r["end"]))
            for r in json.loads(corr_path.read_text()).get("no_voice", [])
        ]

    # Layer-1 phonetic roll (cached 50 Hz MMS_FA log_probs -> instant alignment)
    roll = None
    roll_path = d / "work" / "phonetic_roll.npz"
    if roll_path.exists():
        roll = load_phonetic_roll(slug) if data_dir is None else build_phonetic_roll(wav, roll_path)
    elif wav.exists() and data_dir is None:
        roll = load_phonetic_roll(slug)

    log_probs: np.ndarray | None = None
    vocal_rms: np.ndarray | None = None
    probs: np.ndarray | None = None
    fps = 50.0
    if roll is not None and "log_probs" in roll:
        log_probs = np.asarray(roll["log_probs"], dtype=np.float32)
        vocal_rms = np.asarray(roll["vocal_rms"], dtype=np.float32) if "vocal_rms" in roll else None
        fps = float(roll.get("fps", 50.0))
        probs = np.exp(np.clip(log_probs, -15.0, 0.0))
        duration = log_probs.shape[0] / fps
    elif wav.exists():
        info = sf.info(wav)
        duration = float(info.duration)
    else:
        raise FileNotFoundError(f"Missing both {roll_path} and {wav}")

    # Layer-2 breath-segmented utterances & bol clusters
    utt_path = d / "work" / "utterance_roll.json"
    utts: list[dict] = []
    if utt_path.exists():
        utts = json.loads(utt_path.read_text()).get("utterances", [])

    # Layer-1 melodic contour grid (10 Hz) for 2-modality mukhda verification
    pgrid = _build_pitch_grid(perf, duration, dt=0.1)

    if aligner_ctx is not None:
        bundle, device, model, tokenizer, aligner = aligner_ctx
    elif log_probs is not None:
        bundle, device, model, tokenizer, aligner = _load_roll_aligner()
    else:
        bundle, device, model, tokenizer, aligner = _load_aligner()

    wav_info = sf.info(wav) if (log_probs is None and wav.exists()) else None

    def _spot(t0: float, t1: float, words: list[str]) -> tuple[float, float, float, list[float]]:
        if log_probs is not None:
            return _spot_roll_window(log_probs, vocal_rms, fps, t0, t1, words, tokenizer, aligner)
        assert wav_info is not None and model is not None
        return _spot_window(
            wav, t0, t1, words, bundle, device, model, tokenizer, aligner, wav_info.samplerate, wav_info.frames
        )

    for sec in bandish.get("sections", []):
        if sec.get("kind") in ("tarana", "chhota-khayal") and not sec.get("spot_bol"):
            continue
        s_start = float(sec.get("start", 0.0))
        s_end = float(sec.get("end", duration))
        spot_text = sec.get("spot_bol") or sec.get("mukhda") or ""
        words = _clean_words(spot_text)
        sam_word_tokens = _clean_words(sec.get("sam_word") or "")
        has_extra_sam_word = bool(sam_word_tokens and sam_word_tokens[-1] not in words)
        words_with_sam = (words + sam_word_tokens) if has_extra_sam_word else words
        ant_words = _clean_words(sec.get("antara_spot_bol") or "")
        ant_start = sec.get("antara_start")
        pre_s = float(sec.get("pre_sam_s", 3.5))
        post_s = float(sec.get("post_sam_s", 1.2))
        min_score = float(sec.get("min_score", 0.28))

        sec_sams = [t for t in sams if s_start - 2.0 <= t <= s_end + 2.0]
        sec_cycs = _compute_local_cycles(sec_sams)
        raw_cands: list[dict] = []
        all_scores: list[float] = []

        # --- Pass 1: Score every tracked Sam (with Layer-2 Sargam/Aakaar guard) ---
        for t_sam, local_cyc in zip(sec_sams, sec_cycs):
            if any(a <= t_sam <= b for a, b in no_voice):
                all_scores.append(0.0)
                continue
            w0, w1 = t_sam - pre_s, t_sam + post_s
            if _l2_window_is_non_bol(utts, w0, w1):
                all_scores.append(0.0)
                continue

            sc, ws, we, w_scores = _spot(w0, w1, words)
            # Check Sam-word alignment when `sam_word` was omitted from `spot_bol`
            sam_w_sc = None
            if has_extra_sam_word and sc >= min_score - 0.08:
                _, _, _, ws_full = _spot(w0, w1 + 0.4, words_with_sam)
                if len(ws_full) >= len(sam_word_tokens):
                    sam_w_sc = float(np.mean(ws_full[-len(sam_word_tokens) :]))

            best_sc, best_ws, best_we, best_w = sc, ws, we, w_scores
            best_words = words
            is_ant_spot = False
            if ant_words and (ant_start is None or t_sam >= float(ant_start) - 18.0):
                asc, aws, awe, aw_scores = _spot(w0, w1, ant_words)
                if asc > best_sc and sum(1 for x in aw_scores if x >= 0.25) >= max(1, (len(ant_words) + 1) // 2):
                    best_sc, best_ws, best_we, best_w = asc, aws, awe, aw_scores
                    best_words = ant_words
                    is_ant_spot = True

            all_scores.append(best_sc)
            strong_words = sum(1 for x in best_w if x >= 0.25)
            need_strong = max(1, (len(best_words) + 1) // 2)
            # Keep all non-sargam/non-aakaar Sam windows for Pass-2 template verification & melodic lock
            ov_u = _overlapping_utts(utts, max(w0, best_ws - 0.2), min(w1, best_we + 0.2))
            clusters = {int(u["cluster"]) for u in ov_u if u.get("cluster") is not None}
            raw_cands.append(
                {
                    "sam": t_sam,
                    "cyc": local_cyc,
                    "ws": best_ws,
                    "we": best_we,
                    "score": best_sc,
                    "strong": strong_words,
                    "need_strong": need_strong,
                    "sam_w_sc": sam_w_sc,
                    "is_ant_spot": is_ant_spot,
                    "clusters": clusters,
                    "ov_utts": ov_u,
                }
            )

        # --- Pass 2: Self-calibrated 2-modality Mukhda Template Verification ---
        # Phonetic template uses the aligned phrase span [ws, we] (tempo/beat-shift invariant!),
        # while melodic template uses cycle-normalized Sam-anchored contours so accelerating
        # Madhya/Drut cycles (e.g. 5.1 s -> 3.6 s) stay beat-aligned to the Mukhda tune.
        tpl_pre = min(4.5, pre_s)
        tpl_post = min(1.5, post_s)
        anchor_floor = max(min_score + 0.03, 0.28)
        anchors = sorted(
            [
                c
                for c in raw_cands
                if not c["is_ant_spot"]
                and c["score"] >= anchor_floor
                and c["strong"] >= c["need_strong"]
            ],
            key=lambda x: -x["score"],
        )[:8]
        if len(anchors) < 3:
            anchors = sorted(
                [
                    c
                    for c in raw_cands
                    if not c["is_ant_spot"]
                    and c["score"] >= min_score
                    and c["strong"] >= c["need_strong"]
                ],
                key=lambda x: -x["score"],
            )[:8]

        ref_pitch: np.ndarray | None = None
        ref_pitch_core: np.ndarray | None = None
        core_pre = min(2.8, pre_s)
        core_post = min(0.8, post_s)
        n_tpl = max(4, int(round((tpl_pre + tpl_post) / 0.1)))
        n_core = max(4, int(round((core_pre + core_post) / 0.1)))
        anchor_cyc = float(np.median([a["cyc"] for a in anchors])) if anchors else 5.0
        ref_phon: np.ndarray | None = None
        mukhda_cluster_counts: dict[int, int] = {}
        if len(anchors) >= 3:
            p_stack = [
                _pitch_slice_scaled(
                    pgrid, c["sam"], tpl_pre, tpl_post, _tempo_scale(c["cyc"], anchor_cyc), n_tpl
                )
                for c in anchors
            ]
            pc_stack = [
                _pitch_slice_scaled(
                    pgrid, c["sam"], core_pre, core_post, _tempo_scale(c["cyc"], anchor_cyc), n_core
                )
                for c in anchors
            ]
            with np.errstate(all="ignore"):
                rp = np.nanmedian(np.vstack(p_stack), axis=0)
                rpc = np.nanmedian(np.vstack(pc_stack), axis=0)
            if int(np.isfinite(rp).sum()) >= 10:
                ref_pitch = rp
            if int(np.isfinite(rpc).sum()) >= 14:
                ref_pitch_core = rpc
            ph_list = [
                v
                for c in anchors
                if (v := _phon_profile(probs, fps, c["ws"], max(c["we"], c["ws"] + 0.45))) is not None
            ]
            if len(ph_list) >= 3:
                rph = np.mean(np.vstack(ph_list), axis=0)
                nrm = float(np.linalg.norm(rph))
                if nrm > 1e-6:
                    ref_phon = rph / nrm
            for c in anchors:
                for cid in c["clusters"]:
                    mukhda_cluster_counts[cid] = mukhda_cluster_counts.get(cid, 0) + 1
        # Also track clusters that contain at least one raw-verified Mukhda (handles clusters
        # whose verified members weren't in the top-8 score anchors, e.g. melodic variations).
        passed_mukhda_clusters: set[int] = set()
        for c in raw_cands:
            if not c["is_ant_spot"] and c["score"] >= min_score and c["strong"] >= c["need_strong"]:
                passed_mukhda_clusters.update(c["clusters"])
        mukhda_clusters = {cid for cid, cnt in mukhda_cluster_counts.items() if cnt >= 2}

        occs: list[dict] = []
        rejected_windows: list[tuple[float, float]] = []
        rejected_tpl = 0
        rescued_tpl = 0
        jitter_shifts = (-0.2, -0.1, 0.0, 0.1, 0.2)
        for c in raw_cands:
            t_sam = c["sam"]
            sc = c["score"]
            scale = _tempo_scale(c["cyc"], anchor_cyc)
            passed_raw = sc >= min_score and c["strong"] >= c["need_strong"]

            p_mae = 999.0
            ph_cos = 1.0
            if ref_pitch is not None:
                for sh in jitter_shifts:
                    wp = _pitch_slice_scaled(pgrid, t_sam + sh, tpl_pre, tpl_post, scale, n_tpl)
                    val = np.isfinite(wp) & np.isfinite(ref_pitch)
                    if int(val.sum()) >= 8:
                        m = float(np.mean(np.abs(wp[val] - ref_pitch[val])))
                        if m < p_mae:
                            p_mae = m
            if ref_phon is not None:
                vph = _phon_profile(probs, fps, c["ws"], max(c["we"], c["ws"] + 0.45))
                ph_cos = float(np.dot(vph, ref_phon)) if vph is not None else 0.0

            in_mukhda_cl = bool(c["clusters"] & mukhda_clusters)

            if passed_raw:
                # Reject borderline forced-aligner collisions (e.g. unrelated Antara/bol-alap near Sam)
                # when BOTH melodic & phrase-warped phonetic templates disagree with the section's mukhda.
                if not c["is_ant_spot"] and ref_phon is not None and sc < max(0.50, min_score + 0.22):
                    disagrees_both = (ref_pitch is not None and p_mae > 265.0 and ph_cos < 0.62)
                    very_low_phon = ph_cos < 0.44
                    sam_word_miss = (
                        c["sam_w_sc"] is not None
                        and c["sam_w_sc"] < 0.14
                        and ref_pitch is not None
                        and p_mae > 220.0
                        and ph_cos < 0.68
                    )
                    if (disagrees_both or very_low_phon or sam_word_miss) and not in_mukhda_cl:
                        rejected_tpl += 1
                        rejected_windows.append((c["ws"] - 0.2, max(c["we"], t_sam + 0.5)))
                        continue
            else:
                # Rescue slightly slurred or noise-masked real Mukhda returns confirmed by templates.
                if c["is_ant_spot"] or ref_phon is None:
                    continue
                rescued_melodic_only = False
                if sc >= max(0.18, min_score - 0.08):
                    strong_2mod = (
                        ref_pitch is not None
                        and p_mae <= 215.0
                        and ph_cos >= 0.68
                        and ((185.0 - p_mae) / 55.0 + (ph_cos - 0.68) / 0.12) >= 1.0
                    )
                    strong_cl = (in_mukhda_cl and ph_cos >= 0.66) or (
                        bool(c["clusters"] & passed_mukhda_clusters) and ph_cos >= 0.78
                    )
                elif sc >= max(0.12, min_score - 0.14):
                    # Soft legato Mukhda (sc 0.12..0.18): require tight lock on BOTH pitch & phonetics
                    strong_2mod = ref_pitch is not None and p_mae <= 165.0 and ph_cos >= 0.82
                    strong_cl = False
                else:
                    strong_2mod = False
                    strong_cl = False

                # Sub-semitone cycle-normalized core melodic Mukhda lock (catches fast/accelerating
                # Drut cadences where tabla/bleed blanks out MMS_FA consonants while CREPE locks onto
                # the Mukhda tune within <= 80c alone, or <= 95c when corroborated by bol/phonetics).
                if not (strong_2mod or strong_cl) and ref_pitch_core is not None:
                    n_ref_c = int(np.isfinite(ref_pitch_core).sum())
                    mae_c = 999.0
                    for sh in jitter_shifts:
                        wpc = _pitch_slice_scaled(pgrid, t_sam + sh, core_pre, core_post, scale, n_core)
                        val_c = np.isfinite(wpc) & np.isfinite(ref_pitch_core)
                        if int(val_c.sum()) >= max(14, int(0.65 * n_ref_c)):
                            mc = float(np.mean(np.abs(wpc[val_c] - ref_pitch_core[val_c])))
                            if mc < mae_c:
                                mae_c = mc
                    bol_c = [
                        u for u in _overlapping_utts(utts, t_sam - core_pre * scale, t_sam + core_post * scale)
                        if u.get("mode") in ("bol", "mixed")
                        and float((u.get("phonetic_metrics") or {}).get("cons_s", 0.0)) >= 1.25
                    ]
                    has_pure_bol = any(u.get("mode") == "bol" for u in bol_c)
                    corroborated = (sc >= 0.12 and has_pure_bol) or (ph_cos >= 0.72)
                    if bol_c and (mae_c <= 80.0 or (mae_c <= 95.0 and corroborated)):
                        strong_2mod = True
                        rescued_melodic_only = True

                if not (strong_2mod or strong_cl):
                    continue
                rescued_tpl += 1
                if rescued_melodic_only:
                    ws_c = max(s_start, t_sam - core_pre * scale)
                    we_c = min(s_end, t_sam + 0.5 * scale)
                    c = {
                        **c,
                        "ws": ws_c,
                        "we": we_c,
                        "ov_utts": _overlapping_utts(utts, ws_c, we_c + 0.3),
                    }

            # Breath-exact boundary refinement using overlapping Layer-2 bol utterances
            o_start = max(s_start, c["ws"] - 0.15)
            o_end = min(s_end, max(c["we"], t_sam + 0.65) + 0.35)
            bol_ov = [u for u in c["ov_utts"] if u.get("mode") in ("bol", "mixed")]
            if bol_ov:
                u_min = min(float(u["start"]) for u in bol_ov)
                u_max = max(float(u["end"]) for u in bol_ov)
                snap_tol = 0.65 if (not passed_raw and c["ws"] < u_min) else 0.25
                if u_min > o_start and u_min <= c["ws"] + snap_tol:
                    o_start = u_min
                if u_max < o_end and u_max >= t_sam + 0.25:
                    o_end = u_max
            if o_end <= o_start + 0.15:
                o_end = min(s_end, o_start + 0.5)

            occ_entry = {
                "sam": round(t_sam, 3),
                "start": round(o_start, 3),
                "end": round(o_end, 3),
                "score": round(sc, 3),
            }
            if c["is_ant_spot"]:
                occ_entry["part"] = "antara"
            occs.append(occ_entry)

        # --- Pass 3: Full-bandish line-level tracking across all Sthayi & Antara lines ---
        line_occs = _align_section_lines(
            sec,
            utts,
            occs,
            log_probs,
            probs,
            vocal_rms,
            fps,
            tokenizer,
            aligner,
            s_start,
            s_end,
            ref_phon=ref_phon,
            rejected_windows=rejected_windows,
        )

        # --- Pass 4: Automated Antara onset discovery ---
        auto_ant = _discover_antara_start(sec, line_occs, utts, occs, s_start, s_end)
        if sec.get("antara_start") is None and auto_ant is not None:
            sec["antara_start"] = auto_ant
            sec["antara_start_source"] = "auto"

        sec["occurrences"] = occs
        sec["line_occurrences"] = line_occs
        sec["stats"] = {
            "sams_checked": len(sec_sams),
            "detected": len(occs),
            "line_detected": len(line_occs),
            "rejected_template": rejected_tpl,
            "rescued_template": rescued_tpl,
            "median_detected_score": round(float(np.median([o["score"] for o in occs])), 3) if occs else 0.0,
            "median_all_score": round(float(np.median(all_scores)), 3) if all_scores else 0.0,
        }
        if auto_ant is not None:
            sec["stats"]["antara_start_auto"] = auto_ant

    bpath.write_text(json.dumps(bandish, indent=1, ensure_ascii=False))
    return bandish


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Align bandish mukhdas and full Sthayi/Antara lines using Layer-1 rolls & Layer-2 utterances."
    )
    ap.add_argument("slugs", nargs="*", help="Recording folder name(s) under data/")
    ap.add_argument("--all", action="store_true", help="Run on all recordings with bandish.json")
    args = ap.parse_args()

    slugs = list(args.slugs)
    if args.all:
        slugs = sorted(p.parent.name for p in DATA.glob("*/bandish.json"))
    if not slugs:
        ap.error("Provide one or more recording slugs or --all")

    ctx = _load_roll_aligner()
    for slug in slugs:
        out = align_bandish(slug, aligner_ctx=ctx)
        print(f"=== {slug} bandish alignment ===", flush=True)
        for sec in out.get("sections", []):
            st = sec.get("stats", {})
            if not st:
                continue
            print(
                f"  {sec.get('laya', '?'):12s} · \"{sec.get('mukhda', '')}\" · "
                f"mukhda={st.get('detected', 0)}/{st.get('sams_checked', 0)} "
                f"(rej={st.get('rejected_template', 0)}, resc={st.get('rescued_template', 0)}) · "
                f"lines={st.get('line_detected', 0)} · ant={sec.get('antara_start')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
