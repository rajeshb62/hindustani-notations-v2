#!/usr/bin/env python3
"""Independent cross-layer automated Phase Identification auditor & golden-spot checker.

Mirrors `pipeline/audit_sam.py` for phases: cross-checks `expression.json` phases
against four independent signal layers to surface measurable contradictions, blind spots,
and low-confidence stretches without needing a human to audit 40 minutes by ear:

  1. Pitch contour (`performance.json`): voiced coverage, F0 Hz register, kinematics.
  2. Layer-1 phonetics (`work/phonetic_roll.npz`, optional): Sargam consonant share,
     pitch-synchronized swara pulses, non-sargam consonants, high-F0 CTC blanking.
  3. Layer-2 utterances (`work/utterance_roll.json`): breath boundaries, vocal mode
     (`sargam` / `bol` / `aakaar` / `mixed`), repeating-bol clusters.
  4. Layer-3 bandish (`bandish.json`): verified Sthayi/Antara occurrences & lines.

Audit checks per recording:
  - `unlabeled_voiced_gap`:      Sustained voiced singing (>= 3.0 s) with no phase label.
  - `silent_phase_overhang`:     Phase edge extending >= 1.5 s into unvoiced silence.
  - `bandish_phase_mismatch`:    Verified Mukhda/Antara occurrence (>= 3.0 s) not labeled `bandish`.
  - `unmatched_bandish_cluster`: `bandish` phase backed by a Layer-2 repeating cluster with no curated lyric match.
  - `sargam_bandish_contradiction`: `sargam`/`sargam_taan` overlapping verified Mukhda or failing Sargam phonetics.
  - `slurred_sargam_as_bol_taan`:   `bol_taan` whose phonetics/utterances indicate pitch-synchronized Sargam.
  - `high_f0_phonetic_blindspot`:   High-register (> 320 Hz) `vistar`/`taar` where MMS_FA blanks > 90% yet weak posteriors stay pitch-synced.
  - `rapid_phase_flicker`:          4+ phase starts inside <= 12 s, or sub-threshold phase stubs (< 2.5 s).
  - `low_confidence_phase`:         Ranked lowest-confidence phases (`conf < 0.65`) for targeted spot-check.

Usage:
    .venv/bin/python -m pipeline.audit_phases desh-kalyan-chattopadhyay
    .venv/bin/python -m pipeline.audit_phases --all
    .venv/bin/python -m pipeline.audit_phases --all --write
    .venv/bin/python -m pipeline.audit_phases --check-golden
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analyze_performance import (
    PHASE_MIN_DUR,
    extract_contour_features,
    extract_phonetic_features,
)
from .run import DATA


def _fmt_t(sec: float) -> str:
    s = max(0.0, float(sec))
    return f"{int(s // 60)}:{s % 60:05.2f}"


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _load_no_voice(rec_dir: Path) -> list[tuple[float, float]]:
    p = rec_dir / "corrections.json"
    if not p.is_file():
        return []
    try:
        cfg = json.loads(p.read_text())
        return [(float(r["start"]), float(r["end"])) for r in cfg.get("no_voice", [])]
    except Exception:
        return []


def _load_phonetic_roll_npz(rec_dir: Path) -> dict | None:
    """Load cached work/phonetic_roll.npz cleanly without importing torch."""
    p = rec_dir / "work" / "phonetic_roll.npz"
    if not p.is_file():
        return None
    try:
        z = np.load(p, allow_pickle=False)
        if "log_probs" not in z or "labels" not in z:
            return None
        out = {
            "log_probs": np.asarray(z["log_probs"], dtype=np.float32),
            "labels": [str(x) for x in z["labels"].tolist()],
            "fps": float(z["fps"]) if "fps" in z else 50.0,
        }
        if "vocal_rms" in z:
            out["vocal_rms"] = np.asarray(z["vocal_rms"], dtype=np.float32)
        return out
    except Exception:
        return None


def _per_sec_median_f0_hz(perf: dict, n_sec: int) -> np.ndarray:
    """Compute per-second median vocal F0 in Hz from performance.json contour & sa_hz."""
    sa_hz = float(perf.get("sa_hz") or 0.0)
    f0_sec = np.full(n_sec, np.nan, dtype=np.float32)
    if sa_hz <= 20.0:
        return f0_sec
    contour = perf.get("contour") or {}
    runs = contour.get("runs") or []
    step = float(contour.get("step", 0.01))
    buckets: list[list[float]] = [[] for _ in range(n_sec)]
    for t0_raw, arr in runs:
        t0 = float(t0_raw)
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0:
            continue
        ts = t0 + np.arange(a.size) * step
        secs = np.floor(ts).astype(int)
        for s_idx in np.unique(secs):
            if 0 <= s_idx < n_sec:
                vals = a[secs == s_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    buckets[s_idx].append(float(np.median(vals)))
    for s_idx, vals in enumerate(buckets):
        if vals:
            c = float(np.median(vals))
            f0_sec[s_idx] = float(sa_hz * (2.0 ** (c / 1200.0)))
    return f0_sec


def audit_phases(
    slug: str,
    *,
    data_dir: Path | None = None,
    use_phonetic_roll: bool = True,
) -> dict:
    """Run all cross-layer phase audits on a single recording and return a structured report."""
    rec_dir = (data_dir or DATA) / slug
    epath = rec_dir / "expression.json"
    ppath = rec_dir / "performance.json"
    if not epath.is_file():
        raise FileNotFoundError(f"Missing {epath}")
    if not ppath.is_file():
        raise FileNotFoundError(f"Missing {ppath}")

    expr = json.loads(epath.read_text())
    perf = json.loads(ppath.read_text())
    phases = sorted(expr.get("phases") or [], key=lambda p: (float(p["start"]), float(p["end"])))
    duration = float(perf.get("duration") or (phases[-1]["end"] if phases else 1.0))
    n_sec = max(1, int(math.ceil(duration)))

    # 1. Pitch contour features (voiced_s, vel_c, taar_s, sw_gi_grid) + F0 Hz
    cfeat = extract_contour_features(perf, duration)
    voiced_s = np.asarray(cfeat["voiced_s"], dtype=np.float32)
    f0_hz = _per_sec_median_f0_hz(perf, n_sec)

    # 2. Optional Layer-1 phonetic roll features
    roll = _load_phonetic_roll_npz(rec_dir) if use_phonetic_roll else None
    pfeat = extract_phonetic_features(roll, cfeat["sw_gi_grid"], duration)
    has_roll = bool(int(pfeat["has_roll"]))

    # 3. Layer-2 utterance roll
    uroll_path = rec_dir / "work" / "utterance_roll.json"
    uroll = json.loads(uroll_path.read_text()) if uroll_path.is_file() else {}
    utts = uroll.get("utterances") or []
    clusters = {int(c["cluster"]): c for c in (uroll.get("clusters") or []) if "cluster" in c}

    # 4. Layer-3 bandish occurrences & sections
    bpath = rec_dir / "bandish.json"
    bandish = json.loads(bpath.read_text()) if bpath.is_file() else {}
    sections = bandish.get("sections") or []
    verified_occs: list[dict] = []
    tarana_ranges: list[tuple[float, float]] = []
    for sec in sections:
        if sec.get("kind") == "tarana":
            tarana_ranges.append((float(sec.get("start", 0.0)), float(sec.get("end", duration))))
            continue
        for o in sec.get("occurrences") or []:
            verified_occs.append(
                {
                    "start": float(o["start"]),
                    "end": float(o["end"]),
                    "sam": float(o.get("sam", o["end"])),
                    "score": float(o.get("score", 0.0)),
                    "part": str(o.get("part", "sthayi")),
                }
            )

    no_voice = _load_no_voice(rec_dir)
    no_voice_mask = np.zeros(n_sec, dtype=bool)
    for a, b in no_voice:
        no_voice_mask[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    tarana_mask = np.zeros(n_sec, dtype=bool)
    for a, b in tarana_ranges:
        tarana_mask[max(0, int(math.floor(a))) : min(n_sec, int(math.ceil(b)))] = True

    # Build per-second phase coverage map
    phase_idx_sec = np.full(n_sec, -1, dtype=np.int32)
    for pi, p in enumerate(phases):
        a = max(0, int(round(float(p["start"]))))
        b = min(n_sec, int(round(float(p["end"]))))
        phase_idx_sec[a:b] = pi

    findings: list[dict] = []

    def _add(kind: str, severity: str, start: float, end: float, summary: str, **metrics) -> None:
        findings.append(
            {
                "kind": kind,
                "severity": severity,
                "start": round(float(start), 2),
                "end": round(float(end), 2),
                "span": f"{_fmt_t(start)}-{_fmt_t(end)}",
                "summary": summary,
                "metrics": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items()},
            }
        )

    # --- Check 1: Unlabeled voiced gaps (sustained voiced singing >= 3.0 s with no phase) ---
    unlabeled_voiced = (phase_idx_sec < 0) & (voiced_s >= 0.40) & (~no_voice_mask)
    i = 0
    while i < n_sec:
        if not unlabeled_voiced[i]:
            i += 1
            continue
        j = i
        while j < n_sec and unlabeled_voiced[j]:
            j += 1
        # Bridge 1-second breath dip inside an unlabeled singing stretch
        while j + 1 < n_sec and (phase_idx_sec[j] < 0) and unlabeled_voiced[j + 1]:
            j += 1
            while j < n_sec and unlabeled_voiced[j]:
                j += 1
        dur_gap = float(j - i)
        mean_v = float(np.mean(voiced_s[i:j]))
        if dur_gap >= 3.0 and mean_v >= 0.45:
            sev = "error" if dur_gap >= 7.0 else "warn"
            _add(
                "unlabeled_voiced_gap",
                sev,
                float(i),
                float(j),
                f"{dur_gap:.0f}s voiced singing ({mean_v*100:.0f}% voiced) has no phase label",
                dur_s=dur_gap,
                voiced_frac=mean_v,
            )
        i = j

    # --- Check 2: Silent overhangs on phase edges (>= 2 s with voiced_s < 0.05) ---
    for p in phases:
        a = max(0, int(round(float(p["start"]))))
        b = min(n_sec, int(round(float(p["end"]))))
        if b - a < 2:
            continue
        lead = 0
        while a + lead < b and voiced_s[a + lead] < 0.05:
            lead += 1
        trail = 0
        while b - 1 - trail >= a + lead and voiced_s[b - 1 - trail] < 0.05:
            trail += 1
        if lead >= 2:
            _add(
                "silent_phase_overhang",
                "warn",
                float(a),
                float(a + lead),
                f"{p['type']} starts {lead}s early in silence",
                phase_type=p["type"],
                edge="leading",
                silent_s=float(lead),
            )
        if trail >= 2:
            _add(
                "silent_phase_overhang",
                "warn",
                float(b - trail),
                float(b),
                f"{p['type']} overhangs {trail}s into silence",
                phase_type=p["type"],
                edge="trailing",
                silent_s=float(trail),
            )

    # --- Check 3a: Verified Bandish occurrence not covered by `bandish` phase ---
    bandish_occs_checked = 0
    bandish_occs_covered = 0
    for occ in verified_occs:
        oa, ob = occ["start"], occ["end"]
        odur = ob - oa
        if odur < 2.8:
            continue
        bandish_occs_checked += 1
        ov_bandish = sum(
            _overlap(oa, ob, float(p["start"]), float(p["end"]))
            for p in phases
            if p["type"] == "bandish"
        )
        if ov_bandish >= min(2.0, 0.40 * odur):
            bandish_occs_covered += 1
        else:
            # Find what phase actually covers this occurrence
            cov = [
                (p["type"], _overlap(oa, ob, float(p["start"]), float(p["end"])))
                for p in phases
                if _overlap(oa, ob, float(p["start"]), float(p["end"])) >= 0.5
            ]
            cov.sort(key=lambda x: -x[1])
            actual = cov[0][0] if cov else "unlabeled"
            # Short clipped Mukhda touch right inside a Sargam/Taan run is informational;
            # missing Bandish inside Vistar/Taar/unlabeled is a real mismatch warning.
            sev = "info" if actual in ("sargam", "sargam_taan", "taan", "bol_taan", "gamak_taan") else "warn"
            _add(
                "bandish_phase_mismatch",
                sev,
                oa,
                ob,
                f"Verified {occ['part']} Mukhda ({odur:.1f}s, sc={occ['score']:.2f}) labeled '{actual}' instead of 'bandish'",
                actual_phase=actual,
                part=occ["part"],
                score=occ["score"],
                dur_s=odur,
            )

    # --- Check 3b: `bandish` phase backed by Layer-2 cluster with no curated bandish_match ---
    for p in phases:
        if p["type"] != "bandish":
            continue
        pa, pb = float(p["start"]), float(p["end"])
        has_verified = any(_overlap(pa, pb, o["start"], o["end"]) >= 1.0 for o in verified_occs)
        if has_verified:
            continue
        # Also check line_occurrences
        has_line = any(
            _overlap(pa, pb, float(lo["start"]), float(lo["end"])) >= 1.0
            for sec in sections
            for lo in (sec.get("line_occurrences") or [])
        )
        if has_line:
            continue
        ov_cls = sorted(
            {
                int(u["cluster"])
                for u in utts
                if u.get("cluster") is not None and _overlap(pa, pb, float(u["start"]), float(u["end"])) >= 1.0
            }
        )
        unmatched = [cid for cid in ov_cls if cid in clusters and not clusters[cid].get("bandish_match")]
        if unmatched:
            _add(
                "unmatched_bandish_cluster",
                "info",
                pa,
                pb,
                f"Bandish phase backed by Layer-2 repeating cluster(s) {unmatched} with no curated bandish.json match",
                clusters=unmatched,
                dur_s=pb - pa,
            )

    # --- Check 4 & 5 & 6: Phonetic/utterance cross-checks per phase ---
    for p in phases:
        ptype = p["type"]
        pa, pb = float(p["start"]), float(p["end"])
        a = max(0, int(round(pa)))
        b = min(n_sec, int(round(pb)))
        if b <= a:
            continue
        in_tarana = bool(np.any(tarana_mask[a:b]))
        dur = pb - pa

        # Layer-1 metrics over this phase (when phonetic_roll.npz is available)
        s_share = None
        ou = None
        sync = None
        blank_frac = None
        if has_roll:
            sp = float(np.sum(pfeat["sargam_pulses"][a:b]))
            op = float(np.sum(pfeat["other_pulses"][a:b]))
            tot = sp + op
            s_share = (sp / tot) if tot >= 1.0 else 0.0
            ou = float(np.mean(pfeat["ou_vowel_frac"][a:b]))
            em = float(np.sum(pfeat["exp_mass"][a:b]))
            nm = float(np.sum(pfeat["null_mass"][a:b]))
            sync = em / max(nm, 1e-4)
            blank_frac = float(1.0 - np.mean(pfeat["p_nb_mean"][a:b]))

        # Check 4: Sargam / Sargam Taan contradicting Bandish or Sargam phonetics
        if ptype in ("sargam", "sargam_taan") and not in_tarana:
            ov_mk = max(
                (_overlap(pa, pb, o["start"], o["end"]) for o in verified_occs if o["score"] >= 0.30),
                default=0.0,
            )
            if ov_mk >= 2.2:
                _add(
                    "sargam_bandish_contradiction",
                    "warn",
                    pa,
                    pb,
                    f"{ptype} overlaps verified Mukhda by {ov_mk:.1f}s",
                    phase_type=ptype,
                    mukhda_overlap_s=ov_mk,
                )
            elif has_roll and dur >= 4.0 and s_share is not None and s_share < 0.40 and ou is not None and ou >= 0.095:
                _add(
                    "sargam_bandish_contradiction",
                    "warn",
                    pa,
                    pb,
                    f"{ptype} has low Sargam consonant share ({s_share:.2f}) and high O/U vowels ({ou:.3f})",
                    phase_type=ptype,
                    s_share=s_share,
                    ou_vowel_frac=ou,
                    sync=sync,
                )

        # Check 5: Bol-Taan that looks like pitch-synchronized slurred Sargam Taan
        if ptype == "bol_taan" and not in_tarana and dur >= 3.5:
            ov_u = [u for u in utts if _overlap(pa, pb, float(u["start"]), float(u["end"])) >= 0.8]
            sarg_ov = sum(
                _overlap(pa, pb, float(u["start"]), float(u["end"]))
                for u in ov_u
                if u.get("mode") == "sargam"
            )
            if sarg_ov >= 0.50 * dur or (
                has_roll and sync is not None and ou is not None and sync >= 1.75 and ou <= 0.065 and (s_share or 0.0) >= 0.58
            ):
                _add(
                    "slurred_sargam_as_bol_taan",
                    "warn",
                    pa,
                    pb,
                    f"bol_taan shows pitch-synced Sargam evidence (L2 sargam={sarg_ov:.1f}s, sync={sync or 0:.2f})",
                    l2_sargam_s=sarg_ov,
                    sync=sync or 0.0,
                    ou_vowel_frac=ou or 0.0,
                )

        # Check 6: High-F0 (> 320 Hz) phonetic blind spot (Taar Sargam blanked by MMS_FA)
        if ptype in ("vistar", "taar") and has_roll and not in_tarana and dur >= 4.0:
            f_win = f0_hz[a:b]
            f_fin = f_win[np.isfinite(f_win)]
            med_f0 = float(np.median(f_fin)) if f_fin.size >= 2 else 0.0
            if med_f0 >= 320.0 and blank_frac is not None and blank_frac >= 0.90 and sync is not None and sync >= 1.65:
                _add(
                    "high_f0_phonetic_blindspot",
                    "info",
                    pa,
                    pb,
                    f"High-register {ptype} ({med_f0:.0f} Hz) has {blank_frac*100:.1f}% MMS_FA blanking yet pitch-synced posteriors (sync={sync:.2f})",
                    phase_type=ptype,
                    median_f0_hz=med_f0,
                    blank_frac=blank_frac,
                    sync=sync,
                )

    # --- Check 7: Structural stability (rapid 4-in-12s & sub-threshold stubs) + low confidence ---
    rapid_4_in_12s = 0
    for idx in range(len(phases) - 3):
        span_4 = float(phases[idx + 3]["start"]) - float(phases[idx]["start"])
        if span_4 <= 12.0:
            rapid_4_in_12s += 1
            _add(
                "rapid_phase_flicker",
                "warn",
                float(phases[idx]["start"]),
                float(phases[idx + 3]["end"]),
                f"4 phase transitions within {span_4:.1f}s ({' -> '.join(p['type'] for p in phases[idx:idx+4])})",
                span_s=span_4,
            )

    for p in phases:
        dur = float(p["end"]) - float(p["start"])
        if dur < 2.5:
            _add(
                "phase_stub",
                "error",
                float(p["start"]),
                float(p["end"]),
                f"Sub-threshold {p['type']} stub ({dur:.1f}s < 2.5s)",
                phase_type=p["type"],
                dur_s=dur,
            )

    uncertain_phases = sorted(
        [
            {
                "start": round(float(p["start"]), 2),
                "end": round(float(p["end"]), 2),
                "span": f"{_fmt_t(p['start'])}-{_fmt_t(p['end'])}",
                "type": p["type"],
                "conf": round(float(p.get("conf", 0.5)), 3),
                "dur_s": round(float(p["end"]) - float(p["start"]), 1),
            }
            for p in phases
            if float(p.get("conf", 1.0)) < 0.65
        ],
        key=lambda x: x["conf"],
    )

    # Summary metrics & composite health score (0..100)
    total_voiced = int(np.sum((voiced_s >= 0.40) & (~no_voice_mask)))
    covered_voiced = int(np.sum((voiced_s >= 0.40) & (~no_voice_mask) & (phase_idx_sec >= 0)))
    voiced_cov_pct = round(100.0 * covered_voiced / max(1, total_voiced), 1)
    bandish_agree_pct = (
        round(100.0 * bandish_occs_covered / bandish_occs_checked, 1)
        if bandish_occs_checked > 0
        else 100.0
    )

    counts_by_kind: dict[str, int] = {}
    n_err = 0
    n_warn = 0
    n_info = 0
    for f in findings:
        counts_by_kind[f["kind"]] = counts_by_kind.get(f["kind"], 0) + 1
        if f["severity"] == "error":
            n_err += 1
        elif f["severity"] == "warn":
            n_warn += 1
        else:
            n_info += 1

    # Health score penalizes errors heavily, warnings moderately, and low voiced coverage gently
    penalty = 12.0 * n_err + 2.5 * n_warn + max(0.0, 92.0 - voiced_cov_pct) * 0.6
    health_score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)

    sev_rank = {"error": 0, "warn": 1, "info": 2}
    top_review = sorted(findings, key=lambda f: (sev_rank.get(f["severity"], 3), f["start"]))[:8]

    return {
        "schema": "phase_audit_v1",
        "slug": slug,
        "duration": round(duration, 2),
        "has_phonetic_roll": has_roll,
        "has_utterance_roll": bool(utts),
        "summary": {
            "phase_count": len(phases),
            "voiced_coverage_pct": voiced_cov_pct,
            "bandish_checked": bandish_occs_checked,
            "bandish_agreement_pct": bandish_agree_pct,
            "rapid_4_in_12s": rapid_4_in_12s,
            "errors": n_err,
            "warnings": n_warn,
            "info": n_info,
            "low_conf_count": len(uncertain_phases),
            "health_score": health_score,
            "by_kind": counts_by_kind,
        },
        "top_review_spots": top_review,
        "findings": findings,
        "uncertain_phases": uncertain_phases[:10],
    }


# --------------------------------------------------------------------------- Golden audited invariants

# Audited musical ground-truth invariants verified by listening across the catalog.
# Each entry checks phase and/or bandish invariants that must never regress.
GOLDEN_PHASE_SPOTS: list[dict] = [
    {"slug": "todi-ashwini-bhide", "kind": "max_phase_count", "phase_types": ["sargam", "sargam_taan"], "max_count": 0, "note": "No false Sargams on Ashwini Bhide Todi"},
    {"slug": "malkauns-prabha-atre", "kind": "require_phase", "start": 30.0, "end": 40.0, "allow": ["bandish"], "forbid": ["sargam", "sargam_taan"], "note": "Prabha Atre 0:30-0:40 is Bandish, not Sargam"},
    {"slug": "yaman-madhav-umdekar", "kind": "require_phase", "start": 96.0, "end": 101.0, "allow": ["bandish"], "require_mukhda": True, "note": "Yaman opening Mukhda 1:36-1:41"},
    {"slug": "yaman-madhav-umdekar", "kind": "require_phase", "start": 1204.0, "end": 1228.0, "allow": ["sargam_taan"], "forbid": ["bol_taan"], "note": "Yaman slurred Sargam Taan 20:04-20:28"},
    {"slug": "yaman-madhav-umdekar", "kind": "forbid_mukhda", "start": 1668.0, "end": 1674.0, "note": "Yaman 27:48-27:54 is not Mukhda"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 439.0, "end": 445.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Vilambit Mukhda 7:19-7:25"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 503.0, "end": 507.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Vilambit Mukhda 8:23-8:27"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 801.0, "end": 806.0, "allow": ["bandish"], "require_mukhda": True, "require_part": "antara", "note": "Desh Vilambit Antara Sam 13:21-13:26"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "max_transitions", "start": 977.0, "end": 990.0, "max_phases": 2, "note": "Desh 16:17-16:30 calm (no 4-way flicker)"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1142.0, "end": 1148.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh ornamented Mukhda 19:02-19:08"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1503.0, "end": 1508.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh soft-legato Mukhda 25:03-25:08"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1623.0, "end": 1638.0, "allow": ["sargam_taan"], "note": "Desh carved Sargam Taan 27:03-27:18"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_empty", "start": 1708.0, "end": 1712.0, "note": "Desh 28:28-28:32 silent rest trimmed"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1719.0, "end": 1722.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh core melodic Mukhda 28:39-28:42"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1778.0, "end": 1785.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh cluster-verified Mukhda 29:38-29:45"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1798.0, "end": 1801.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Drut Mukhda 29:58-30:01"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1816.0, "end": 1822.0, "allow": ["bol_alap"], "forbid_mukhda": True, "note": "Desh Bol-Alap 30:16-30:22 (no false sthayi[1])"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1926.0, "end": 1945.0, "allow": ["sargam", "sargam_taan"], "note": "Desh continuous Sargam/Sargam Taan 32:06-32:25"},
    {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 2123.0, "end": 2126.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh accelerating Drut Mukhda 35:23-35:26"},
]


def check_golden_invariants(data_dir: Path | None = None) -> dict:
    """Verify every audited golden phase/bandish invariant across the catalog."""
    base = data_dir or DATA
    cache_e: dict[str, list[dict]] = {}
    cache_b: dict[str, list[dict]] = {}
    results: list[dict] = []

    def _get(slug: str) -> tuple[list[dict], list[dict]]:
        if slug not in cache_e:
            ep = base / slug / "expression.json"
            bp = base / slug / "bandish.json"
            cache_e[slug] = json.loads(ep.read_text()).get("phases", []) if ep.is_file() else []
            occs: list[dict] = []
            if bp.is_file():
                for s in json.loads(bp.read_text()).get("sections", []):
                    occs.extend(s.get("occurrences", []))
            cache_b[slug] = occs
        return cache_e[slug], cache_b[slug]

    for spec in GOLDEN_PHASE_SPOTS:
        slug = spec["slug"]
        if not (base / slug / "expression.json").is_file():
            continue
        phases, occs = _get(slug)
        kind = spec["kind"]
        ok = True
        detail = ""

        if kind == "max_phase_count":
            cnt = sum(1 for p in phases if p["type"] in spec["phase_types"])
            ok = cnt <= spec["max_count"]
            detail = f"count={cnt} (max {spec['max_count']})"
        elif kind == "require_empty":
            a, b = spec["start"], spec["end"]
            ov = [p["type"] for p in phases if _overlap(a, b, float(p["start"]), float(p["end"])) >= 1.0]
            ok = len(ov) == 0
            detail = f"overlapping={ov}"
        elif kind == "max_transitions":
            a, b = spec["start"], spec["end"]
            ov = [p["type"] for p in phases if _overlap(a, b, float(p["start"]), float(p["end"])) >= 0.5]
            ok = len(ov) <= spec["max_phases"]
            detail = f"phases={ov} (max {spec['max_phases']})"
        elif kind == "forbid_mukhda":
            a, b = spec["start"], spec["end"]
            ov = [o for o in occs if _overlap(a, b, float(o["start"]), float(o["end"])) >= 0.5]
            ok = len(ov) == 0
            detail = f"mukhda_hits={len(ov)}"
        elif kind == "require_phase":
            a, b = spec["start"], spec["end"]
            ov_p = [p for p in phases if _overlap(a, b, float(p["start"]), float(p["end"])) >= 1.0]
            types = [p["type"] for p in ov_p]
            has_allow = any(t in spec["allow"] for t in types)
            has_forbid = any(t in spec.get("forbid", []) for t in types)
            ok = has_allow and not has_forbid
            ov_o = [o for o in occs if _overlap(a, b, float(o["start"]), float(o["end"])) >= 0.5]
            if spec.get("require_mukhda"):
                ok = ok and len(ov_o) > 0
            if spec.get("forbid_mukhda"):
                ok = ok and len(ov_o) == 0
            if spec.get("require_part"):
                ok = ok and any(o.get("part", "sthayi") == spec["require_part"] for o in ov_o)
            detail = f"phases={types}, mukhda={len(ov_o)}"

        results.append({"slug": slug, "note": spec["note"], "pass": ok, "detail": detail})

    passed = sum(1 for r in results if r["pass"])
    return {
        "pass": passed == len(results),
        "passed": passed,
        "total": len(results),
        "failures": [r for r in results if not r["pass"]],
        "checks": results,
    }


def _print_report(rep: dict) -> None:
    s = rep["summary"]
    print(
        f"{rep['slug']:32s}  health={s['health_score']:5.1f}  "
        f"phases={s['phase_count']:3d}  cov={s['voiced_coverage_pct']:5.1f}%  "
        f"bandish={s['bandish_agreement_pct']:5.1f}%  "
        f"err={s['errors']} warn={s['warnings']} info={s['info']} low_c={s['low_conf_count']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-layer automated Phase Identification auditor.")
    ap.add_argument("slug", nargs="?", help="Recording slug under data/")
    ap.add_argument("--all", action="store_true", help="Audit all recordings with expression.json")
    ap.add_argument("--write", action="store_true", help="Write work/phase_audit.json for each audited recording")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    ap.add_argument("--write-json", type=Path, help="Write full audit JSON report to path")
    ap.add_argument("--no-phonetic-roll", action="store_true", help="Skip Layer-1 phonetic_roll.npz checks")
    ap.add_argument("--check-golden", action="store_true", help="Verify audited golden phase/bandish invariants")
    args = ap.parse_args()

    if args.check_golden:
        g = check_golden_invariants()
        if args.as_json:
            print(json.dumps(g, indent=2))
        else:
            print(f"Golden phase/bandish invariants: {g['passed']}/{g['total']} passed")
            for f in g["failures"]:
                print(f"  FAIL [{f['slug']}] {f['note']} -> {f['detail']}")
        raise SystemExit(0 if g["pass"] else 1)

    if args.all:
        slugs = sorted(p.name for p in DATA.iterdir() if p.is_dir() and (p / "expression.json").is_file())
    elif args.slug:
        slugs = [args.slug]
    else:
        ap.error("Specify a recording slug, --all, or --check-golden")

    reports = []
    for sl in slugs:
        rep = audit_phases(sl, use_phonetic_roll=not args.no_phonetic_roll)
        reports.append(rep)
        if args.write:
            out_p = DATA / sl / "work" / "phase_audit.json"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2))

    payload = reports[0] if len(reports) == 1 else {"recordings": reports}
    if args.write_json:
        args.write_json.write_text(json.dumps(payload, indent=2))

    if args.as_json:
        print(json.dumps(payload, indent=2))
        return

    for rep in reports:
        _print_report(rep)
        if len(reports) == 1:
            if rep["top_review_spots"]:
                print("\nTop review spots:")
                for f in rep["top_review_spots"]:
                    print(f"  [{f['severity'].upper():4s}] {f['span']:15s} {f['kind']:28s} — {f['summary']}")
            if rep["uncertain_phases"]:
                print("\nLowest-confidence phases (< 0.65):")
                for u in rep["uncertain_phases"][:5]:
                    print(f"  {u['span']:15s} {u['type']:14s} conf={u['conf']:.3f} ({u['dur_s']:.1f}s)")


if __name__ == "__main__":
    main()
