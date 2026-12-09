"""Bleed rejection eval with explicit soft-singing recall guardrails.

Evaluates any automated frame-level bleed filter against:
  1. Primary hill-climbing metrics (higher is better):
     - no_voice_frame_rejection: fraction of f0.vad.csv frames inside curated
       corrections.json `no_voice` spans that are rejected automatically.
     - no_voice_span_pass_rate: fraction of `no_voice` spans whose remaining
       post-filter coverage is <= 15% (matching pipeline/report.py's pass rule).
  2. Hard recall guardrails (prevent dropping real/soft singing):
     - overall_singing_recall >= 0.985 on verified non-no_voice notes
     - soft_singing_recall    >= 0.950 on the quietest vocal band (rel_db in [-28, -12] dB)
     - confirmed_singing_recall >= 0.970 on listener-confirmed singing feedback spans

All loudness/feature diagnostics are cached per recording in `.local/eval_cache/`
keyed by vocals.wav size + mtime so hill-climbing runs take seconds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from pipeline import corrections
from pipeline.report import feedback_checks
from pipeline.suspect_bleed import filter_bleed_frames
from pipeline.transcribe import Frame, load_frames
from pipeline.vad_filter import HOP_S, _voice_levels

from .config import DATA, ROOT, active_slugs, split_of

CACHE_DIR = ROOT / ".local" / "eval_cache"

# Hard guardrails: any automated bleed filter must stay above these floors.
MIN_OVERALL_RECALL = 0.985
MIN_SOFT_RECALL = 0.950
MIN_CONFIRMED_RECALL = 0.970

SOFT_DB_LO = -28.0
SOFT_DB_HI = -12.0


def load_or_cache_rel_db(slug: str, vocals_wav: Path) -> tuple[np.ndarray, float]:
    """Load per-10ms vocal stem relative loudness (dB), cached in .local/eval_cache/."""
    stat = vocals_wav.stat()
    cpath = CACHE_DIR / f"{slug}_voc_reldb.npz"
    if cpath.is_file():
        try:
            z = np.load(cpath)
            if int(z["size"]) == stat.st_size and abs(float(z["mtime"]) - stat.st_mtime) < 1.0:
                return z["rel_db"], float(z["ref_db"])
        except Exception:
            pass
    rel_db, ref_db = _voice_levels(vocals_wav)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cpath, size=np.int64(stat.st_size), mtime=np.float64(stat.st_mtime), rel_db=rel_db, ref_db=np.float64(ref_db))
    return rel_db, ref_db


def _in_spans(ts: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(ts), dtype=bool)
    for a, b in spans:
        mask |= (ts >= a) & (ts < b)
    return mask


def eval_bleed_recording(
    slug: str,
    *,
    data_dir: Path = DATA,
    filter_fn: Callable[[str, Path, list[Frame]], list[Frame]] | None = None,
) -> dict | None:
    """Evaluate automated bleed rejection + soft-singing recall on one recording.

    If `filter_fn` is None, uses `pipeline.suspect_bleed.filter_bleed_frames` if
    available, else evaluates the unpatched `f0.vad.csv` baseline (0% extra rejection).
    """
    d = data_dir / slug
    vad_path = d / "work" / "f0.vad.csv"
    voc_path = d / "work" / "vocals.wav"
    perf_path = d / "performance.json"
    if not (vad_path.is_file() and voc_path.is_file() and perf_path.is_file()):
        return None

    frames = load_frames(vad_path)
    if not frames:
        return None
    perf = json.loads(perf_path.read_text())
    corr = corrections.load(d)
    fb_path = d / "feedback.json"
    fb = json.loads(fb_path.read_text()) if fb_path.is_file() else []

    nv_spans = [(float(c["start"]), float(c["end"])) for c in corr.get("no_voice", [])]
    checks = feedback_checks(perf, fb, corr) if fb else []
    confirmed_spans = [
        (float(c["start"]), float(c["end"]))
        for c in checks
        if c["check"] in ("singing → covered", "pitched singing → notes", "listener: sounds right")
    ]
    # Verified singing notes from current performance.json (already excludes no_voice & flagged notes)
    sing_spans = [(float(n["t"]), float(n["t"]) + float(n["dur"])) for n in (perf.get("notes") or [])]

    if filter_fn is not None:
        kept_frames = filter_fn(slug, d, frames)
    else:
        acc_path = d / "work" / "no_vocals.wav"
        kept_frames, _ = filter_bleed_frames(
            frames,
            voc_path,
            acc_path if acc_path.is_file() else None,
            cache_path=CACHE_DIR / f"{slug}_bleed_prod.npz",
        )

    orig_ts = np.array([f.t for f in frames], dtype=np.float64)
    kept_set = {round(f.t, 4) for f in kept_frames}
    kept_mask = np.array([round(f.t, 4) in kept_set for f in frames], dtype=bool)

    rel_db, _ = load_or_cache_rel_db(slug, voc_path)
    fi = np.clip(np.rint(orig_ts / HOP_S).astype(int), 0, len(rel_db) - 1)
    frame_db = rel_db[fi]

    in_nv = _in_spans(orig_ts, nv_spans)
    in_sing = _in_spans(orig_ts, sing_spans) & ~in_nv
    in_soft = in_sing & (frame_db >= SOFT_DB_LO) & (frame_db <= SOFT_DB_HI)
    in_conf = _in_spans(orig_ts, confirmed_spans) & ~in_nv

    nv_total = int(in_nv.sum())
    nv_dropped = int((in_nv & ~kept_mask).sum())
    sing_total = int(in_sing.sum())
    sing_kept = int((in_sing & kept_mask).sum())
    soft_total = int(in_soft.sum())
    soft_kept = int((in_soft & kept_mask).sum())
    conf_total = int(in_conf.sum())
    conf_kept = int((in_conf & kept_mask).sum())

    # Span-level pass rate on no_voice spans (remaining frame coverage <= 15% of span duration)
    span_pass = 0
    for a, b in nv_spans:
        dur = max(1e-6, b - a)
        rem_frames = int(np.sum((orig_ts >= a) & (orig_ts < b) & kept_mask))
        cov = (rem_frames * HOP_S) / dur
        if cov <= 0.15:
            span_pass += 1

    return {
        "slug": slug,
        "split": split_of(slug),
        "nv_spans": len(nv_spans),
        "nv_spans_pass": span_pass,
        "nv_frames_total": nv_total,
        "nv_frames_dropped": nv_dropped,
        "nv_frame_rejection": round(nv_dropped / nv_total, 4) if nv_total else None,
        "sing_frames_total": sing_total,
        "sing_frames_kept": sing_kept,
        "overall_recall": round(sing_kept / sing_total, 4) if sing_total else None,
        "soft_frames_total": soft_total,
        "soft_frames_kept": soft_kept,
        "soft_recall": round(soft_kept / soft_total, 4) if soft_total else None,
        "conf_frames_total": conf_total,
        "conf_frames_kept": conf_kept,
        "confirmed_recall": round(conf_kept / conf_total, 4) if conf_total else None,
    }


def _aggregate_bleed(rows: list[dict]) -> dict:
    nv_sp = sum(r["nv_spans"] for r in rows)
    nv_sp_ok = sum(r["nv_spans_pass"] for r in rows)
    nv_tot = sum(r["nv_frames_total"] for r in rows)
    nv_drp = sum(r["nv_frames_dropped"] for r in rows)
    sg_tot = sum(r["sing_frames_total"] for r in rows)
    sg_kpt = sum(r["sing_frames_kept"] for r in rows)
    sf_tot = sum(r["soft_frames_total"] for r in rows)
    sf_kpt = sum(r["soft_frames_kept"] for r in rows)
    cf_tot = sum(r["conf_frames_total"] for r in rows)
    cf_kpt = sum(r["conf_frames_kept"] for r in rows)

    overall_rec = sg_kpt / sg_tot if sg_tot else None
    soft_rec = sf_kpt / sf_tot if sf_tot else None
    conf_rec = cf_kpt / cf_tot if cf_tot else None

    guardrails_ok = (
        (overall_rec is None or overall_rec >= MIN_OVERALL_RECALL)
        and (soft_rec is None or soft_rec >= MIN_SOFT_RECALL)
        and (conf_rec is None or conf_rec >= MIN_CONFIRMED_RECALL)
    )
    return {
        "recordings": len(rows),
        "nv_spans": nv_sp,
        "nv_spans_pass": nv_sp_ok,
        "nv_span_pass_rate": round(nv_sp_ok / nv_sp, 4) if nv_sp else None,
        "nv_frames_total": nv_tot,
        "nv_frames_dropped": nv_drp,
        "nv_frame_rejection": round(nv_drp / nv_tot, 4) if nv_tot else None,
        "overall_recall": round(overall_rec, 4) if overall_rec is not None else None,
        "soft_recall": round(soft_rec, 4) if soft_rec is not None else None,
        "confirmed_recall": round(conf_rec, 4) if conf_rec is not None else None,
        "guardrails_pass": guardrails_ok,
    }


def run_bleed_eval(
    slugs: list[str] | None = None,
    *,
    data_dir: Path = DATA,
    filter_fn: Callable[[str, Path, list[Frame]], list[Frame]] | None = None,
) -> dict:
    target = slugs or active_slugs(data_dir)
    rows: list[dict] = []
    for s in target:
        r = eval_bleed_recording(s, data_dir=data_dir, filter_fn=filter_fn)
        if r is not None:
            rows.append(r)

    splits = {
        "all": _aggregate_bleed(rows),
        "dev": _aggregate_bleed([r for r in rows if r["split"] == "dev"]),
        "holdout": _aggregate_bleed([r for r in rows if r["split"] == "holdout"]),
    }
    return {
        "suite": "bleed",
        "gate": False,
        "pass": splits["all"]["guardrails_pass"],
        "guardrail_floors": {
            "overall_recall": MIN_OVERALL_RECALL,
            "soft_recall": MIN_SOFT_RECALL,
            "confirmed_recall": MIN_CONFIRMED_RECALL,
        },
        "splits": splits,
        "recordings": rows,
    }
