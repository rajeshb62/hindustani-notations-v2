"""Transcription accuracy evals: zero-corrections ablation, sargam agreement, fidelity & drift.

Evaluates both:
1. `current`: the published/checked-in performance.json (with curated corrections).
2. `zero_corrections`: in-memory rebuild from work/f0.vad.csv with NO manual
   corrections.json overrides (no `no_voice`, `drop_notes`, or `voice_in_accompaniment`),
   scored against the same ground-truth feedback oracle & sung-sargam labels.

Metrics are aggregated separately for `dev`, `holdout`, and `all` splits.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from pipeline import corrections
from pipeline.calibrate import calibrated_notes
from pipeline.report import feedback_checks, fidelity, out_of_raga, sa_drift_summary, sargam_check
from pipeline.suspect_bleed import filter_bleed_frames
from pipeline.swara import SWARA_CENTS
from pipeline.transcribe import (
    absorb_passing,
    absorb_wavers,
    build_contour,
    contour_range,
    error_spans,
    load_frames,
    prepare_frames,
)

from .config import DATA, active_slugs, split_of


def _note_to_dict(n) -> dict:
    d = {
        "t": round(n.t, 3),
        "dur": round(n.dur, 3),
        "hz": round(n.hz, 2),
        "conf": round(n.conf, 3),
        "cents_off": round(n.cents_off, 1),
        "swara": n.swara,
        "octave": n.octave,
        "label": n.label,
        "snap_quality": round(n.snap_quality, 3),
    }
    if n.glide is not None:
        d["glide"] = round(n.glide, 3)
    if n.onset:
        d["onset"] = True
    return d


def build_zero_corrections_perf(slug: str, data_dir: Path = DATA) -> dict | None:
    """Rebuild an in-memory performance dict from work/f0.vad.csv with zero manual corrections."""
    d = data_dir / slug
    perf_path = d / "performance.json"
    vad_path = d / "work" / "f0.vad.csv"
    if not perf_path.is_file() or not vad_path.is_file():
        return None

    orig = json.loads(perf_path.read_text())
    sa_meta = orig.get("sa_estimate") or {"sa_source": orig.get("sa_source")}
    base_sa = float(sa_meta.get("sa_hz") or orig["sa_hz"])

    raw_frames = load_frames(vad_path)
    voc_path = d / "work" / "vocals.wav"
    acc_path = d / "work" / "no_vocals.wav"
    if voc_path.is_file():
        raw_frames, _ = filter_bleed_frames(
            raw_frames,
            voc_path,
            acc_path if acc_path.is_file() else None,
            cache_path=data_dir.parent / ".local" / "eval_cache" / f"{slug}_bleed_prod.npz",
        )
    frames = prepare_frames(raw_frames, base_sa)
    notes, sa_hz, calibration = calibrated_notes(frames, base_sa)
    raga = orig.get("raga")
    raga_sections = orig.get("ragas")
    notes = absorb_passing(
        absorb_wavers(notes, raga, raga_sections=raga_sections),
        raga,
        raga_sections=raga_sections,
    )
    sa_curve = (calibration or {}).get("sa_curve")
    live_notes = [_note_to_dict(n) for n in notes if n.flag is None]
    contour = build_contour(
        frames,
        sa_hz,
        contour_range(notes, sa_hz),
        error_spans(notes, sa_hz),
        sa_curve=sa_curve,
    )
    return {
        "title": orig.get("title", slug),
        "sa_hz": round(sa_hz, 3),
        "raga": raga,
        "ragas": raga_sections,
        "swara_positions": (calibration or {}).get("positions") or SWARA_CENTS,
        "calibration": calibration,
        "sa_curve": sa_curve,
        "notes": live_notes,
        "contour": contour,
    }


def _summarize_feedback(checks: list[dict]) -> dict:
    judged = [c for c in checks if c["pass"] is not None]
    passed = [c for c in judged if c["pass"]]
    failed = [
        {"start": c["start"], "end": c["end"], "check": c["check"], "measured": c["measured"]}
        for c in judged
        if not c["pass"]
    ]
    return {
        "pass": len(passed),
        "judged": len(judged),
        "total": len(checks),
        "rate": round(len(passed) / len(judged), 4) if judged else None,
        "failures": failed,
    }


def _summarize_sargam(items: list[dict]) -> dict | None:
    if not items:
        return None
    matched = sum(x["matched"] for x in items)
    agree = sum(x["agree"] for x in items)
    syllables = sum(x["syllables"] for x in items)
    return {
        "agree": agree,
        "matched": matched,
        "syllables": syllables,
        "rate": round(agree / matched, 4) if matched else None,
    }


def eval_recording(slug: str, data_dir: Path = DATA, include_zero_corr: bool = True) -> dict:
    d = data_dir / slug
    perf = json.loads((d / "performance.json").read_text())
    fb_path = d / "feedback.json"
    fb = json.loads(fb_path.read_text()) if fb_path.is_file() else []
    corr = corrections.load(d)
    vad = d / "work" / "f0.vad.csv"
    pitched = [f.t for f in load_frames(vad)] if vad.is_file() else None
    sargam_path = d / "sargam_labels.json"
    sargam_labels = json.loads(sargam_path.read_text()) if sargam_path.is_file() else []

    cur_fb = _summarize_feedback(feedback_checks(perf, fb, corr, pitched)) if fb else None
    cur_sargam = (
        _summarize_sargam(sargam_check(perf, vad, sargam_labels))
        if sargam_labels and vad.is_file()
        else None
    )
    cur_fid = fidelity(perf)
    cur_drift = sa_drift_summary(perf)
    cur_oor = out_of_raga(perf)

    row: dict = {
        "slug": slug,
        "split": split_of(slug),
        "current": {
            "notes": len(perf.get("notes") or []),
            "feedback": cur_fb,
            "sargam": cur_sargam,
            "fidelity_med_cents": cur_fid["med_abs_cents"] if cur_fid else None,
            "fidelity_within_25c": cur_fid["within_25c"] if cur_fid else None,
            "fidelity_within_50c": cur_fid["within_50c"] if cur_fid else None,
            "sa_drift_residual_cents": cur_drift["residual_span_cents"],
            "out_of_raga_held": len(cur_oor) if cur_oor is not None else None,
        },
    }

    if include_zero_corr and vad.is_file():
        zc_perf = build_zero_corrections_perf(slug, data_dir)
        if zc_perf is not None:
            # Score unpatched pipeline against the same ground-truth oracle (`corr` defines no_voice/drop targets).
            zc_fb = _summarize_feedback(feedback_checks(zc_perf, fb, corr, pitched)) if fb else None
            zc_sargam = (
                _summarize_sargam(sargam_check(zc_perf, vad, sargam_labels))
                if sargam_labels
                else None
            )
            zc_fid = fidelity(zc_perf)
            zc_drift = sa_drift_summary(zc_perf)
            zc_oor = out_of_raga(zc_perf)
            row["zero_corrections"] = {
                "notes": len(zc_perf["notes"]),
                "feedback": zc_fb,
                "sargam": zc_sargam,
                "fidelity_med_cents": zc_fid["med_abs_cents"] if zc_fid else None,
                "fidelity_within_25c": zc_fid["within_25c"] if zc_fid else None,
                "fidelity_within_50c": zc_fid["within_50c"] if zc_fid else None,
                "sa_drift_residual_cents": zc_drift["residual_span_cents"],
                "out_of_raga_held": len(zc_oor) if zc_oor is not None else None,
            }

    return row


def aggregate_split(rows: list[dict], key: str) -> dict:
    """Aggregate accuracy metrics across a subset of recordings for `current` or `zero_corrections`."""
    sub = [r[key] for r in rows if r.get(key)]
    fb_pass = sum(x["feedback"]["pass"] for x in sub if x.get("feedback"))
    fb_judged = sum(x["feedback"]["judged"] for x in sub if x.get("feedback"))
    sg_agree = sum(x["sargam"]["agree"] for x in sub if x.get("sargam"))
    sg_matched = sum(x["sargam"]["matched"] for x in sub if x.get("sargam"))
    med_c = [x["fidelity_med_cents"] for x in sub if x.get("fidelity_med_cents") is not None]
    w25 = [x["fidelity_within_25c"] for x in sub if x.get("fidelity_within_25c") is not None]
    w50 = [x["fidelity_within_50c"] for x in sub if x.get("fidelity_within_50c") is not None]
    drifts = [x["sa_drift_residual_cents"] for x in sub if x.get("sa_drift_residual_cents") is not None]
    oor = [x["out_of_raga_held"] for x in sub if x.get("out_of_raga_held") is not None]
    return {
        "recordings": len(sub),
        "feedback_pass": fb_pass,
        "feedback_judged": fb_judged,
        "feedback_rate": round(fb_pass / fb_judged, 4) if fb_judged else None,
        "sargam_agree": sg_agree,
        "sargam_matched": sg_matched,
        "sargam_rate": round(sg_agree / sg_matched, 4) if sg_matched else None,
        "fidelity_med_cents_mean": round(st.mean(med_c), 2) if med_c else None,
        "fidelity_within_25c_mean": round(st.mean(w25), 4) if w25 else None,
        "fidelity_within_50c_mean": round(st.mean(w50), 4) if w50 else None,
        "sa_drift_residual_max_cents": round(max(drifts), 2) if drifts else None,
        "out_of_raga_held_total": sum(oor) if oor else None,
    }


def run_accuracy_eval(
    slugs: list[str] | None = None,
    data_dir: Path = DATA,
    include_zero_corr: bool = True,
) -> dict:
    target = slugs or active_slugs(data_dir)
    rows = [eval_recording(s, data_dir=data_dir, include_zero_corr=include_zero_corr) for s in target]

    splits: dict[str, dict] = {}
    for name, subset in (
        ("all", rows),
        ("dev", [r for r in rows if r["split"] == "dev"]),
        ("holdout", [r for r in rows if r["split"] == "holdout"]),
    ):
        splits[name] = {
            "current": aggregate_split(subset, "current"),
            "zero_corrections": aggregate_split(subset, "zero_corrections") if include_zero_corr else None,
        }

    return {
        "suite": "accuracy",
        "gate": False,
        "pass": True,
        "splits": splits,
        "recordings": rows,
    }
