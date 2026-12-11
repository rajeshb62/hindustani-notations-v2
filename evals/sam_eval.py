"""Sparse-seed Sam & Taal tracking eval against curated data/<slug>/sam.json.

For every recording with taal.json, sam.json, and work/no_vocals.wav:
1. Extracts (and caches in .local/eval_cache/) HPSS tabla features.
2. Seeds each section with only the first `seeds_per_section` ground-truth Sams
   (default: 2), runs `pipeline.track_sam.track_section` + `pipeline.refine_sam.refine_section`
   in-memory (never modifies disk).
3. Evaluates predicted Sams against the remaining (non-seed) curated Sams:
   - phase lock recall/precision/F1 at 100 ms
   - exact stroke-onset rate at 30 ms
   - median & p95 timing error (ms)
   - cycle count delta
"""

from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

import numpy as np

from pipeline.find_mukhda import build_pitch_grid
from pipeline.refine_sam import _Tabla, refine_section
from pipeline.track_sam import extract_tabla_features, track_section

from .config import DATA, ROOT, active_slugs, split_of

CACHE_DIR = ROOT / ".local" / "eval_cache"


def _load_or_extract_feats(slug: str, wav: Path, use_cache: bool = True) -> dict:
    stat = wav.stat()
    cache_file = CACHE_DIR / f"{slug}_tabla_feats.npz"
    if use_cache and cache_file.is_file():
        try:
            z = np.load(cache_file)
            if (
                int(z["wav_size"]) == stat.st_size
                and abs(float(z["wav_mtime"]) - stat.st_mtime) < 1.0
            ):
                return {
                    "fps": float(z["fps"]),
                    "dur": float(z["dur"]),
                    "bayan_f": z["bayan_f"],
                    "dayan_f": z["dayan_f"],
                    "bayan_z": z["bayan_z"],
                    "dha": z["dha"],
                    "perc_e": z["perc_e"],
                    "comb": z["comb"],
                    "wav_path": str(wav),
                }
        except Exception:
            pass

    feats = extract_tabla_features(wav)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_file,
            wav_size=np.int64(stat.st_size),
            wav_mtime=np.float64(stat.st_mtime),
            fps=np.float64(feats["fps"]),
            dur=np.float64(feats["dur"]),
            bayan_f=feats["bayan_f"],
            dayan_f=feats["dayan_f"],
            bayan_z=feats["bayan_z"],
            dha=feats["dha"],
            perc_e=feats["perc_e"],
            comb=feats["comb"],
        )
    return feats


def score_sam_predictions(
    gt_times: list[float],
    pred_times: list[float],
    seed_times: list[float],
    *,
    tol_lock_s: float = 0.10,
    tol_onset_s: float = 0.03,
    seed_excl_s: float = 0.15,
) -> dict:
    """One-to-one nearest matching of predicted Sams against non-seed ground-truth Sams."""
    eval_gt = [g for g in gt_times if all(abs(g - s) > seed_excl_s for s in seed_times)]
    eval_pred = [p for p in pred_times if all(abs(p - s) > seed_excl_s for s in seed_times)]

    used_pred: set[int] = set()
    lock_errs_ms: list[float] = []
    onset_hits = 0
    matched_lock = 0

    for g in eval_gt:
        best_i = None
        best_d = math.inf
        for i, p in enumerate(eval_pred):
            if i in used_pred:
                continue
            d = abs(p - g)
            if d < best_d:
                best_d = d
                best_i = i
        if best_i is not None and best_d <= tol_lock_s:
            used_pred.add(best_i)
            matched_lock += 1
            err_ms = best_d * 1000.0
            lock_errs_ms.append(err_ms)
            if best_d <= tol_onset_s:
                onset_hits += 1

    n_gt = len(eval_gt)
    n_pred = len(eval_pred)
    recall = matched_lock / n_gt if n_gt else None
    precision = matched_lock / n_pred if n_pred else None
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if n_gt else None)
    )
    p95 = float(np.percentile(lock_errs_ms, 95)) if lock_errs_ms else None
    return {
        "eval_gt": n_gt,
        "eval_pred": n_pred,
        "matched_100ms": matched_lock,
        "matched_30ms": onset_hits,
        "recall_100ms": round(recall, 4) if recall is not None else None,
        "precision_100ms": round(precision, 4) if precision is not None else None,
        "f1_100ms": round(f1, 4) if f1 is not None else None,
        "onset_rate_30ms": round(onset_hits / n_gt, 4) if n_gt else None,
        "median_err_ms": round(st.median(lock_errs_ms), 1) if lock_errs_ms else None,
        "p95_err_ms": round(p95, 1) if p95 is not None else None,
        "count_delta": n_pred - n_gt,
        "_errs_ms": lock_errs_ms,
    }


def eval_sam_recording(
    slug: str,
    *,
    data_dir: Path = DATA,
    seeds_per_section: int = 2,
    refine: bool = True,
    use_cache: bool = True,
) -> dict | None:
    d = data_dir / slug
    taal_path = d / "taal.json"
    sam_path = d / "sam.json"
    wav_path = d / "work" / "no_vocals.wav"
    if not (taal_path.is_file() and sam_path.is_file() and wav_path.is_file()):
        return None

    taal_cfg = json.loads(taal_path.read_text())
    gt_obj = json.loads(sam_path.read_text())
    gt_sams = [float(s["t"]) for s in (gt_obj.get("sams") or [])]
    if not gt_sams:
        return None

    feats = _load_or_extract_feats(slug, wav_path, use_cache=use_cache)
    tabla = _Tabla(wav_path) if refine else None
    perf_path = d / "performance.json"
    pitch_grid = (
        build_pitch_grid(json.loads(perf_path.read_text()), dt=0.1)
        if perf_path.is_file()
        else None
    )

    all_preds: list[float] = []
    all_seeds: list[float] = []
    sec_rows: list[dict] = []

    for sec in taal_cfg.get("sections", []):
        s0 = float(sec["start"])
        s1 = float(sec["end"]) if sec.get("end") is not None else float(feats["dur"])
        sec_gt = [t for t in gt_sams if s0 - 1.0 <= t <= s1 + 1.0]
        seeds = sec_gt[:seeds_per_section] if seeds_per_section > 0 else []
        found = track_section(feats, sec, seeds, pitch_grid=pitch_grid)
        if refine and tabla is not None and found:
            found = refine_section(tabla, found)
        sec_pred = [float(s["t"]) for s in found]
        all_preds.extend(sec_pred)
        all_seeds.extend(seeds)
        sc = score_sam_predictions(sec_gt, sec_pred, seeds)
        sc.pop("_errs_ms", None)
        sec_rows.append({"taal": sec.get("taal"), "laya": sec.get("laya"), **sc})

    overall = score_sam_predictions(gt_sams, sorted(all_preds), all_seeds)
    errs_ms = overall.pop("_errs_ms")
    return {
        "slug": slug,
        "split": split_of(slug),
        "gt_total": len(gt_sams),
        "seeds_used": len(all_seeds),
        "metrics": overall,
        "sections": sec_rows,
        "_errs_ms": errs_ms,
    }


def _aggregate_sam(rows: list[dict]) -> dict:
    gt = sum(r["metrics"]["eval_gt"] for r in rows)
    pred = sum(r["metrics"]["eval_pred"] for r in rows)
    m100 = sum(r["metrics"]["matched_100ms"] for r in rows)
    m30 = sum(r["metrics"]["matched_30ms"] for r in rows)
    errs = [e for r in rows for e in r.get("_errs_ms", [])]
    rec = m100 / gt if gt else None
    prec = m100 / pred if pred else None
    f1 = (
        (2 * prec * rec) / (prec + rec)
        if prec is not None and rec is not None and (prec + rec) > 0
        else None
    )
    return {
        "recordings": len(rows),
        "eval_gt": gt,
        "eval_pred": pred,
        "recall_100ms": round(rec, 4) if rec is not None else None,
        "precision_100ms": round(prec, 4) if prec is not None else None,
        "f1_100ms": round(f1, 4) if f1 is not None else None,
        "onset_rate_30ms": round(m30 / gt, 4) if gt else None,
        "median_err_ms": round(st.median(errs), 1) if errs else None,
        "p95_err_ms": round(float(np.percentile(errs, 95)), 1) if errs else None,
    }


def run_sam_eval(
    slugs: list[str] | None = None,
    *,
    data_dir: Path = DATA,
    seeds_per_section: int = 2,
    refine: bool = True,
    use_cache: bool = True,
) -> dict:
    target = slugs or active_slugs(data_dir)
    rows: list[dict] = []
    for s in target:
        r = eval_sam_recording(
            s,
            data_dir=data_dir,
            seeds_per_section=seeds_per_section,
            refine=refine,
            use_cache=use_cache,
        )
        if r is not None:
            rows.append(r)

    splits = {
        "all": _aggregate_sam(rows),
        "dev": _aggregate_sam([r for r in rows if r["split"] == "dev"]),
        "holdout": _aggregate_sam([r for r in rows if r["split"] == "holdout"]),
    }
    clean_rows = [{k: v for k, v in r.items() if k != "_errs_ms"} for r in rows]
    return {
        "suite": "sam",
        "gate": False,
        "pass": True,
        "seeds_per_section": seeds_per_section,
        "refine": refine,
        "splits": splits,
        "recordings": clean_rows,
    }
