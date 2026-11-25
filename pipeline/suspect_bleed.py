#!/usr/bin/env python3
"""Prototype (#2): find suspected sarangi / spoken-announcer stretches in vocals.wav.

Self-enrolls the recording's own dominant singer timbre (MFCC + delta + spectral
flatness + ZCR) from loud active frames, then scores every voiced 1.5 s window
by standardized distance to that singer's centroid.

Non-destructive: prints high-distance candidate spans for review (and evaluates
against corrections.json / feedback.json if present) rather than auto-deleting,
because bowed strings (sarangi) still overlap partially with soft singing under
loud accompaniment.

    .venv/bin/python -m pipeline.suspect_bleed [slug ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .run import DATA


def extract_features(vocals_wav: Path) -> tuple[np.ndarray, np.ndarray, float]:
    y, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="kaiser_fast")
        sr = 16000
    hop = 320  # 20 ms
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop)
    dmfcc = librosa.feature.delta(mfcc)
    flat = librosa.feature.spectral_flatness(y=y, hop_length=hop)
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    db = 20.0 * np.log10(rms + 1e-9)
    p95 = float(np.percentile(db, 95))
    feats = np.vstack([mfcc[1:], dmfcc[1:], flat * 10.0, zcr * 10.0])  # (40, T)
    return feats, db - p95, hop / sr


def detect_suspects(
    vocals_wav: Path,
    threshold: float = 6.5,
    win_s: float = 1.5,
    hop_s: float = 0.5,
    min_dur: float = 1.5,
) -> list[dict]:
    feats, rel_db, step = extract_features(vocals_wav)
    active = rel_db > -15.0
    if active.sum() < 100:
        return []
    X = feats[:, active].T
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    dist = np.linalg.norm((X - mu) / sd, axis=1)
    # Trim the farthest 25% so sarangi/announcer frames do not pull the singer centroid.
    keep = dist < np.percentile(dist, 75)
    mu = X[keep].mean(axis=0)
    sd = X[keep].std(axis=0) + 1e-6

    n_frames = feats.shape[1]
    win_f = max(1, int(round(win_s / step)))
    hop_f = max(1, int(round(hop_s / step)))
    flagged: list[tuple[float, float, float]] = []
    for i0 in range(0, n_frames - win_f + 1, hop_f):
        i1 = i0 + win_f
        mask = rel_db[i0:i1] > -30.0
        if mask.sum() < win_f // 3:
            continue
        sub = (feats[:, i0:i1][:, mask].T - mu) / sd
        score = float(np.linalg.norm(sub.mean(axis=0)))
        if score >= threshold:
            flagged.append((i0 * step, i1 * step, score))

    # Merge overlapping flagged windows into contiguous candidate spans.
    merged: list[dict] = []
    for a, b, sc in flagged:
        if merged and a <= merged[-1]["end"] + 0.5:
            merged[-1]["end"] = round(max(merged[-1]["end"], b), 2)
            merged[-1]["peak_dist"] = round(max(merged[-1]["peak_dist"], sc), 2)
        else:
            merged.append({"start": round(a, 2), "end": round(b, 2), "peak_dist": round(sc, 2)})
    return [m for m in merged if m["end"] - m["start"] >= min_dur]


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("slugs", nargs="*")
    p.add_argument("--threshold", type=float, default=6.5, help="Singer-centroid distance threshold (default 6.5)")
    args = p.parse_args()
    slugs = args.slugs or sorted(d.name for d in DATA.iterdir() if (d / "work" / "vocals.wav").exists())
    for slug in slugs:
        d = DATA / slug
        wav = d / "work" / "vocals.wav"
        if not wav.exists():
            continue
        corr = json.loads((d / "corrections.json").read_text()) if (d / "corrections.json").exists() else {}
        nv = [(c["start"], c["end"]) for c in corr.get("no_voice", [])]
        suspects = detect_suspects(wav, threshold=args.threshold)
        novel = [s for s in suspects if not any(min(s["end"], y) - max(s["start"], x) > 0.5 for x, y in nv)]
        known_hits = len(suspects) - len(novel)
        print(f"\n=== {slug}: {len(suspects)} suspect spans (threshold={args.threshold}; {known_hits} match corrections.json, {len(novel)} new)")
        for s in novel[:12]:
            print(f"  {_fmt(s['start'])}–{_fmt(s['end'])}  ({s['end']-s['start']:.1f}s, dist={s['peak_dist']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
