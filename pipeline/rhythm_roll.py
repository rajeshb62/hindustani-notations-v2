#!/usr/bin/env python3
"""Build and cache a persistent tabla rhythm roll (data/<slug>/work/rhythm_roll.npz).

The rhythm roll is the rhythmic counterpart to the pitch roll in performance.json:
computed once from work/no_vocals.wav and reused across Sam tracking, auditing,
and visual diagnostics in milliseconds.

Stored arrays:
  Metadata:
    wav_mtime, wav_size, dur, fps (100.0 Hz continuous tracks), env_fs (1000.0 Hz strokes)
  Continuous 100 Hz tracks (length N):
    bayan_env       50-200 Hz normalized RMS envelope (bass body / resonance)
    dayan_env       1500-8000 Hz normalized RMS envelope (crisp knock / attack)
    bayan_res       forward 240 ms bayan sustain above local floor (open Dha/Dhin vs dry Ta/Tin)
    bayan_flux      positive log-envelope attack flux of bayan
    dayan_flux      positive log-envelope attack flux of dayan
    bayan_z         locally z-scored log bayan energy (Khali vs Bhari vibhag contrast)
    dha_score       continuous resonant Dha prominence curve
    perc_energy     total bandpass percussive activity (detects alap / silence / applause)
    stroke_density  1.5 s rolling stroke rate (exposes Tirakita buildup vs open post-Sam space)
  Discrete 1 ms-accurate stroke roll (length M, parallel arrays):
    stroke_t        exact 1 ms knock onset timestamp (s)
    stroke_dha      resonant Dha score at this stroke
    stroke_dayan    peak dayan envelope amplitude
    stroke_bayan    bayan jump + forward resonance
    stroke_kind     int8 class: 0=soft/filler, 1=dayan_dry (Ta/Tin), 2=bayan_only (Ge), 3=dha_dhin

Usage:
    .venv/bin/python -m pipeline.rhythm_roll shuddh-kalyan-amit-mukherjee
    .venv/bin/python -m pipeline.rhythm_roll shuddh-kalyan-amit-mukherjee --force
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
import soundfile as sf

from .refine_sam import ENV_FS, strokes as _detect_strokes
from .run import DATA

ROLL_FPS = 100.0  # 10 ms grid for continuous rhythm tracks
CHUNK_S = 120.0   # process audio in 2-minute chunks to bound RAM on 45-60 min recordings
CTX_PAD_S = 2.5   # overlap pad on each chunk side for clean filtering & edge strokes

KIND_SOFT = 0
KIND_DAYAN_DRY = 1
KIND_BAYAN_ONLY = 2
KIND_DHA_DHIN = 3


def _chunk_envelopes(
    wav_path: Path,
    sr: int,
    n_frames: int,
    t0: float,
    t1: float,
    sos_b: np.ndarray,
    sos_d: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute 1 kHz (1 ms) raw RMS envelopes in bayan (50-200 Hz) and dayan (1.5-8 kHz)."""
    a = max(0.0, t0)
    b = min(n_frames / sr, t1)
    i0 = int(round(a * sr))
    i1 = int(round(b * sr))
    y, _ = sf.read(str(wav_path), start=i0, stop=i1, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if len(y) < 32:
        return a, float(ENV_FS), np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
    step = max(1, sr // ENV_FS)
    actual_env_fs = sr / float(step)
    n_rms = max(1, int(round(sr * 0.004)))
    ker = np.ones(n_rms, dtype=np.float64) / n_rms
    out = []
    for sos in (sos_b, sos_d):
        x = sig.sosfiltfilt(sos, y.astype(np.float64))
        e = np.sqrt(np.maximum(0.0, np.convolve(x * x, ker, mode="same")))[::step]
        out.append(e.astype(np.float32))
    return i0 / sr, actual_env_fs, out[0], out[1]


def _classify_stroke(d_pk: float, b_jump: float, b_res: float, dha: float) -> int:
    b_tot = b_res + 0.5 * b_jump
    if dha >= 1.5 and b_tot >= 0.45 and d_pk >= 0.35:
        return KIND_DHA_DHIN
    if b_tot >= 0.50 and d_pk < 0.35:
        return KIND_BAYAN_ONLY
    if d_pk >= 0.55 and b_tot < 0.45:
        return KIND_DAYAN_DRY
    return KIND_SOFT


def build_rhythm_roll(
    wav_path: Path,
    out_path: Path | None = None,
    *,
    force: bool = False,
) -> dict:
    """Extract (or load cached) rhythm roll from work/no_vocals.wav."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing accompaniment stem: {wav_path}")
    stat = wav_path.stat()
    if out_path is not None and not force and out_path.is_file():
        try:
            z = np.load(out_path)
            if (
                int(z["wav_size"]) == stat.st_size
                and abs(float(z["wav_mtime"]) - stat.st_mtime) < 1.0
                and abs(float(z["fps"]) - ROLL_FPS) < 1e-6
            ):
                return {k: (float(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files}
        except Exception:
            pass

    info = sf.info(str(wav_path))
    sr = int(info.samplerate)
    n_frames = int(info.frames)
    dur = n_frames / sr
    sos_b = sig.butter(4, [50.0, 200.0], "bandpass", fs=sr, output="sos")
    sos_d = sig.butter(4, [1500.0, min(8000.0, 0.45 * sr)], "bandpass", fs=sr, output="sos")

    n_100 = max(1, int(math.ceil(dur * ROLL_FPS)))
    raw_b_100 = np.zeros(n_100, dtype=np.float32)
    raw_d_100 = np.zeros(n_100, dtype=np.float32)
    cnt_100 = np.zeros(n_100, dtype=np.float32)

    all_strokes: list[tuple[float, float, float, float, int]] = []

    t_cur = 0.0
    while t_cur < dur - 0.05:
        t_next = min(dur, t_cur + CHUNK_S)
        a_pad = max(0.0, t_cur - CTX_PAD_S)
        b_pad = min(dur, t_next + CTX_PAD_S)
        a_act, actual_env_fs, eb_raw, ed_raw = _chunk_envelopes(
            wav_path, sr, n_frames, a_pad, b_pad, sos_b, sos_d
        )

        # Normalize locally (97th percentile, matching refine_sam) for stroke detection,
        # while keeping raw amplitudes for global continuous tracks.
        p97_b = float(np.percentile(eb_raw, 97)) + 1e-9
        p97_d = float(np.percentile(ed_raw, 97)) + 1e-9
        eb_loc = eb_raw / p97_b
        ed_loc = ed_raw / p97_d

        # Sample-accurate mapping from actual_env_fs (e.g. 44100/44 = 1002.273 Hz) onto exact 100 Hz grid
        ts_raw = a_act + np.arange(len(eb_raw), dtype=np.float64) / actual_env_fs
        in_mask = (ts_raw >= t_cur) & (ts_raw < t_next)
        if np.any(in_mask):
            b_idx = np.clip((ts_raw[in_mask] * ROLL_FPS).astype(np.int64), 0, n_100 - 1)
            np.add.at(raw_b_100, b_idx, eb_raw[in_mask])
            np.add.at(raw_d_100, b_idx, ed_raw[in_mask])
            np.add.at(cnt_100, b_idx, 1.0)

        # Detect 1 ms strokes using refine_sam's exact algorithm (res_s = 0.30 s)
        found = _detect_strokes(eb_loc, ed_loc, res_s=0.30)
        res_n = int(round(0.30 * actual_env_fs))
        n_loc = len(eb_loc)
        for st in found:
            on = int(st["i"])
            t_st = a_act + on / actual_env_fs
            if not (t_cur <= t_st < t_next):
                continue
            if on < 160 or on + res_n >= n_loc:
                continue
            base_b = float(np.median(eb_loc[on - 150 : on - 10]))
            d_pk = float(ed_loc[on : on + 35].max())
            b_jump = max(0.0, float(eb_loc[on : on + 45].max()) - base_b)
            b_res = max(0.0, float(eb_loc[on + 20 : on + res_n].mean()) - base_b)
            dha = float(st["dha"])
            kind = _classify_stroke(d_pk, b_jump, b_res, dha)
            all_strokes.append((round(t_st, 3), dha, d_pk, b_res + 0.5 * b_jump, kind))

        t_cur = t_next

    raw_b_100 /= np.maximum(1.0, cnt_100)
    raw_d_100 /= np.maximum(1.0, cnt_100)

    # Global normalization of 100 Hz continuous envelopes
    b_scale = float(np.percentile(raw_b_100, 97)) + 1e-9
    d_scale = float(np.percentile(raw_d_100, 97)) + 1e-9
    bayan_env = (raw_b_100 / b_scale).astype(np.float32)
    dayan_env = (raw_d_100 / d_scale).astype(np.float32)

    def _onset_flux(x: np.ndarray) -> np.ndarray:
        lx = np.log1p(x.astype(np.float64) * 12.0)
        d = np.maximum(0.0, np.diff(lx, prepend=lx[0]))
        return (d / (np.std(d) + 1e-9)).astype(np.float32)

    bayan_flux = _onset_flux(bayan_env)
    dayan_flux = _onset_flux(dayan_env)

    # Forward 240 ms bayan resonance above a 600 ms local baseline
    res_w = int(round(0.24 * ROLL_FPS))
    csum = np.concatenate([[0.0], np.cumsum(bayan_env.astype(np.float64))])
    idx_s = np.arange(n_100)
    idx_e = np.minimum(n_100, idx_s + res_w)
    fwd_b = (csum[idx_e] - csum[idx_s]) / np.maximum(1, idx_e - idx_s)
    floor_b = ndi.percentile_filter(bayan_env.astype(np.float64), 25, size=int(round(0.8 * ROLL_FPS)))
    bayan_res_raw = np.maximum(0.0, fwd_b - floor_b)
    bayan_res = (bayan_res_raw / (np.percentile(bayan_res_raw, 95) + 1e-9)).astype(np.float32)

    # Locally z-scored log bayan energy (30 s rolling window so gain changes don't skew Khali/Bhari)
    lb = np.log(bayan_env.astype(np.float64) + 1e-3)
    win_z = max(5, int(round(30.0 * ROLL_FPS)))
    lb_mean = ndi.uniform_filter1d(lb, size=win_z, mode="nearest")
    lb_sq = ndi.uniform_filter1d(lb * lb, size=win_z, mode="nearest")
    lb_std = np.sqrt(np.maximum(1e-4, lb_sq - lb_mean * lb_mean))
    bayan_z = ((lb - lb_mean) / lb_std).astype(np.float32)

    # Continuous resonant Dha score
    dha_score = (
        bayan_flux.astype(np.float64) * (0.35 + 0.65 * np.clip(bayan_res, 0.0, 2.5))
        + 0.35 * dayan_flux.astype(np.float64)
    ).astype(np.float32)

    perc_energy = (bayan_env + dayan_env).astype(np.float32)

    # Deduplicate strokes within 20 ms across chunk seams
    all_strokes.sort(key=lambda x: x[0])
    dedup: list[tuple[float, float, float, float, int]] = []
    for row in all_strokes:
        if dedup and row[0] - dedup[-1][0] <= 0.020:
            if row[1] > dedup[-1][1]:
                dedup[-1] = row
            continue
        dedup.append(row)

    stroke_t = np.array([r[0] for r in dedup], dtype=np.float64)
    stroke_dha = np.array([r[1] for r in dedup], dtype=np.float32)
    stroke_dayan = np.array([r[2] for r in dedup], dtype=np.float32)
    stroke_bayan = np.array([r[3] for r in dedup], dtype=np.float32)
    stroke_kind = np.array([r[4] for r in dedup], dtype=np.int8)

    # 1.5 s rolling stroke density (strokes/sec) at 100 Hz
    imp = np.zeros(n_100, dtype=np.float64)
    if len(stroke_t):
        st_idx = np.clip(np.round(stroke_t * ROLL_FPS).astype(int), 0, n_100 - 1)
        np.add.at(imp, st_idx, 1.0)
    dens_w = max(1, int(round(1.5 * ROLL_FPS)))
    stroke_density = (ndi.uniform_filter1d(imp, size=dens_w, mode="constant") * ROLL_FPS).astype(np.float32)

    payload = {
        "wav_mtime": np.float64(stat.st_mtime),
        "wav_size": np.int64(stat.st_size),
        "dur": np.float64(dur),
        "fps": np.float64(ROLL_FPS),
        "env_fs": np.float64(ENV_FS),
        "bayan_env": bayan_env,
        "dayan_env": dayan_env,
        "bayan_res": bayan_res,
        "bayan_flux": bayan_flux,
        "dayan_flux": dayan_flux,
        "bayan_z": bayan_z,
        "dha_score": dha_score,
        "perc_energy": perc_energy,
        "stroke_density": stroke_density,
        "stroke_t": stroke_t,
        "stroke_dha": stroke_dha,
        "stroke_dayan": stroke_dayan,
        "stroke_bayan": stroke_bayan,
        "stroke_kind": stroke_kind,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **payload)

    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in payload.items()}


def rhythm_roll_path(rec_dir: Path) -> Path:
    """Resolve rhythm_roll.npz alongside the real no_vocals.wav so worktrees share one cache."""
    local = rec_dir / "work" / "rhythm_roll.npz"
    if local.is_file() and not local.is_symlink():
        return local
    wav = rec_dir / "work" / "no_vocals.wav"
    if wav.is_symlink():
        return wav.resolve().parent / "rhythm_roll.npz"
    return local


def load_rhythm_roll(slug: str, *, force: bool = False) -> dict:
    d = DATA / slug
    return build_rhythm_roll(d / "work" / "no_vocals.wav", rhythm_roll_path(d), force=force)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build persistent tabla rhythm roll (work/rhythm_roll.npz).")
    ap.add_argument("slugs", nargs="+", help="Recording folder name(s) under data/")
    ap.add_argument("--force", action="store_true", help="Recompute even if cache is up to date")
    args = ap.parse_args()
    for slug in args.slugs:
        roll = load_rhythm_roll(slug, force=args.force)
        kinds = roll["stroke_kind"]
        n_st = len(kinds)
        n_dha = int(np.sum(kinds == KIND_DHA_DHIN))
        n_dry = int(np.sum(kinds == KIND_DAYAN_DRY))
        n_ge = int(np.sum(kinds == KIND_BAYAN_ONLY))
        p = DATA / slug / "work" / "rhythm_roll.npz"
        mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
        print(
            f"=== {slug}: dur={roll['dur']:.1f}s · {len(roll['bayan_env'])} frames @ {roll['fps']:.0f} Hz · "
            f"{n_st} strokes (Dha/Dhin={n_dha}, dry={n_dry}, Ge={n_ge}) · {mb:.2f} MB ==="
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
