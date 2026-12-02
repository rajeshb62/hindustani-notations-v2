"""Keep pitch frames only where the separated voice track is actually sounding.

Earlier this used Silero VAD, a speech detector. On sung performances it
dropped long held vowels as "not speech" (Desh 0:20-0:41: ~70% of confidently
tracked singing discarded) while letting faint accompaniment residue through
(Desh 0:02-0:14, no voice: 25 notes). The voice stem's own loudness separates
those cases: relative to the stem's 95th percentile, singing sits around
-49 dB median and silence-with-residue around -65 dB. Frames above GATE_DB,
with a short hangover so onsets and note tails are not clipped, are kept.

With RoFormer stems (isolate.py) voice and residue are far apart: on the
listener-labelled stretches singing sits at ~-4 dB and no-voice stretches at
-40 to -75 dB. -30 dB keeps 95.6-98.9% of confidently pitched frames in every
recording while letting through 10% of labelled no-voice frames (-55 dB, tuned
on the noisier Demucs stems, let 38% through).

Known gap: a voice-like instrument the separator keeps in the voice stem
(sarangi, confirmed by ear: Paluskar 10:49-10:58) is as loud as singing; loudness cannot help.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HOP_S = 0.01         # matches the 10 ms pitch frames
GATE_DB = -30.0      # relative to the voice stem's 95th-percentile level
HANGOVER_S = 0.10    # keep this much either side of active frames


def _voice_levels_from_audio(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Per-10ms-frame vocal loudness relative to the stem's 95th percentile (dB)."""
    import librosa

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=int(sr * HOP_S))[0]
    db = 20.0 * np.log10(rms + 1e-9)
    ref = float(np.percentile(db, 95))
    return db - ref, ref


def _voice_levels(vocals_wav: Path) -> tuple[np.ndarray, float]:
    """Per-10ms-frame vocal loudness relative to the stem's 95th percentile (dB)."""
    import librosa

    y, sr = librosa.load(vocals_wav, sr=16000, mono=True)
    return _voice_levels_from_audio(y, sr)


def _active_from_rel(rel_db: np.ndarray, ref_db: float, gate_db: float = GATE_DB) -> tuple[np.ndarray, dict]:
    active = rel_db > gate_db
    k = int(round(HANGOVER_S / HOP_S))
    active = np.convolve(active.astype(float), np.ones(2 * k + 1), mode="same") > 0
    return active, {"ref_db": round(ref_db, 1), "gate_db": gate_db, "active_share": round(float(active.mean()), 3)}


def voice_activity(vocals_wav: Path, gate_db: float = GATE_DB) -> tuple[np.ndarray, dict]:
    """Boolean activity per 10 ms frame of the voice stem, and level stats."""
    rel_db, ref = _voice_levels(vocals_wav)
    return _active_from_rel(rel_db, ref, gate_db)


# Low-confidence rescue.
# Pass 1 (glides/fast alap): CREPE's confidence dips below CONF_MIN on real,
# continuous pitch (Jasraj side B 12:12: 81% of its low-confidence frames line
# up with the confident pitch around them), while in sargam the low-confidence
# frames are consonants and breaths (Ghulam Ali 5:12: 1% line up). So a frame
# down to RESCUE_MIN is kept if its pitch lies within RESCUE_CENTS of the line
# between confident (>= ANCHOR_CONF) frames within RESCUE_S on both sides.
# Pass 2 (rapid repeated-syllable sargam / bol-baant): staccato consonants on
# the same swara ("da-da-da-da", Abhogi 34:34) dip CREPE confidence for
# 150-450 ms while the voice stem stays loud (>= STEADY_MIN_REL_DB). Bridge
# those low-confidence frames when consecutive loud anchors (<= STEADY_SPAN_S
# apart) sit on the same pitch (<= STEADY_ANCHOR_CENTS) and the intermediate
# frames match that pitch (<= STEADY_FRAME_CENTS). The loudness floor skips
# quiet harmonium/tanpura bleed during vocal pauses.
CONF_MIN = 0.45
RESCUE_MIN = 0.25
ANCHOR_CONF = 0.6
RESCUE_S = 0.06
RESCUE_CENTS = 80.0
STEADY_ANCHOR_CONF = 0.55
STEADY_MIN_REL_DB = -8.0
STEADY_SPAN_S = 0.50
STEADY_ANCHOR_CENTS = 60.0
STEADY_FRAME_CENTS = 45.0


def _rescued(rows: list[tuple[float, float, float]], rel_db: np.ndarray | None = None) -> set[int]:
    import math

    out = set()
    n = len(rows)
    for i, (t, hz, c) in enumerate(rows):
        if not (RESCUE_MIN <= c < CONF_MIN) or hz <= 50:
            continue
        left = next((j for j in range(i - 1, -1, -1) if rows[j][0] < t - RESCUE_S or rows[j][2] >= ANCHOR_CONF), None)
        right = next((j for j in range(i + 1, n) if rows[j][0] > t + RESCUE_S or rows[j][2] >= ANCHOR_CONF), None)
        if left is None or right is None:
            continue
        (tl, hl, cl), (tr, hr, cr) = rows[left], rows[right]
        if cl < ANCHOR_CONF or cr < ANCHOR_CONF or t - tl > RESCUE_S or tr - t > RESCUE_S or hl <= 50 or hr <= 50:
            continue
        expect = math.log2(hl) + (math.log2(hr) - math.log2(hl)) * (t - tl) / (tr - tl)
        if abs(1200.0 * (math.log2(hz) - expect)) <= RESCUE_CENTS:
            out.add(i)

    if rel_db is not None and len(rel_db):
        last_idx = len(rel_db) - 1
        anchors = [
            i
            for i, (t, hz, c) in enumerate(rows)
            if c >= STEADY_ANCHOR_CONF
            and hz > 50
            and rel_db[min(int(round(t / HOP_S)), last_idx)] >= STEADY_MIN_REL_DB
        ]
        for l_idx, r_idx in zip(anchors, anchors[1:]):
            if r_idx - l_idx <= 1:
                continue
            tl, hl, _ = rows[l_idx]
            tr, hr, _ = rows[r_idx]
            if tr - tl > STEADY_SPAN_S:
                continue
            if abs(1200.0 * math.log2(hr / hl)) > STEADY_ANCHOR_CENTS:
                continue
            mid_log = 0.5 * (math.log2(hl) + math.log2(hr))
            for i in range(l_idx + 1, r_idx):
                ti, hi, ci = rows[i]
                if not (RESCUE_MIN <= ci < CONF_MIN) or hi <= 50:
                    continue
                if rel_db[min(int(round(ti / HOP_S)), last_idx)] < STEADY_MIN_REL_DB:
                    continue
                if abs(1200.0 * (math.log2(hi) - mid_log)) <= STEADY_FRAME_CENTS:
                    out.add(i)
    return out


# Odd-harmonic octave-doubling correction.
# When a vowel formant or vocal-stem attenuation makes 2*f0 louder than f0,
# CREPE can lock onto 2*f0 for multi-second held notes (Abhogi 8:12-8:17 R->R',
# 6:08-6:10 S->S', Jasraj 25:33 S'->S''), long enough to fool the 1.4 s median
# deglitcher. On a true 2x doubling, the reported frequency f has strong odd
# harmonics of f/2 at both 0.5*f (fundamental) and 1.5*f (3rd harmonic, often
# louder than 2*f = 4th harmonic). On a true high note at f, 1.5*f sits 30-45 dB
# below 2*f; on a female singer's Sa with tanpura Pa bleed at 1.5*f, 0.5*f sits
# at the local noise floor (~0 dB SNR). Requiring both peaks plus strong 1.5*f
# relative to 2*f and 1*f fixes long 2x doublings with <0.1% touch rate on
# unaffected recordings.
SUBHARM_MIN_HZ = 160.0
SUBHARM_MIN_SA_MULT = 1.15
SUBHARM_SNR05_DB = 6.0
SUBHARM_SNR15_DB = 10.0
SUBHARM_15_VS_20_DB = -3.0
SUBHARM_15_VS_10_DB = -20.0


def _fix_octave_doubling(
    rows: list[tuple[float, float, float]],
    y: np.ndarray,
    sr: int,
    sa_hz: float | None = None,
) -> tuple[list[tuple[float, float, float]], int]:
    """Halve frames where the vocal-stem spectrum proves f is 2*f0 (strong 0.5f & 1.5f)."""
    if not rows or len(y) == 0:
        return rows, 0
    import librosa

    n_fft = 2048
    hop = int(round(sr * HOP_S))
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    n_bins, n_frames = S.shape
    if n_frames == 0:
        return rows, 0
    df = sr / n_fft

    ts = np.fromiter((r[0] for r in rows), dtype=np.float64, count=len(rows))
    hzs = np.fromiter((r[1] for r in rows), dtype=np.float64, count=len(rows))
    min_f = max(SUBHARM_MIN_HZ, (sa_hz * SUBHARM_MIN_SA_MULT) if sa_hz and sa_hz > 0 else 0.0)
    cand = np.where((hzs >= min_f) & (hzs * 2.5 < sr * 0.48))[0]
    if len(cand) == 0:
        return rows, 0

    fi = np.clip(np.rint(ts[cand] / HOP_S).astype(int), 0, n_frames - 1)
    fi_m = np.maximum(0, fi - 1)
    fi_p = np.minimum(n_frames - 1, fi + 1)

    def med3_at(bins: np.ndarray) -> np.ndarray:
        a = S[bins, fi_m[:, None]]
        b = S[bins, fi[:, None]]
        c = S[bins, fi_p[:, None]]
        return a + b + c - np.minimum(np.minimum(a, b), c) - np.maximum(np.maximum(a, b), c)

    def pk_at(freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = np.clip(np.rint(freq / df).astype(int), 1, n_bins - 2)
        bins = b[:, None] + np.array([-1, 0, 1])[None, :]
        return np.max(med3_at(bins), axis=1), b

    p05, b05 = pk_at(0.5 * hzs[cand])
    p10, _ = pk_at(1.0 * hzs[cand])
    p15, b15 = pk_at(1.5 * hzs[cand])
    p20, _ = pk_at(2.0 * hzs[cand])

    offs = np.array([-6, -5, -4, -3, 3, 4, 5, 6])
    fl05 = np.median(med3_at(np.clip(b05[:, None] + offs[None, :], 1, n_bins - 1)), axis=1)
    fl15 = np.median(med3_at(np.clip(b15[:, None] + offs[None, :], 1, n_bins - 1)), axis=1)

    eps = 1e-9
    snr05 = 20.0 * np.log10((p05 + eps) / (fl05 + eps))
    snr15 = 20.0 * np.log10((p15 + eps) / (fl15 + eps))
    diff_15_20 = 20.0 * np.log10((p15 + eps) / (p20 + eps))
    diff_15_10 = 20.0 * np.log10((p15 + eps) / (p10 + eps))

    mask = (
        (snr15 >= SUBHARM_SNR15_DB)
        & (snr05 >= SUBHARM_SNR05_DB)
        & (diff_15_20 >= SUBHARM_15_VS_20_DB)
        & (diff_15_10 >= SUBHARM_15_VS_10_DB)
    )
    halved_idx = set(int(cand[i]) for i in np.where(mask)[0])
    if not halved_idx:
        return rows, 0
    out = [
        (t, hz * 0.5, c) if i in halved_idx else (t, hz, c)
        for i, (t, hz, c) in enumerate(rows)
    ]
    return out, len(halved_idx)


def filter_f0(
    f0_csv: Path,
    vocals_wav: Path,
    out_csv: Path,
    sa_hz: float | None = None,
    conf_min: float = CONF_MIN,
    fallback_csv: Path | None = None,
    fallback_min_rel_db: float = STEADY_MIN_REL_DB,
) -> dict:
    import librosa

    y, sr = librosa.load(vocals_wav, sr=16000, mono=True)
    rel_db, ref = _voice_levels_from_audio(y, sr)
    active, level = _active_from_rel(rel_db, ref)
    rows = []
    with f0_csv.open() as fin:
        for row in csv.DictReader(fin):
            try:
                rows.append((float(row["time"]), float(row["frequency"]), float(row["confidence"])))
            except (KeyError, ValueError):
                continue
    fallback_map: dict[float, float] = {}
    if fallback_csv and fallback_csv.is_file():
        with fallback_csv.open() as ffin:
            for row in csv.DictReader(ffin):
                try:
                    ft = round(float(row["time"]), 2)
                    fhz = float(row["frequency"])
                    fc = float(row["confidence"])
                except (KeyError, ValueError):
                    continue
                if fhz > 50 and fc >= conf_min:
                    fallback_map[ft] = fhz
    rescue = _rescued(rows, rel_db)
    kept_rows: list[tuple[float, float, float]] = []
    dropped_silent = dropped_conf = filled_fallback = 0
    last_rel = len(rel_db) - 1
    for k, (t, hz, c) in enumerate(rows):
        i = min(int(round(t / HOP_S)), len(active) - 1)
        if not active[i]:
            dropped_silent += 1
        elif (c < conf_min and k not in rescue) or hz <= 50:
            if fallback_map and rel_db[min(i, last_rel)] >= fallback_min_rel_db:
                fhz = fallback_map.get(round(t, 2))
                if fhz is not None:
                    kept_rows.append((t, fhz, 0.55))
                    filled_fallback += 1
                    continue
            dropped_conf += 1
        else:
            kept_rows.append((t, hz, c))
    kept_rows, octave_halved = _fix_octave_doubling(kept_rows, y, sr, sa_hz=sa_hz)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["time", "frequency", "confidence"])
        for t, hz, c in kept_rows:
            w.writerow([f"{t:.4f}", f"{hz:.4f}", f"{c:.4f}"])
    meta = {"method": "voice-stem-loudness", **level, "kept": len(kept_rows),
            "rescued_low_conf": len(rescue), "octave_halved": octave_halved,
            "dropped_silent": dropped_silent, "dropped_low_conf": dropped_conf, "out": str(out_csv)}
    if fallback_csv:
        meta["filled_fallback"] = filled_fallback
    return meta
