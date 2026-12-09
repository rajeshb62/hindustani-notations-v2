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


# RoFormer held-note rescue from accompaniment stem.
# Neural vocal separators (e.g. MelBand-RoFormer) occasionally classify a long,
# steady sustained vocal note (especially Taar Sa / Pa coinciding with tanpura
# partials) as drone and mute vocals.wav to digital silence while leaving the
# full held fundamental in no_vocals.wav (e.g. Jasraj side B 34:08-34:16 S').
# When a silence gap >= HELD_MIN_GAP_S immediately follows a steady sung note,
# rescue frames from no_vocals.wav only if the narrowband (±30c) peak already
# bled strongly into no_vocals.wav right before the dropout AND remains far
# above both the recording's 90th-percentile accompaniment energy at that pitch
# and the local flanking noise floor.
HELD_MIN_GAP_S = 0.40
HELD_PREV_WINDOW_S = 0.60
HELD_PREV_MIN_FRAMES = 25
HELD_PREV_SPREAD_CENTS = 45.0
HELD_VOCAL_LOOKBACK_S = 2.50
HELD_VOCAL_MIN_REL_DB = -18.0
HELD_BAND_CENTS = 30.0
HELD_P90_BEFORE_DB = 7.0
HELD_P90_FRAME_DB = 6.0
HELD_P90_MEDIAN_DB = 9.0
HELD_ABS_BELOW_REF_DB = 26.0
HELD_LOCAL_SNR_DB = 15.0
HELD_STEP_S = 0.05
HELD_MAX_DIP_STEPS = 10
HELD_MIN_EXT_STEPS = 6


def _rescue_held_from_accompaniment(
    rows: list[tuple[float, float, float]],
    rel_db: np.ndarray,
    ref_db: float,
    no_vocals_wav: Path | None,
    sa_hz: float | None = None,
) -> tuple[list[tuple[float, float, float]], int]:
    """Recover steady held vocal notes that RoFormer dropped into no_vocals.wav."""
    if not rows or len(rows) < HELD_PREV_MIN_FRAMES or not no_vocals_wav or not no_vocals_wav.is_file():
        return rows, 0

    min_hz = max(150.0, (1.2 * sa_hz) if (sa_hz and sa_hz > 0) else 0.0)
    cand_gaps: list[tuple[float, float, float]] = []
    for i in range(len(rows) - 1):
        t0, t1 = rows[i][0], rows[i + 1][0]
        if t1 - t0 < HELD_MIN_GAP_S:
            continue
        prev = [r[1] for r in rows[max(0, i - 60) : i + 1] if r[0] >= t0 - HELD_PREV_WINDOW_S and r[1] > 50]
        if len(prev) < HELD_PREV_MIN_FRAMES:
            continue
        med_hz = float(np.median(prev))
        if med_hz < min_hz:
            continue
        spread = float(np.percentile(np.abs(1200.0 * np.log2(np.asarray(prev) / med_hz)), 80))
        if spread > HELD_PREV_SPREAD_CENTS:
            continue
        if len(rel_db):
            iv0 = max(0, int((t0 - HELD_VOCAL_LOOKBACK_S) / HOP_S))
            iv1 = min(len(rel_db), int(t0 / HOP_S) + 1)
            if iv1 <= iv0 or float(np.max(rel_db[iv0:iv1])) < HELD_VOCAL_MIN_REL_DB:
                continue
        cand_gaps.append((t0, t1, med_hz))

    if not cand_gaps:
        return rows, 0

    import librosa

    sr = 8000
    y_acc, sr = librosa.load(no_vocals_wav, sr=sr, mono=True)
    if len(y_acc) == 0:
        return rows, 0
    n_fft = 4096
    hop = int(round(HELD_STEP_S * sr))
    S = np.abs(librosa.stft(y_acc, n_fft=n_fft, hop_length=hop)) / n_fft
    S_db = 20.0 * np.log10(S + 1e-12)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    df = freqs[1] - freqs[0]
    n_frames = S_db.shape[1]
    if n_frames == 0:
        return rows, 0

    abs_floor = ref_db - HELD_ABS_BELOW_REF_DB
    band_ratio_lo = 2.0 ** (-HELD_BAND_CENTS / 1200.0)
    band_ratio_hi = 2.0 ** (HELD_BAND_CENTS / 1200.0)
    added: list[tuple[float, float, float]] = []

    for t0, t1, med_hz in cand_gaps:
        b_lo = max(1, int(np.floor(med_hz * band_ratio_lo / df)))
        b_hi = min(len(freqs) - 1, int(np.ceil(med_hz * band_ratio_hi / df)))
        band = S_db[b_lo : b_hi + 1, :]
        band_pk = np.max(band, axis=0)
        p90 = float(np.percentile(band_pk, 90))

        fi_b0 = max(0, int((t0 - 0.5) / HELD_STEP_S))
        fi_b1 = min(n_frames, int(t0 / HELD_STEP_S) + 1)
        before_pk = float(np.max(band_pk[fi_b0:fi_b1])) if fi_b1 > fi_b0 else -120.0
        if before_pk < max(p90 + HELD_P90_BEFORE_DB, abs_floor):
            continue

        fl_lo1 = max(1, int(med_hz * 0.80 / df))
        fl_hi1 = max(fl_lo1 + 1, int(med_hz * 0.92 / df))
        fl_lo2 = min(len(freqs) - 2, int(med_hz * 1.08 / df))
        fl_hi2 = min(len(freqs) - 1, int(med_hz * 1.22 / df))
        flank = np.concatenate([S_db[fl_lo1:fl_hi1, :], S_db[fl_lo2:fl_hi2, :]], axis=0)

        fi0 = min(n_frames - 1, int(round(t0 / HELD_STEP_S)))
        fi1 = min(n_frames - 1, int(round(t1 / HELD_STEP_S)))
        frame_thresh = max(p90 + HELD_P90_FRAME_DB, abs_floor - 3.0)
        last_good = -1
        consec_bad = 0
        pks: list[float] = []
        for idx, fi in enumerate(range(fi0, fi1 + 1)):
            pk = float(band_pk[fi])
            snr = pk - float(np.median(flank[:, fi]))
            pks.append(pk)
            if pk >= frame_thresh and snr >= HELD_LOCAL_SNR_DB:
                last_good = idx
                consec_bad = 0
            else:
                consec_bad += 1
                if consec_bad > HELD_MAX_DIP_STEPS:
                    break

        if last_good < HELD_MIN_EXT_STEPS:
            continue
        med_pk = float(np.median(pks[: last_good + 1]))
        if med_pk < max(p90 + HELD_P90_MEDIAN_DB, abs_floor):
            continue

        t_ext = min(t1 - HOP_S, t0 + last_good * HELD_STEP_S)
        # Parabolic-interpolated STFT peak frequency at each 50 ms step
        step_hzs: list[float] = []
        for idx in range(last_good + 1):
            fi = fi0 + idx
            local_i = int(np.argmax(band[:, fi]))
            bi = b_lo + local_i
            if 1 <= bi < len(freqs) - 1:
                y0, y1, y2 = float(S_db[bi - 1, fi]), float(S_db[bi, fi]), float(S_db[bi + 1, fi])
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
                delta = max(-0.5, min(0.5, delta))
                f_est = (bi + delta) * df
            else:
                f_est = float(freqs[bi])
            step_hzs.append(max(med_hz * band_ratio_lo, min(med_hz * band_ratio_hi, f_est)))

        # Emit 10 ms frames across (t0, t_ext]
        t_cur = round(t0 + HOP_S, 4)
        while t_cur <= t_ext + 1e-6:
            pos = (t_cur - t0) / HELD_STEP_S
            k0 = min(last_good, max(0, int(pos)))
            k1 = min(last_good, k0 + 1)
            frac = pos - k0
            hz_cur = step_hzs[k0] * (1.0 - frac) + step_hzs[k1] * frac
            added.append((t_cur, hz_cur, 0.65))
            t_cur = round(t_cur + HOP_S, 4)

    if not added:
        return rows, 0
    merged = sorted(rows + added, key=lambda r: r[0])
    return merged, len(added)


# Dual-separator consensus gate (RoFormer + HTDemucs).
# Single separators have complementary blind spots on Indian classical audio:
# RoFormer can pass bright tanpura jawari or reed harmonium at -15..-26 dB,
# while HTDemucs can occasionally mute a loud steady held Sa'. In the loud
# zone (> DUAL_LOUD_DB) the primary stem is trusted directly; in the quiet
# zone both stems must pass loudness AND pitch agreement (±DUAL_AGREE_CENTS
# across ±DUAL_SHIFT_FRAMES), with a tight 20 ms hangover so brief breath
# pauses are not bridged into square-wave tanpura Sa jumps.
DUAL_LOUD_DB = -10.0
DUAL_PRIMARY_DB = -24.0
DUAL_AUX_DB = -22.0
DUAL_HANGOVER_S = 0.02
DUAL_AGREE_CENTS = 120.0
DUAL_SHIFT_FRAMES = 2
DUAL_MIN_RUN_FRAMES = 6


def _dilate_mask(mask: np.ndarray, hangover_s: float) -> np.ndarray:
    k = int(round(hangover_s / HOP_S))
    if k <= 0:
        return mask.copy()
    return np.convolve(mask.astype(float), np.ones(2 * k + 1), mode="same") > 0


def _drop_short_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    if min_frames <= 1:
        return mask
    out = mask.copy()
    start = None
    n = len(out)
    for i in range(n + 1):
        val = bool(out[i]) if i < n else False
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start < min_frames:
                out[start:i] = False
            start = None
    return out


def dual_consensus_mask(
    rel_primary: np.ndarray,
    rel_aux: np.ndarray,
    hz_primary: np.ndarray,
    hz_aux: np.ndarray | None = None,
    *,
    loud_db: float = DUAL_LOUD_DB,
    primary_db: float = DUAL_PRIMARY_DB,
    aux_db: float = DUAL_AUX_DB,
    hangover_s: float = DUAL_HANGOVER_S,
    agree_cents: float = DUAL_AGREE_CENTS,
    shift_frames: int = DUAL_SHIFT_FRAMES,
    min_run_frames: int = DUAL_MIN_RUN_FRAMES,
) -> np.ndarray:
    """Boolean per-10ms-frame vocal activity combining primary and auxiliary stems."""
    n = min(len(rel_primary), len(rel_aux), len(hz_primary))
    if hz_aux is not None:
        n = min(n, len(hz_aux))
    rp = rel_primary[:n]
    ra = rel_aux[:n]
    hp = hz_primary[:n]

    loud = _dilate_mask(rp > loud_db, hangover_s)
    both_loud = _dilate_mask((rp > primary_db) & (ra > aux_db), hangover_s)
    if hz_aux is not None:
        ha = hz_aux[:n]
        agree = np.zeros(n, dtype=bool)
        for shift in range(-shift_frames, shift_frames + 1):
            shifted = np.roll(ha, shift)
            if shift > 0:
                shifted[:shift] = 0.0
            elif shift < 0:
                shifted[shift:] = 0.0
            bv = (hp > 50.0) & (shifted > 50.0)
            ok = np.zeros(n, dtype=bool)
            ok[bv] = np.abs(1200.0 * np.log2(hp[bv] / shifted[bv])) <= agree_cents
            agree |= ok
        quiet_ok = both_loud & agree
    else:
        quiet_ok = both_loud

    keep = (loud | quiet_ok) & (hp > 50.0)
    return _drop_short_runs(keep, min_run_frames)


def filter_f0(
    f0_csv: Path,
    vocals_wav: Path,
    out_csv: Path,
    sa_hz: float | None = None,
    conf_min: float = CONF_MIN,
    fallback_csv: Path | None = None,
    fallback_min_rel_db: float = STEADY_MIN_REL_DB,
    no_vocals_wav: Path | None = None,
    aux_vocals_wav: Path | None = None,
    aux_f0_csv: Path | None = None,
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

    used_dual = False
    if aux_vocals_wav and aux_vocals_wav.is_file():
        y_aux, sr_aux = librosa.load(aux_vocals_wav, sr=16000, mono=True)
        rel_aux, ref_aux = _voice_levels_from_audio(y_aux, sr_aux)
        n_grid = min(len(rel_db), len(rel_aux))
        hz_p = np.zeros(n_grid, dtype=np.float64)
        for t, hz, _ in rows:
            idx = int(round(t / HOP_S))
            if 0 <= idx < n_grid and hz > 50:
                hz_p[idx] = hz
        hz_a = None
        if aux_f0_csv and aux_f0_csv.is_file():
            hz_a = np.zeros(n_grid, dtype=np.float64)
            with aux_f0_csv.open() as afin:
                for row in csv.DictReader(afin):
                    try:
                        idx = int(round(float(row["time"]) / HOP_S))
                        hz = float(row["frequency"])
                    except (KeyError, ValueError):
                        continue
                    if 0 <= idx < n_grid and hz > 50:
                        hz_a[idx] = hz
        active = dual_consensus_mask(rel_db, rel_aux, hz_p, hz_a)
        level = {
            "ref_db": round(ref, 1),
            "aux_ref_db": round(ref_aux, 1),
            "gate_db": DUAL_PRIMARY_DB,
            "aux_gate_db": DUAL_AUX_DB,
            "loud_db": DUAL_LOUD_DB,
            "hangover_s": DUAL_HANGOVER_S,
            "active_share": round(float(active.mean()), 3),
        }
        used_dual = True
    fallback_map: dict[float, tuple[float, float]] = {}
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
                    fallback_map[ft] = (fhz, fc)
    rescue = _rescued(rows, rel_db)
    kept_rows: list[tuple[float, float, float]] = []
    dropped_silent = dropped_conf = filled_fallback = 0
    last_rel = len(rel_db) - 1
    for k, (t, hz, c) in enumerate(rows):
        i = min(int(round(t / HOP_S)), len(active) - 1)
        if not active[i]:
            dropped_silent += 1
        elif (c < conf_min and k not in rescue) or hz <= 50:
            if fallback_map:
                fb = fallback_map.get(round(t, 2))
                if fb is not None:
                    fhz, fc = fb
                    rdb = rel_db[min(i, last_rel)]
                    is_loud = rdb >= fallback_min_rel_db
                    # FCPE frequently drops out on deep Mandra bass (<0.72*Sa, e.g. S. at ~68 Hz),
                    # where chest-voice SPL is naturally quieter than Madhya/Taar singing.
                    is_deep_mandra = (
                        hz <= 50
                        and sa_hz is not None
                        and sa_hz > 0
                        and fhz < 0.72 * sa_hz
                        and fc >= 0.50
                        and rdb >= -26.0
                    )
                    if is_loud or is_deep_mandra:
                        kept_rows.append((t, fhz, 0.55 if is_loud else min(fc, 0.75)))
                        filled_fallback += 1
                        continue
            dropped_conf += 1
        else:
            kept_rows.append((t, hz, c))
    kept_rows, octave_halved = _fix_octave_doubling(kept_rows, y, sr, sa_hz=sa_hz)
    acc_wav = no_vocals_wav if no_vocals_wav is not None else vocals_wav.with_name("no_vocals.wav")
    kept_rows, rescued_held = _rescue_held_from_accompaniment(kept_rows, rel_db, ref, acc_wav, sa_hz=sa_hz)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["time", "frequency", "confidence"])
        for t, hz, c in kept_rows:
            w.writerow([f"{t:.4f}", f"{hz:.4f}", f"{c:.4f}"])
    meta = {"method": "dual-stem-consensus" if used_dual else "voice-stem-loudness", **level, "kept": len(kept_rows),
            "rescued_low_conf": len(rescue), "octave_halved": octave_halved,
            "dropped_silent": dropped_silent, "dropped_low_conf": dropped_conf, "out": str(out_csv)}
    if fallback_csv:
        meta["filled_fallback"] = filled_fallback
    if rescued_held:
        meta["rescued_held_accompaniment"] = rescued_held
    return meta
