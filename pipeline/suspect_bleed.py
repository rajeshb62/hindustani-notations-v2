#!/usr/bin/env python3
"""Automated multi-cue bleed & non-singing rejection (with soft-singing protection).

Separates four physical classes of non-singing bleed that survive neural vocal
separation (MelBand-RoFormer) and loudness VAD without dropping real or soft singing:
  - Cue A (Accompaniment harmonic bleed): no_vocals.wav is substantially louder than
    vocals.wav at the tracked harmonics (f0, 2*f0, 3*f0), while vocals.wav is quiet
    and off-timbre.
  - Cue B (Multi-register singer-timbre outlier — sarangi / loud harmonium / chimes):
    self-enrolls a K=3 cluster full-covariance Mahalanobis model over the recording's
    voiced frames (covering both calm Vilambit and loud Drut singing, trimmed of the
    farthest 25% outliers), subtracts the recording's own loudness-vs-timbre trend
    so soft singing is not penalized, and flags sustained stretches far from all
    vocal registers.
  - Cue C (Spoken announcer / speech): fragmented voicing (many >=60 ms gaps),
    erratic pitch variance, low sustained-pitch fraction, AND genuinely off-timbre
    so fast staccato sargam / bol-baant is never confused with speech.
  - Cue D (Supervised neural vocal-vs-bleed probe): lightweight 2,049-param linear
    probe on pretrained MMS_FA Layer 2 + Layer 4 embeddings (5 Hz pooled), zero-slope
    self-centered per recording to remove mic/era bias while separating human vocal-tract
    formants from bowed sarangi, reed harmonium, and speech.

Short candidate runs attached directly to loud, in-timbre singing are protected by
a phrase-attachment guard so soft vocal onsets and decay tails are preserved.

CLI (non-destructive inspection):
    .venv/bin/python -m pipeline.suspect_bleed [slug ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage as ndi
from scipy.cluster.vq import kmeans2
from scipy.signal import decimate

DATA = Path(__file__).resolve().parent.parent / "data"
NEURAL_PROBE_PATH = Path(__file__).resolve().parent / "models" / "bleed_mms_l24_v1.npz"

if TYPE_CHECKING:
    from .transcribe import Frame

SR = 16000
HOP = 320            # 20 ms at 16 kHz (50 Hz feature grid)
STEP_S = HOP / SR
N_FFT = 1024
BLEED_CACHE_VERSION = 3

# Lazy singleton cache for the MMS_FA backbone & linear probe weights
_MMS_CACHE: tuple | None = None
_PROBE_CACHE: tuple[np.ndarray, float] | None = None

# Tuned strictly on the 9-track dev split (and LORO-CV) with hard soft-singing guardrails.
# Cue A: accompaniment harmonic bleed
CUE_A_LEAK_DB = 16.0
CUE_A_VAR_MAX_DB = -20.0
CUE_A_REL_MAX_DB = -22.0
CUE_A_Z08_MIN = 1.8
CUE_A_MIN_RUN_S = 0.35
CUE_A_ATTACH_MAX_S = 0.90

# Cue B: K=3 multi-register timbre outlier (sarangi / loud harmonium / intro chime)
CUE_B_Z15_MIN = 3.8
CUE_B_M15_MIN = 6.9
CUE_B_REL_MAX_DB = -9.0
CUE_B_EXP_Z15_MIN = 3.0
CUE_B_EXP_Z08_MIN = 2.7
CUE_B_MIN_RUN_S = 0.80
CUE_B_GAP_BRIDGE_S = 0.45
CUE_B_ATTACH_MAX_S = 1.20

# Cue C: spoken announcer / speech (requires genuine off-timbre to protect staccato sargam)
CUE_C_GAPS_4S_MIN = 6.0
CUE_C_PSTD_MIN = 125.0
CUE_C_STEADY_MAX = 0.18
CUE_C_M15_MIN = 5.2
CUE_C_Z15_MIN = 1.6
CUE_C_MIN_RUN_S = 1.00
CUE_C_GAP_BRIDGE_S = 1.50

# Cue D: supervised MMS_FA L2+L4 vocal-vs-bleed linear probe (zero-slope recording-centered)
CUE_D_NN_C5_MIN = 3.3
CUE_D_NN_LG5_MIN = 0.6
CUE_D_NN_REL_MAX_DB = -8.5
CUE_D_NN_EXP_C3_MIN = 2.7
CUE_D_NN_EXP_LG3_MIN = 0.1
CUE_D_NN_MIN_RUN_S = 0.55
CUE_D_NN_GAP_BRIDGE_S = 0.45
CUE_D_NN_ATTACH_MAX_S = 1.00


def _load_audio_16k(wav_path: Path) -> np.ndarray:
    """Fast mono 16 kHz float32 decode via ffmpeg (~0.4s for 30 min), with soundfile fallback."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-f",
                "f32le",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
        )
        y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if y.size > 0:
            return y
    except Exception:
        pass

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr == SR:
        return y
    if sr > SR and sr % SR == 0:
        return decimate(y, sr // SR, ftype="fir").astype(np.float32)
    return librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="kaiser_fast").astype(np.float32)


def _harmonic_energy_db(S: np.ndarray, fi: np.ndarray, hz: np.ndarray, sr: int = SR, n_fft: int = N_FFT) -> np.ndarray:
    """Log-magnitude sum at harmonics (f0, 2*f0, 3*f0) within +/-1 FFT bin."""
    n_bins, n_t = S.shape
    df = sr / n_fft
    fi_c = np.clip(fi, 0, n_t - 1)
    total = np.zeros(len(hz), dtype=np.float64)
    for k in (1, 2, 3):
        f_k = hz * k
        valid = (f_k > 40.0) & (f_k < sr * 0.48)
        if not np.any(valid):
            continue
        b = np.clip(np.rint(f_k[valid] / df).astype(int), 1, n_bins - 2)
        f_idx = fi_c[valid]
        pk = np.maximum(
            S[b, f_idx],
            np.maximum(S[b - 1, f_idx], S[b + 1, f_idx]),
        )
        total[valid] += pk * pk
    return 10.0 * np.log10(total + 1e-12)


def _smooth_active(M: np.ndarray, active_w: np.ndarray, win: int) -> np.ndarray:
    denom = ndi.uniform_filter1d(active_w, size=win, mode="nearest") + 1e-6
    num = ndi.uniform_filter1d(M * active_w[None, :], size=win, axis=1, mode="nearest")
    return num / denom[None, :]


def _loudness_adjust_z(arr: np.ndarray, rel_sm: np.ndarray) -> np.ndarray:
    """Subtract recording's own loudness-vs-Mahalanobis trend and scale by robust IQR."""
    lo_b = (rel_sm >= -18.0) & (rel_sm <= -12.0)
    hi_b = (rel_sm >= -8.0) & (rel_sm <= -2.0)
    if lo_b.sum() > 200 and hi_b.sum() > 200:
        slope = float(np.clip((np.median(arr[lo_b]) - np.median(arr[hi_b])) / (-10.0), -0.25, 0.0))
        base_hi = float(np.median(arr[hi_b]))
        adj = arr - (base_hi + slope * np.minimum(0.0, rel_sm + 5.0))
    else:
        adj = arr - float(np.median(arr))
    act = rel_sm > -18.0
    if act.sum() > 200:
        iqr = float(np.percentile(adj[act], 75) - np.percentile(adj[act], 25))
    else:
        iqr = float(np.percentile(adj, 75) - np.percentile(adj, 25)) if len(adj) > 10 else 1.0
    return adj / max(iqr, 0.75)


def _center_z(arr: np.ndarray, rel_sm: np.ndarray, iqr_floor: float = 0.85) -> np.ndarray:
    """Zero-slope recording centering: remove mic/era baseline without erasing quiet bleed."""
    act = rel_sm > -18.0
    ref = arr[act] if act.sum() > 200 else arr
    if len(ref) < 10:
        return np.zeros_like(arr, dtype=np.float64)
    med = float(np.median(ref))
    iqr = float(np.percentile(ref, 75) - np.percentile(ref, 25))
    return (arr - med) / max(iqr, iqr_floor)


def _load_neural_probe(model_path: Path = NEURAL_PROBE_PATH) -> tuple[np.ndarray, float] | None:
    global _PROBE_CACHE
    if _PROBE_CACHE is not None and model_path == NEURAL_PROBE_PATH:
        return _PROBE_CACHE
    if not model_path.is_file():
        return None
    try:
        z = np.load(model_path)
        w = z["w"].astype(np.float64)
        b = float(z["b"])
        if model_path == NEURAL_PROBE_PATH:
            _PROBE_CACHE = (w, b)
        return w, b
    except Exception:
        return None


def _get_mms_backbone():
    global _MMS_CACHE
    if _MMS_CACHE is not None:
        return _MMS_CACHE
    import torch
    import torchaudio

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = torchaudio.pipelines.MMS_FA.get_model(with_star=False).to(device).eval()
    _MMS_CACHE = (torch, device, model)
    return _MMS_CACHE


def extract_neural_bleed_logits(
    y: np.ndarray,
    ts: np.ndarray,
    *,
    model_path: Path = NEURAL_PROBE_PATH,
    embed_cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute per-frame (1.0s, 0.6s) smoothed vocal-vs-bleed logits from MMS_FA L2+L4."""
    probe = _load_neural_probe(model_path)
    if probe is None or len(ts) == 0 or len(y) < SR:
        return None
    w_vec, b_val = probe

    l2 = l4 = None
    step_m = 0.2
    if embed_cache_path is not None and embed_cache_path.is_file():
        try:
            zm = np.load(embed_cache_path)
            l2 = zm["l2"].astype(np.float32)
            l4 = zm["l4"].astype(np.float32)
            step_m = float(zm["step_s"])
        except Exception:
            l2 = l4 = None

    if l2 is None or l4 is None:
        try:
            torch, device, model = _get_mms_backbone()
        except Exception:
            return None
        chunk_s = 12.0
        chunk_n = int(chunk_s * SR)
        n_chunks = int(np.ceil(len(y) / chunk_n))
        padded = np.zeros(n_chunks * chunk_n, dtype=np.float32)
        padded[: len(y)] = y
        l2 = np.zeros((n_chunks * 60, 1024), dtype=np.float32)
        l4 = np.zeros((n_chunks * 60, 1024), dtype=np.float32)
        with torch.inference_mode():
            for ci in range(n_chunks):
                t_a, t_b = ci * chunk_s, (ci + 1) * chunk_s
                i_lo = np.searchsorted(ts, t_a - 0.5, side="left")
                i_hi = np.searchsorted(ts, t_b + 0.5, side="right")
                if i_hi <= i_lo:
                    continue
                wf = torch.from_numpy(padded[ci * chunk_n : (ci + 1) * chunk_n]).unsqueeze(0).to(device)
                fl, _ = model.extract_features(wf, num_layers=4)
                for dst, src in ((l2, fl[1][0]), (l4, fl[3][0])):
                    T, D = src.shape
                    pad_t = (10 - (T % 10)) % 10
                    if pad_t:
                        src = torch.nn.functional.pad(src, (0, 0, 0, pad_t))
                    pooled = src.reshape(-1, 10, D).mean(dim=1)
                    n_out = min(60, pooled.shape[0])
                    dst[ci * 60 : ci * 60 + n_out] = pooled[:n_out].cpu().numpy()
        if embed_cache_path is not None:
            try:
                embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    embed_cache_path,
                    l2=l2.astype(np.float16),
                    l4=l4.astype(np.float16),
                    step_s=np.float64(step_m),
                )
            except Exception:
                pass

    def _sm_norm(M: np.ndarray, win: int) -> np.ndarray:
        x = ndi.uniform_filter1d(M, size=win, axis=0, mode="nearest")
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    X5 = np.hstack([_sm_norm(l2, 5), _sm_norm(l4, 5)]).astype(np.float64)
    X3 = np.hstack([_sm_norm(l2, 3), _sm_norm(l4, 3)]).astype(np.float64)
    mi = np.clip(np.rint(ts / step_m).astype(int), 0, len(X5) - 1)
    lg5 = (X5 @ w_vec + b_val)[mi]
    lg3 = (X3 @ w_vec + b_val)[mi]
    return lg5, lg3


def extract_bleed_features(
    frames: list[Frame],
    vocals_wav: Path,
    no_vocals_wav: Path | None = None,
    *,
    cache_path: Path | None = None,
    use_neural: bool = True,
) -> dict[str, np.ndarray]:
    """Compute per-frame multi-cue bleed features (optionally cached by audio stat + frame count)."""
    n_f = len(frames)
    ts = np.fromiter((f.t for f in frames), dtype=np.float64, count=n_f)
    hz = np.fromiter((f.hz for f in frames), dtype=np.float64, count=n_f)

    voc_stat = vocals_wav.stat()
    acc_exists = bool(no_vocals_wav and no_vocals_wav.is_file())
    acc_stat = no_vocals_wav.stat() if acc_exists and no_vocals_wav is not None else None
    sig = np.array(
        [
            BLEED_CACHE_VERSION,
            n_f,
            voc_stat.st_size,
            int(voc_stat.st_mtime),
            acc_stat.st_size if acc_stat else -1,
            int(acc_stat.st_mtime) if acc_stat else -1,
        ],
        dtype=np.int64,
    )
    if cache_path is not None and cache_path.is_file():
        try:
            z = np.load(cache_path)
            if "sig" in z and np.array_equal(z["sig"], sig):
                return {k: z[k] for k in z.files if k != "sig"}
        except Exception:
            pass

    y = _load_audio_16k(vocals_wav)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    n_t = S.shape[1]
    if n_t == 0 or n_f == 0:
        empty = np.zeros(n_f, dtype=np.float64)
        return {
            "ts": ts, "hz": hz, "rel_sm": empty, "var_sm": np.full(n_f, 30.0),
            "f0_leak_sm": np.full(n_f, -60.0), "mk3_08": empty, "mk3_15": empty,
            "mk3_08_z": empty, "mk3_15_z": empty, "pitch_std": empty, "pstd_1s": empty,
            "gaps_4s": empty, "steady_frac_3s": np.ones(n_f, dtype=np.float64),
        }

    # Vocal loudness grid at 20 ms calibrated to voiced frames (immune to long silences)
    fi = np.clip(np.rint(ts / STEP_S).astype(int), 0, n_t - 1)
    rms_v = np.sqrt(np.mean(S * S, axis=0) + 1e-12)
    db_v = 20.0 * np.log10(rms_v + 1e-12)
    p95_v = float(np.percentile(db_v[fi], 95))
    rel20 = db_v - p95_v
    rel20_sm = ndi.uniform_filter1d(rel20, size=31, mode="nearest")  # 0.62 s
    rel_sm = rel20_sm[fi]

    # Static MFCC[1..19] + 7-band spectral contrast = 26 dims
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S * S, sr=SR, n_mels=64))
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=20)[1:]  # (19, T)
    contrast = librosa.feature.spectral_contrast(S=S, sr=SR, n_bands=6, fmin=100.0)  # (7, T)
    feats = np.vstack([mfcc, contrast]).astype(np.float64)  # (26, T)

    # Self-enroll K=3 vocal-register clusters on voiced frames covering both calm Vilambit
    # and loud Drut singing (top 65% of voiced frames, floor -14 dB, trimmed of farthest 25%).
    voiced_20 = np.zeros(n_t, dtype=bool)
    voiced_20[fi] = True
    enr_floor = max(-14.0, float(np.percentile(rel20[voiced_20], 35)))
    loud = voiced_20 & (rel20 >= enr_floor)
    if loud.sum() < 400:
        loud = voiced_20
    if loud.sum() < 100:
        loud = rel20 > float(np.percentile(rel20, 60))

    X = feats[:, loud].T
    mu0 = X.mean(axis=0)
    sd0 = X.std(axis=0) + 1e-6
    Xn = (X - mu0) / sd0
    cov0 = np.cov(Xn.T) + np.eye(Xn.shape[1]) * 0.25
    inv0 = np.linalg.inv(cov0)
    d0 = np.einsum("ij,jk,ik->i", Xn, inv0, Xn)
    Xn_clean = Xn[d0 < np.percentile(d0, 75)]
    if len(Xn_clean) < 60:
        Xn_clean = Xn

    clusters: list[tuple[np.ndarray, np.ndarray]] = []
    if len(Xn_clean) >= 300:
        rng = np.random.default_rng(0)
        sub = Xn_clean[:: max(1, len(Xn_clean) // 4000)]
        try:
            centroids, _ = kmeans2(sub, 3, minit="++", iter=20, rng=rng)
            labels = np.linalg.norm(Xn_clean[:, None, :] - centroids[None, :, :], axis=2).argmin(axis=1)
            for k in range(3):
                pts = Xn_clean[labels == k]
                if len(pts) < max(80, int(0.08 * len(Xn_clean))):
                    continue
                muk = pts.mean(axis=0)
                invk = np.linalg.inv(np.cov(pts.T) + np.eye(pts.shape[1]) * 0.35)
                clusters.append((muk, invk))
        except Exception:
            clusters = []
    if not clusters:
        clusters.append((Xn_clean.mean(axis=0), np.linalg.inv(np.cov(Xn_clean.T) + np.eye(Xn_clean.shape[1]) * 0.35)))

    act20 = (rel20 > -32.0).astype(np.float64)

    def _score_k3(M: np.ndarray) -> np.ndarray:
        Z = (M.T - mu0) / sd0
        out = np.full(Z.shape[0], np.inf, dtype=np.float64)
        for muk, invk in clusters:
            diff = Z - muk
            dk = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, invk, diff)))
            out = np.minimum(out, dk)
        return out

    mk3_08 = _score_k3(_smooth_active(feats, act20, 41))[fi]   # 0.82 s
    mk3_15 = _score_k3(_smooth_active(feats, act20, 75))[fi]   # 1.50 s
    mk3_08_z = _loudness_adjust_z(mk3_08, rel_sm)
    mk3_15_z = _loudness_adjust_z(mk3_15, rel_sm)

    # Accompaniment stem cues (harmonic leakage at f0,2f0,3f0 + vocal-to-acc RMS ratio)
    if acc_exists and no_vocals_wav is not None:
        ya = _load_audio_16k(no_vocals_wav)
        Sa = np.abs(librosa.stft(ya, n_fft=N_FFT, hop_length=HOP))
        n_a = min(n_t, Sa.shape[1])
        rms_a = np.sqrt(np.mean(Sa[:, :n_a] * Sa[:, :n_a], axis=0) + 1e-12)
        db_a = 20.0 * np.log10(rms_a + 1e-12)
        var20 = db_v[:n_a] - db_a
        var20_sm = ndi.uniform_filter1d(var20, size=31, mode="nearest")
        fi_a = np.clip(fi, 0, n_a - 1)
        var_sm = var20_sm[fi_a]

        voc_f0_db = _harmonic_energy_db(S[:, :n_a], fi_a, hz)
        acc_f0_db = _harmonic_energy_db(Sa[:, :n_a], fi_a, hz)
        f0_leak = acc_f0_db - voc_f0_db
        # Smooth f0_leak over +/-0.3s in time (not raw frame index, in case of gaps)
        lo_l = np.searchsorted(ts, ts - 0.30, side="left")
        hi_l = np.searchsorted(ts, ts + 0.30, side="right")
        cs_lk = np.concatenate([[0.0], np.cumsum(f0_leak)])
        f0_leak_sm = (cs_lk[hi_l] - cs_lk[lo_l]) / np.maximum(1, hi_l - lo_l)
    else:
        var_sm = np.full(n_f, 30.0, dtype=np.float64)
        f0_leak_sm = np.full(n_f, -60.0, dtype=np.float64)

    # Pitch-trajectory features (for speech & mechanical drone cues)
    cents = 1200.0 * np.log2(np.maximum(hz, 40.0) / 100.0)
    dt = np.diff(ts, prepend=ts[0] - 0.01)
    dc = np.abs(np.diff(cents, prepend=cents[0]))
    valid_step = (dt > 0.005) & (dt < 0.03)
    slope = np.where(valid_step, dc / np.maximum(dt, 0.01), np.nan)

    cs_c = np.concatenate([[0.0], np.cumsum(cents)])
    cs_c2 = np.concatenate([[0.0], np.cumsum(cents * cents)])

    def _window_std(half_s: float) -> np.ndarray:
        lo = np.searchsorted(ts, ts - half_s, side="left")
        hi = np.searchsorted(ts, ts + half_s, side="right")
        cnt = np.maximum(1, hi - lo)
        mean = (cs_c[hi] - cs_c[lo]) / cnt
        var = np.maximum(0.0, (cs_c2[hi] - cs_c2[lo]) / cnt - mean * mean)
        return np.sqrt(var)

    pitch_std = _window_std(0.40)   # 0.8 s window
    pstd_1s = _window_std(0.50)     # 1.0 s window

    gap_times = ts[np.where(dt >= 0.06)[0]]
    glo = np.searchsorted(gap_times, ts - 2.0, side="left")
    ghi = np.searchsorted(gap_times, ts + 2.0, side="right")
    gaps_4s = (ghi - glo).astype(np.float64)

    lo3 = np.searchsorted(ts, ts - 1.5, side="left")
    hi3 = np.searchsorted(ts, ts + 1.5, side="right")
    is_steady = (valid_step & (slope < 350.0)).astype(np.float64)
    cs_st = np.concatenate([[0.0], np.cumsum(is_steady)])
    steady_frac_3s = (cs_st[hi3] - cs_st[lo3]) / np.maximum(1, hi3 - lo3)

    result = {
        "ts": ts,
        "hz": hz,
        "rel_sm": rel_sm,
        "var_sm": var_sm,
        "f0_leak_sm": f0_leak_sm,
        "mk3_08": mk3_08,
        "mk3_15": mk3_15,
        "mk3_08_z": mk3_08_z,
        "mk3_15_z": mk3_15_z,
        "pitch_std": pitch_std,
        "pstd_1s": pstd_1s,
        "gaps_4s": gaps_4s,
        "steady_frac_3s": steady_frac_3s,
    }
    if use_neural:
        embed_cache = None
        if cache_path is not None and cache_path.name.endswith("_bleed_prod.npz"):
            embed_cache = cache_path.with_name(cache_path.name.replace("_bleed_prod.npz", "_mms_l24.npz"))
        logits = extract_neural_bleed_logits(y, ts, embed_cache_path=embed_cache)
        if logits is not None:
            lg5, lg3 = logits
            result["nn_lg5"] = lg5
            result["nn_lg3"] = lg3
            result["nn_c5"] = _center_z(lg5, rel_sm, iqr_floor=0.85)
            result["nn_c3"] = _center_z(lg3, rel_sm, iqr_floor=0.85)
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, sig=sig, **result)
        except Exception:
            pass
    return result


def _expand_drop_runs(
    ts: np.ndarray,
    drop_seed: np.ndarray,
    expand_cond: np.ndarray,
    *,
    min_run_s: float = 0.35,
    gap_bridge_s: float = 0.30,
    strong_voice: np.ndarray | None = None,
    attach_max_s: float = 0.0,
) -> np.ndarray:
    """Hysteresis expansion + run-length filter + phrase-attachment guard on drop mask."""
    n = len(ts)
    if n == 0 or not np.any(drop_seed):
        return np.zeros(n, dtype=bool)
    idx = np.where(drop_seed)[0]
    mask = drop_seed.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if b > a + 1 and ts[b] - ts[a] <= gap_bridge_s and np.all(expand_cond[a + 1 : b]):
            mask[a + 1 : b] = True
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1] and ts[j + 1] - ts[j] <= gap_bridge_s:
            j += 1
        if ts[j] - ts[i] >= min_run_s:
            l = i
            while l > 0 and expand_cond[l - 1] and ts[l] - ts[l - 1] <= 0.25:
                l -= 1
            r = j
            while r + 1 < n and expand_cond[r + 1] and ts[r + 1] - ts[r] <= 0.25:
                r += 1
            dur = ts[r] - ts[l]
            if attach_max_s > 0.0 and strong_voice is not None and dur < attach_max_s:
                near_l = (l > 0) and (ts[l] - ts[l - 1] <= 0.12) and bool(strong_voice[l - 1])
                near_r = (r + 1 < n) and (ts[r + 1] - ts[r] <= 0.12) and bool(strong_voice[r + 1])
                if near_l or near_r:
                    i = j + 1
                    continue
            out[l : r + 1] = True
        i = j + 1
    return out


def bleed_drop_mask_from_features(feats: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Compute boolean drop mask from pre-extracted per-frame bleed features."""
    ts = feats["ts"]
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=bool), {"total": 0, "dropped": 0, "cues": {}}

    rel_sm = feats["rel_sm"]
    var_sm = feats["var_sm"]
    f0_leak_sm = feats["f0_leak_sm"]
    mk3_08_z = feats["mk3_08_z"]
    mk3_15 = feats["mk3_15"]
    mk3_15_z = feats["mk3_15_z"]
    pitch_std = feats["pitch_std"]
    pstd_1s = feats["pstd_1s"]
    gaps_4s = feats["gaps_4s"]
    steady_frac_3s = feats["steady_frac_3s"]

    strong_08 = (rel_sm > -12.0) & (mk3_08_z < 1.2)
    strong_15 = (rel_sm > -10.0) & (mk3_08_z < 1.0)

    cue_a = _expand_drop_runs(
        ts,
        (f0_leak_sm >= CUE_A_LEAK_DB)
        & (var_sm <= CUE_A_VAR_MAX_DB)
        & (rel_sm <= CUE_A_REL_MAX_DB)
        & (mk3_08_z >= CUE_A_Z08_MIN),
        (f0_leak_sm >= CUE_A_LEAK_DB - 4.0)
        & (var_sm <= CUE_A_VAR_MAX_DB + 3.5)
        & (rel_sm <= CUE_A_REL_MAX_DB + 2.5)
        & (mk3_08_z >= CUE_A_Z08_MIN - 0.4),
        min_run_s=CUE_A_MIN_RUN_S,
        strong_voice=strong_08,
        attach_max_s=CUE_A_ATTACH_MAX_S,
    )

    cue_b = _expand_drop_runs(
        ts,
        (mk3_15_z >= CUE_B_Z15_MIN) & (mk3_15 >= CUE_B_M15_MIN) & (rel_sm <= CUE_B_REL_MAX_DB),
        (mk3_15_z >= CUE_B_EXP_Z15_MIN)
        & (mk3_08_z >= CUE_B_EXP_Z08_MIN)
        & (mk3_15 >= CUE_B_M15_MIN - 1.0)
        & (rel_sm <= CUE_B_REL_MAX_DB + 2.0),
        min_run_s=CUE_B_MIN_RUN_S,
        gap_bridge_s=CUE_B_GAP_BRIDGE_S,
        strong_voice=strong_15,
        attach_max_s=CUE_B_ATTACH_MAX_S,
    )

    cue_c = _expand_drop_runs(
        ts,
        (gaps_4s >= CUE_C_GAPS_4S_MIN)
        & (pitch_std >= CUE_C_PSTD_MIN)
        & (steady_frac_3s <= CUE_C_STEADY_MAX)
        & (mk3_15 >= CUE_C_M15_MIN)
        & (mk3_15_z >= CUE_C_Z15_MIN),
        (gaps_4s >= CUE_C_GAPS_4S_MIN - 2.5)
        & (pitch_std >= CUE_C_PSTD_MIN - 35.0)
        & (steady_frac_3s <= CUE_C_STEADY_MAX + 0.07)
        & (mk3_15 >= CUE_C_M15_MIN - 0.7),
        min_run_s=CUE_C_MIN_RUN_S,
        gap_bridge_s=CUE_C_GAP_BRIDGE_S,
    )

    cue_d = np.zeros(n, dtype=bool)
    if "nn_c5" in feats and "nn_lg5" in feats and "nn_c3" in feats and "nn_lg3" in feats:
        nn_c5 = feats["nn_c5"]
        nn_lg5 = feats["nn_lg5"]
        nn_c3 = feats["nn_c3"]
        nn_lg3 = feats["nn_lg3"]
        strong_nn = (rel_sm > -10.0) & (nn_c3 < 1.2)
        cue_d = _expand_drop_runs(
            ts,
            (nn_c5 >= CUE_D_NN_C5_MIN) & (nn_lg5 >= CUE_D_NN_LG5_MIN) & (rel_sm <= CUE_D_NN_REL_MAX_DB),
            (nn_c3 >= CUE_D_NN_EXP_C3_MIN) & (nn_lg3 >= CUE_D_NN_EXP_LG3_MIN) & (rel_sm <= CUE_D_NN_REL_MAX_DB + 2.0),
            min_run_s=CUE_D_NN_MIN_RUN_S,
            gap_bridge_s=CUE_D_NN_GAP_BRIDGE_S,
            strong_voice=strong_nn,
            attach_max_s=CUE_D_NN_ATTACH_MAX_S,
        )

    drop = cue_a | cue_b | cue_c | cue_d
    meta = {
        "total": n,
        "dropped": int(drop.sum()),
        "kept": int((~drop).sum()),
        "cues": {
            "accompaniment_leak": int(cue_a.sum()),
            "timbre_outlier": int(cue_b.sum()),
            "speech": int(cue_c.sum()),
            "neural_probe": int(cue_d.sum()),
        },
    }
    return drop, meta


def filter_bleed_frames(
    frames: list[Frame],
    vocals_wav: Path,
    no_vocals_wav: Path | None = None,
    *,
    cache_path: Path | None = None,
    use_neural: bool = True,
) -> tuple[list[Frame], dict]:
    """Automatically drop high-confidence non-singing bleed frames while protecting soft singing."""
    if len(frames) < 200 or not vocals_wav.is_file():
        return frames, {"total": len(frames), "dropped": 0, "kept": len(frames), "skipped": True}
    acc = no_vocals_wav if no_vocals_wav is not None else vocals_wav.with_name("no_vocals.wav")
    feats = extract_bleed_features(
        frames,
        vocals_wav,
        acc if acc.is_file() else None,
        cache_path=cache_path,
        use_neural=use_neural,
    )
    drop, meta = bleed_drop_mask_from_features(feats)
    if meta["dropped"] == 0:
        return frames, meta
    kept = [f for f, d in zip(frames, drop) if not d]
    return kept, meta


# ---- Legacy non-destructive CLI helpers (retained for inspection) ----

def extract_features(vocals_wav: Path) -> tuple[np.ndarray, np.ndarray, float]:
    y = _load_audio_16k(vocals_wav)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP)
    dmfcc = librosa.feature.delta(mfcc)
    flat = librosa.feature.spectral_flatness(y=y, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    db = 20.0 * np.log10(rms + 1e-9)
    p95 = float(np.percentile(db, 95))
    feats = np.vstack([mfcc[1:], dmfcc[1:], flat * 10.0, zcr * 10.0])  # (40, T)
    return feats, db - p95, STEP_S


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
