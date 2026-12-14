#!/usr/bin/env python3
"""Build and cache a continuous phonetic roll (data/<slug>/work/phonetic_roll.npz).

Runs torchaudio's multilingual MMS_FA acoustic model once across the entire vocal stem
(work/vocals.wav) in overlapping 12-second chunks and stores frame-level (~50 Hz)
character log-probabilities, vocal loudness, phonetic activity, and continuous
utterance spans.

Downstream Sam auditing, mukhda discovery, and bandish alignment operate directly
on this cached roll in milliseconds (no audio re-reading or neural-net re-runs):
  - spot_phrase_on_roll(): exact MMS_FA forced alignment with wildcard '*' padding
  - scan_section_for_phrase(): blind whole-section scanning for any mukhda/sthayi line
  - build_phonetic_mukhda_curve(): lyric-free cycle-fraction phonetic self-similarity
  - discover_phonetic_repeats(): lyric-free repeating phrase discovery

Usage:
    .venv/bin/python -m pipeline.phonetic_roll shuddh-kalyan-amit-mukherjee
    .venv/bin/python -m pipeline.phonetic_roll shuddh-kalyan-amit-mukherjee --force
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import soundfile as sf

from .run import DATA

CHUNK_S = 10.0  # interior stride per chunk (with 1.0 s pad each side => 12.0 s <= Apple MPS limit)
PAD_S = 1.0
_ALIGNER_CACHE: dict[str, object] = {}


def clean_words(text: str) -> list[str]:
    """Normalize romanized sahitya text to MMS_FA lowercase ASCII word tokens."""
    s = text.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    return [w for w in s.split() if w]


def _get_tokenizer_aligner():
    if "tok" not in _ALIGNER_CACHE:
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        _ALIGNER_CACHE["tok"] = bundle.get_tokenizer()
        _ALIGNER_CACHE["al"] = bundle.get_aligner()
    return _ALIGNER_CACHE["tok"], _ALIGNER_CACHE["al"]


def _read_16k_mono(wav_path: Path, target_sr: int = 16000) -> tuple[np.ndarray, float]:
    info = sf.info(str(wav_path))
    dur = float(info.frames) / float(info.samplerate)
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(wav_path),
                "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
            ],
            check=True,
            capture_output=True,
        )
        y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return y, len(y) / float(target_sr)
    except Exception:
        import torch
        import torchaudio

        y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != target_sr:
            y = torchaudio.functional.resample(torch.from_numpy(y), sr, target_sr).numpy()
        return y.astype(np.float32), dur


def _extract_utterances(
    vocal_rms: np.ndarray,
    speech_act: np.ndarray,
    fps: float,
    *,
    min_gap_s: float = 0.35,
    min_dur_s: float = 0.25,
) -> np.ndarray:
    """Segment continuous vocal utterance intervals [start_s, end_s]."""
    n = len(vocal_rms)
    if n < 5:
        return np.zeros((0, 2), dtype=np.float32)
    # Active when vocal RMS is well above noise floor or phonetic non-blank is active
    ref = float(np.percentile(vocal_rms, 90)) + 1e-6
    active = (vocal_rms >= 0.08 * ref) | ((vocal_rms >= 0.03 * ref) & (speech_act >= 0.25))
    # Close short intra-phrase gaps (< min_gap_s)
    gap_n = max(1, int(round(min_gap_s * fps)))
    closed = ndi.binary_closing(active, structure=np.ones(gap_n, dtype=bool))
    # Find runs
    pad = np.concatenate([[False], closed, [False]])
    starts = np.where(~pad[:-1] & pad[1:])[0]
    ends = np.where(pad[:-1] & ~pad[1:])[0]
    rows = []
    for s, e in zip(starts, ends):
        t0, t1 = s / fps, e / fps
        if t1 - t0 >= min_dur_s:
            rows.append((round(t0, 3), round(t1, 3)))
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 2), dtype=np.float32)


def build_phonetic_roll(
    wav_path: Path,
    out_path: Path | None = None,
    *,
    force: bool = False,
    model_ctx: tuple | None = None,
) -> dict:
    """Extract (or load cached) continuous ~50 Hz phonetic roll from work/vocals.wav."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing vocal stem: {wav_path}")
    stat = wav_path.stat()
    if out_path is not None and not force and out_path.is_file():
        try:
            z = np.load(out_path, allow_pickle=False)
            if (
                int(z["wav_size"]) == stat.st_size
                and abs(float(z["wav_mtime"]) - stat.st_mtime) < 1.0
            ):
                return {
                    k: (float(z[k]) if z[k].ndim == 0 else z[k])
                    for k in z.files
                }
        except Exception:
            pass

    import torch
    import torchaudio

    if model_ctx is None:
        bundle = torchaudio.pipelines.MMS_FA
        target_sr = int(bundle.sample_rate)
        labels = np.array(bundle.get_labels(star=None), dtype="<U4")
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        model = bundle.get_model(with_star=False).to(device)
        model.eval()
    else:
        bundle, device, model, labels = model_ctx
        target_sr = int(bundle.sample_rate)

    y, dur = _read_16k_mono(wav_path, target_sr=target_sr)
    n_samples = len(y)
    # MMS_FA stride is 320 samples (20 ms at 16 kHz => exactly 50.0 Hz)
    hop_samples = 320
    fps = target_sr / float(hop_samples)
    n_total_frames = max(1, int(np.ceil(n_samples / hop_samples)))

    # Initialize log_probs to pure blank (log(1)=0 on col 0, -15 elsewhere)
    n_cls = len(labels)
    log_probs = np.full((n_total_frames, n_cls), -15.0, dtype=np.float16)
    log_probs[:, 0] = 0.0

    # 50 Hz vocal RMS
    n_pad_rms = n_total_frames * hop_samples - n_samples
    y_pad = np.pad(y, (0, max(0, n_pad_rms))) if n_pad_rms > 0 else y[: n_total_frames * hop_samples]
    vocal_rms = np.sqrt(np.mean(y_pad.reshape(n_total_frames, hop_samples) ** 2, axis=1)).astype(np.float32)

    chunk_n = int(round(CHUNK_S * target_sr))
    pad_n = int(round(PAD_S * target_sr))
    min_n = int(round(0.35 * target_sr))

    i_cur = 0
    while i_cur < n_samples:
        i_end = min(n_samples, i_cur + chunk_n)
        w0 = max(0, i_cur - pad_n)
        w1 = min(n_samples, i_end + pad_n)
        if w1 - w0 < min_n:
            break
        seg = y[w0:w1]
        # Skip near-silent chunks to save time
        if float(np.sqrt(np.mean(seg * seg))) >= 0.004:
            wf = torch.from_numpy(seg).unsqueeze(0).to(device)
            with torch.inference_mode():
                em, _ = model(wf)
                em_np = em[0].cpu().numpy()  # (T_em, 28)
            # Map interior [i_cur, i_end) cleanly onto frame indices [f0, f1)
            t_w0 = w0 / float(target_sr)
            t_w_dur = (w1 - w0) / float(target_sr)
            em_fps = em_np.shape[0] / max(1e-6, t_w_dur)
            f_out0 = int(round((i_cur / float(target_sr)) * fps))
            f_out1 = min(n_total_frames, int(round((i_end / float(target_sr)) * fps)))
            if f_out1 > f_out0:
                ts_out = (np.arange(f_out0, f_out1, dtype=np.float64) + 0.5) / fps
                em_idx = np.clip(np.round((ts_out - t_w0) * em_fps).astype(int), 0, em_np.shape[0] - 1)
                log_probs[f_out0:f_out1] = em_np[em_idx].astype(np.float16)
        i_cur = i_end

    # Non-blank phonetic activity
    p_blank = np.exp(np.clip(log_probs[:, 0].astype(np.float32), -20.0, 0.0))
    speech_act = np.clip(1.0 - p_blank, 0.0, 1.0).astype(np.float32)
    utterances = _extract_utterances(vocal_rms, speech_act, fps)

    payload = {
        "wav_mtime": np.float64(stat.st_mtime),
        "wav_size": np.int64(stat.st_size),
        "dur": np.float64(dur),
        "fps": np.float64(fps),
        "labels": labels,
        "log_probs": log_probs,
        "vocal_rms": vocal_rms,
        "speech_act": speech_act,
        "utterances": utterances,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **payload)

    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in payload.items()}


def phonetic_roll_path(rec_dir: Path) -> Path:
    """Resolve phonetic_roll.npz alongside the real vocals.wav so worktrees share one cache."""
    local = rec_dir / "work" / "phonetic_roll.npz"
    if local.is_file() and not local.is_symlink():
        return local
    wav = rec_dir / "work" / "vocals.wav"
    if wav.is_symlink():
        return wav.resolve().parent / "phonetic_roll.npz"
    return local


def load_phonetic_roll(slug: str, *, force: bool = False, model_ctx: tuple | None = None) -> dict:
    d = DATA / slug
    return build_phonetic_roll(
        d / "work" / "vocals.wav", phonetic_roll_path(d), force=force, model_ctx=model_ctx
    )


def spot_phrase_on_roll(
    roll: dict,
    t0: float,
    t1: float,
    words: list[str],
    *,
    min_rms: float = 0.005,
    min_dur_s: float = 0.0,
) -> dict | None:
    """Run exact MMS_FA forced alignment with '*' padding directly on the cached phonetic roll."""
    fps = float(roll["fps"])
    lp = roll["log_probs"]
    rms = roll.get("vocal_rms")
    n_tot = lp.shape[0]
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(n_tot, int(round(t1 * fps)))
    min_frames = max(12, int(round(min_dur_s * fps)), len("".join(words)) + 4 if min_dur_s <= 0.0 else 0)
    if i1 - i0 < min_frames or not words:
        return None
    if rms is not None and rms.size >= i1:
        seg_rms = rms[i0:i1].astype(np.float64)
        if float(np.sqrt(np.mean(seg_rms * seg_rms))) < min_rms:
            return None

    import torch

    tok, al = _get_tokenizer_aligner()
    seg = np.asarray(lp[i0:i1], dtype=np.float32)
    # Append wildcard '*' column of zeros (bit-identical to MMS_FA with_star=True)
    if seg.shape[1] == 28:
        em = torch.from_numpy(np.hstack([seg, np.zeros((seg.shape[0], 1), dtype=np.float32)]))
    else:
        em = torch.from_numpy(seg)
    toks = tok(["*"] + words + ["*"])
    n_toks = sum(len(t) for t in toks[1:-1])
    if n_toks == 0 or em.shape[0] < n_toks + 2:
        return None
    try:
        spans = al(em, toks)[1:-1]
    except Exception:
        return None

    actual_t0 = i0 / fps
    word_rows = []
    for w, sp in zip(words, spans):
        if not sp:
            word_rows.append({"word": w, "score": 0.0, "start": None, "end": None, "chars": []})
            continue
        chars = [
            {
                "c": ch,
                "start": round(actual_t0 + s.start / fps, 3),
                "end": round(actual_t0 + s.end / fps, 3),
                "score": round(float(s.score), 3),
            }
            for ch, s in zip(w, sp)
        ]
        word_rows.append({
            "word": w,
            "score": round(float(np.mean([s.score for s in sp])), 3),
            "start": round(actual_t0 + sp[0].start / fps, 3),
            "end": round(actual_t0 + sp[-1].end / fps, 3),
            "chars": chars,
        })
    valid_starts = [r["start"] for r in word_rows if r["start"] is not None]
    valid_ends = [r["end"] for r in word_rows if r["end"] is not None]
    if not valid_starts:
        return None
    return {
        "mean_score": round(float(np.mean([r["score"] for r in word_rows])), 3),
        "start": min(valid_starts),
        "end": max(valid_ends),
        "words": word_rows,
    }


def _in_no_voice(t: float, no_voice: list[tuple[float, float]] | None) -> bool:
    if not no_voice:
        return False
    return any(a <= t <= b for a, b in no_voice)


def scan_section_for_phrase(
    roll: dict,
    start_s: float,
    end_s: float,
    words: list[str],
    *,
    win_s: float = 6.0,
    hop_s: float = 2.0,
    min_score: float = 0.30,
    min_sep_s: float = 3.0,
    no_voice: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Blindly scan [start_s, end_s] on the cached phonetic roll for all hits of `words`."""
    if not words:
        return []
    hits: list[dict] = []
    t = start_s
    while t < end_s - 0.5:
        res = spot_phrase_on_roll(roll, t, min(end_s, t + win_s), words)
        if res is not None and res["mean_score"] >= min_score:
            mid = 0.5 * (res["start"] + res["end"])
            if not _in_no_voice(mid, no_voice):
                strong = sum(1 for w in res["words"] if w["score"] >= 0.25)
                if strong >= max(1, (len(words) + 1) // 2):
                    hits.append(res)
        t += hop_s

    # Non-maximum suppression: merge overlapping detections within min_sep_s keeping highest score
    hits.sort(key=lambda h: h["mean_score"], reverse=True)
    kept: list[dict] = []
    for h in hits:
        if all(abs(h["end"] - k["end"]) >= min_sep_s for k in kept):
            kept.append(h)
    kept.sort(key=lambda h: h["start"])
    return kept


def build_phonetic_mukhda_curve(
    roll: dict,
    grid_t: np.ndarray,
    p_grid: np.ndarray,
    ref_sams: list[float],
    p_ref: float,
    is_slow: bool,
    *,
    no_voice: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Lyric-free cycle-fraction phonetic similarity around Sam (direct counterpart to pitch mukhda curve).

    Uses smoothed non-blank character probabilities from the cached phonetic roll.
    Self-gated: returns zeros if no consistent repeating verbal phrase exists around Sam.
    """
    m_pts = len(grid_t)
    lp = roll["log_probs"]
    fps = float(roll["fps"])
    n_tot = lp.shape[0]
    if n_tot < 20 or not ref_sams or m_pts < 2:
        return np.zeros(m_pts, dtype=np.float64)

    # Gate non-blank character posteriors (cols 1..27) by active speech and subtract
    # the section mean phoneme profile so silent pauses and ubiquitous 'a' vowels do not
    # inflate background cosine similarity and trigger false rejection.
    p_nonblank = 1.0 - np.exp(np.clip(lp[:, 0].astype(np.float32), -10.0, 0.0))
    act_gate = np.clip((p_nonblank - 0.12) / 0.35, 0.0, 1.0).astype(np.float32)
    if "speech_act" in roll:
        sa = roll["speech_act"].astype(np.float32)
        act_gate = act_gate * np.clip((sa - 0.10) / 0.25, 0.0, 1.0)
    probs = np.exp(np.clip(lp[:, 1:].astype(np.float32), -12.0, 0.0)) * act_gate[:, None]  # (N, 27)
    sig_f = max(1.0, (0.12 if is_slow else 0.06) * fps)
    probs_s = ndi.gaussian_filter1d(probs, sigma=sig_f, axis=0)
    # Zero out known no_voice spans
    if no_voice:
        for a, b in no_voice:
            i0 = max(0, int(round(a * fps)))
            i1 = min(n_tot, int(round(b * fps)))
            probs_s[i0:i1] = 0.0

    # Center against section-wide mean phoneme profile so distinctive mukhda syllables stand out
    s_lo = max(0, int(round(float(min(grid_t[0], grid_t[-1])) * fps)))
    s_hi = min(n_tot, int(round(float(max(grid_t[0], grid_t[-1])) * fps)))
    if s_hi > s_lo + 10:
        sec_mean = probs_s[s_lo:s_hi].mean(axis=0, keepdims=True)
        probs_s = probs_s - sec_mean

    w_pre_s = min(4.2, max(1.5, 0.22 * p_ref))
    w_post_s = min(1.2, max(0.35, 0.08 * p_ref))
    f_pre = w_pre_s / max(1e-6, p_ref)
    f_post = w_post_s / max(1e-6, p_ref)
    n_bins = 24 if is_slow else 16
    rel_offs = np.linspace(-f_pre, f_post, n_bins)

    def _sample(ts_arr: np.ndarray, ps_arr: np.ndarray) -> np.ndarray:
        t_mat = ts_arr[:, None] + ps_arr[:, None] * rel_offs[None, :]
        idx = np.clip(np.round(t_mat * fps).astype(np.int32), 0, n_tot - 1)
        # shape (len(ts), n_bins * 27)
        mat = probs_s[idx].reshape(len(ts_arr), -1).astype(np.float64)
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)
        return np.where(nrm > 1e-4, mat / np.maximum(nrm, 1e-4), 0.0)

    asc = grid_t[0] < grid_t[-1]
    gt_s = grid_t if asc else grid_t[::-1]
    pg_s = p_grid if asc else p_grid[::-1]
    ref_ts = np.asarray(ref_sams, dtype=np.float64)
    ref_ps = np.interp(ref_ts, gt_s, pg_s)
    ref_vecs = _sample(ref_ts, ref_ps)
    valid = np.linalg.norm(ref_vecs, axis=1) > 0.5
    ref_vecs = ref_vecs[valid]
    if len(ref_vecs) < 2:
        return np.zeros(m_pts, dtype=np.float64)

    # Cluster consistent phonetic returns (drops wordless aakaar / instrumental cycles)
    if len(ref_vecs) >= 4:
        sim_m = ref_vecs @ ref_vecs.T
        best_cl = None
        best_sc = -1.0
        for i in range(len(ref_vecs)):
            members = np.where(sim_m[i] >= 0.25)[0]
            if len(members) >= 3:
                sc = float(sim_m[i, members].sum())
                if sc > best_sc:
                    best_sc = sc
                    best_cl = members
        if best_cl is None:
            return np.zeros(m_pts, dtype=np.float64)
        tmpl = ref_vecs[best_cl].mean(axis=0)
    else:
        tmpl = ref_vecs.mean(axis=0)
    tnrm = float(np.linalg.norm(tmpl))
    if tnrm < 1e-6:
        return np.zeros(m_pts, dtype=np.float64)
    tmpl /= tnrm

    # Evaluate similarity across grid_t in chunks to keep memory light
    sims = np.zeros(m_pts, dtype=np.float64)
    blk = 2048
    for s0 in range(0, m_pts, blk):
        s1 = min(m_pts, s0 + blk)
        g_vecs = _sample(grid_t[s0:s1], p_grid[s0:s1])
        sims[s0:s1] = np.maximum(0.0, g_vecs @ tmpl)

    p99 = float(np.percentile(sims, 99))
    bg = float(np.mean(sims))
    if p99 < 0.18 or (p99 / (bg + 0.01)) < 3.0:
        return np.zeros(m_pts, dtype=np.float64)

    sims = np.clip(sims / max(0.35, p99), 0.0, 1.0)
    step_s = abs(float(grid_t[1] - grid_t[0]))
    return ndi.gaussian_filter1d(sims, sigma=max(1.0, 0.10 / max(1e-6, step_s)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build persistent continuous phonetic roll (work/phonetic_roll.npz).")
    ap.add_argument("slugs", nargs="+", help="Recording folder name(s) under data/")
    ap.add_argument("--force", action="store_true", help="Recompute even if cache is up to date")
    args = ap.parse_args()
    model_ctx = None
    if len(args.slugs) > 1:
        import torch
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        labels = np.array(bundle.get_labels(star=None), dtype="<U4")
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        model = bundle.get_model(with_star=False).to(device).eval()
        model_ctx = (bundle, device, model, labels)
    for slug in args.slugs:
        roll = load_phonetic_roll(slug, force=args.force, model_ctx=model_ctx)
        p = phonetic_roll_path(DATA / slug)
        mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
        print(
            f"=== {slug}: dur={roll['dur']:.1f}s · {roll['log_probs'].shape} @ {roll['fps']:.1f} Hz · "
            f"{len(roll['utterances'])} utterances · {mb:.2f} MB ===",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
