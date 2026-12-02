"""Pitch track: TorchFCPE when installed, then CREPE, else librosa pYIN."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _write_csv(path: Path, times: np.ndarray, freqs: np.ndarray, conf: np.ndarray) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "frequency", "confidence"])
        for t, hz, c in zip(times, freqs, conf):
            if not np.isfinite(hz) or hz <= 0:
                w.writerow([f"{t:.4f}", 0.0, 0.0])
            else:
                w.writerow([f"{t:.4f}", f"{hz:.4f}", f"{float(c):.4f}"])


def extract_fcpe(
    wav_path: Path,
    out_csv: Path,
    sr: int = 16000,
    hop: int = 160,
    threshold: float = 0.015,
    chunk_s: float = 60.0,
    pad_s: float = 1.0,
) -> Path:
    """Fast Conformer vocal F0 (TorchFCPE) in overlapped 60 s chunks on MPS/CUDA/CPU."""
    import librosa
    import torch
    import torchfcpe

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    y, file_sr = librosa.load(wav_path, sr=sr, mono=True)
    model = torchfcpe.spawn_bundled_infer_model(device=device)
    n_total = len(y)
    all_hz: list[np.ndarray] = []
    all_cf: list[np.ndarray] = []
    pos = 0
    with torch.no_grad():
        while pos < n_total:
            end = min(n_total, pos + int(chunk_s * file_sr))
            c0 = max(0, pos - int(pad_s * file_sr))
            c1 = min(n_total, end + int(pad_s * file_sr))
            seg = torch.from_numpy(y[c0:c1]).float().unsqueeze(0).unsqueeze(-1).to(device)
            n_frames = max(1, int(round((c1 - c0) / hop)))
            f0, uv = model.infer(
                seg,
                sr=file_sr,
                decoder_mode="local_argmax",
                threshold=threshold,
                f0_min=55.0,
                f0_max=1100.0,
                interp_uv=False,
                output_interp_target_length=n_frames,
                retur_uv=True,
            )
            f0_np = f0.squeeze().detach().cpu().numpy()
            uv_np = uv.squeeze().detach().cpu().numpy()
            f_start = int(round((pos - c0) / hop))
            f_len = int(round((end - pos) / hop))
            f0_sl = f0_np[f_start : f_start + f_len]
            uv_sl = uv_np[f_start : f_start + f_len]
            voiced = (f0_sl > 50.0) & (uv_sl < 0.5)
            all_hz.append(np.where(voiced, f0_sl, 0.0))
            all_cf.append(np.where(voiced, 0.90, 0.0))
            pos = end
    hz = np.concatenate(all_hz) if all_hz else np.empty((0,), dtype=np.float32)
    cf = np.concatenate(all_cf) if all_cf else np.empty((0,), dtype=np.float32)
    times = np.arange(len(hz), dtype=np.float64) * (hop / file_sr)
    _write_csv(out_csv, times, hz, cf)
    return out_csv


def extract_pyin(wav_path: Path, out_csv: Path, sr: int = 16000, hop: int = 160) -> Path:
    import librosa

    y, file_sr = librosa.load(wav_path, sr=sr, mono=True)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=file_sr,
        hop_length=hop,
        fill_na=0.0,
    )
    times = librosa.times_like(f0, sr=file_sr, hop_length=hop)
    conf = np.where(voiced_flag, np.clip(voiced_prob, 0, 1), 0.0)
    conf = np.nan_to_num(conf, nan=0.0)
    _write_csv(out_csv, times, np.nan_to_num(f0, nan=0.0), conf)
    return out_csv


def extract_crepe(wav_path: Path, out_csv: Path) -> Path:
    import crepe
    import librosa

    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    time, frequency, confidence, _ = crepe.predict(
        y, sr, model_capacity="full", viterbi=True, step_size=10, verbose=0
    )
    _write_csv(out_csv, time, frequency, confidence)
    return out_csv


def extract_f0(wav_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    used: list[str] = []
    errors: dict[str, str] = {}
    primary: Path | None = None

    for name, fname, fn in (
        ("fcpe", "f0_fcpe.csv", extract_fcpe),
        ("crepe", "f0_crepe.csv", extract_crepe),
        ("pyin", "f0_pyin.csv", extract_pyin),
    ):
        csv_path = out_dir / fname
        try:
            fn(wav_path, csv_path)
            used.append(name)
            primary = csv_path
            break
        except Exception as exc:
            errors[name] = str(exc)

    if primary is None:
        raise RuntimeError(f"All pitch trackers failed: {errors}")

    return {
        "primary_csv": str(primary),
        "trackers": used,
        **({"errors": errors} if errors else {}),
    }
