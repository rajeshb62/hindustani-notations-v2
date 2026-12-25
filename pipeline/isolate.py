"""Vocal / accompaniment split.

Default: MelBand RoFormer "bleedless" (audio-separator), overlap 2. On the
Desh clip with listener-labelled stretches it put the voice at -25 dB, the
no-voice stretch at digital silence and the harmonium at -88 dB in the voice
stem. htdemucs, the previous default, did the opposite there: singing -74 dB
(lost to the accompaniment) and harmonium -30 dB (leaked into the voice).
Overlap 2 instead of the default 8 is ~3x faster with the same separation
(voice stems differ by -33 dB). Falls back to htdemucs, then to the mix.

work/separation.json records which model made the stems, so a cached stem
from an older model is replaced rather than reused.

Memory: on an 8 GB Mac a whole 47-minute side does not fit, so it swaps (46-80 s
per step, an estimated 9-13 h). Machines with under 12 GB therefore separate in
10-minute pieces (~16 min each), joined end to end without a crossfade. Two
separators at once slow each other down, so only one runs at a time per user,
across worktrees; the next one waits. SEPARATOR_CHUNK_SECONDS overrides the
piece length (0 = whole file).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROFORMER = "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt"
ROFORMER_OVERLAP = 2
SMALL_RAM_BYTES = 12 * 1024**3
SMALL_RAM_CHUNK_SECONDS = 600
LOCK_PATH = Path(tempfile.gettempdir()) / "hindustani-separator.lock"


def _ram_bytes() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def chunk_seconds() -> int:
    """Length of the pieces to separate in; 0 means the whole file at once."""
    override = os.environ.get("SEPARATOR_CHUNK_SECONDS")
    if override is not None:
        return max(0, int(override))
    return SMALL_RAM_CHUNK_SECONDS if _ram_bytes() < SMALL_RAM_BYTES else 0


@contextlib.contextmanager
def _one_separator_at_a_time():
    """Wait for any other separation by this user. The OS drops the lock if the holder dies."""
    with open(LOCK_PATH, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another voice separation is running; waiting for it to finish", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _roformer(audio: Path, out_dir: Path, vocals: Path, other: Path) -> None:
    tmp = out_dir / "roformer"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    exe = Path(sys.executable).with_name("audio-separator")
    cmd = [str(exe), str(audio), "-m", ROFORMER, "--mdxc_overlap", str(ROFORMER_OVERLAP),
           "--output_dir", str(tmp), "--output_format", "WAV"]
    if chunk := chunk_seconds():
        cmd += ["--chunk_duration", str(chunk)]  # ignored for files shorter than this
    subprocess.run(cmd, check=True)
    v = next(tmp.glob("*(vocals)*.wav"))
    o = next(tmp.glob("*(other)*.wav"))
    shutil.move(v, vocals)
    shutil.move(o, other)
    shutil.rmtree(tmp, ignore_errors=True)


def _demucs(audio: Path, out_dir: Path, vocals: Path, other: Path) -> None:
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
           "-o", str(out_dir / "demucs"), str(audio)]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        # Apple MPS rejects htdemucs on long tracks ("Output channels >
        # 65536 not supported"); CPU is slower but works.
        print("demucs failed on the default device; retrying on CPU", file=sys.stderr)
        subprocess.run(cmd[:3] + ["-d", "cpu"] + cmd[3:], check=True)
    stem_root = out_dir / "demucs" / "htdemucs" / audio.stem
    shutil.copy2(stem_root / "vocals.wav", vocals)
    shutil.copy2(stem_root / "no_vocals.wav", other)


def isolate(audio: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals = out_dir / "vocals.wav"
    other = out_dir / "no_vocals.wav"
    marker = out_dir / "separation.json"
    want = f"{ROFORMER}@overlap{ROFORMER_OVERLAP}"
    if vocals.exists() and other.exists() and marker.exists():
        done = json.loads(marker.read_text())
        if done.get("model") == want:
            return {"vocals": str(vocals), "no_vocals": str(other), "skipped": True, **done}

    for name, fn, model in (("roformer", _roformer, want), ("demucs", _demucs, "htdemucs")):
        try:
            with _one_separator_at_a_time():
                fn(audio, out_dir, vocals, other)
        except (subprocess.CalledProcessError, FileNotFoundError, StopIteration) as exc:
            print(f"{name} separation failed: {exc}", file=sys.stderr)
            continue
        info = {"model": model, "separator": name}
        if name == "roformer" and chunk_seconds():
            info["chunk_duration_s"] = chunk_seconds()
        marker.write_text(json.dumps(info))
        return {"vocals": str(vocals), "no_vocals": str(other), "skipped": False,
                "demucs": name == "demucs", **info}

    # Last resort: treat the mix as vocals. Sa detection will use the mix too.
    shutil.copy2(audio, vocals)
    shutil.copy2(audio, other)
    marker.write_text(json.dumps({"model": "mix", "separator": "none"}))
    return {"vocals": str(vocals), "no_vocals": str(other), "skipped": False,
            "separator": "none", "note": "No separator worked; using the mix for both stems."}
