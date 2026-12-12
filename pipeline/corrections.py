"""Listener corrections: what a listener heard, applied to the transcription.

data/<slug>/corrections.json is curated by hand from that recording's
feedback.json (only entries that clearly say what is there):

- no_voice: ranges with no singer (sarangi/harmonium/tanpura only). Pitch
  frames there are dropped before notes are formed, so neither notes nor the
  pitch curve play. Automatic detection of these was tried and parked: timbre
  embeddings and accompaniment-overlap both flagged soft singing under loud
  accompaniment as "no voice".
- drop_notes: specific notes the listener heard as not the singer's (e.g. a
  Sa' between Pa's that coincides with a tabla stroke). Removed after
  transcription and audited in removed_notes with reason "listener".
- sahitya: ranges where the listener hears words (bandish text), not sargam.
  Used by analyze_performance so no Sargam phase is formed there.
- sargam: ranges where the listener hears swara names (sargam / sargam taans),
  including slow vilambit sargam below detect_phases's fast-sargam note-rate
  threshold. Used by analyze_performance to label non-sahitya voiced stretches
  as Sargam while preserving faster Taan / Taar Saptak runs.
- tihai: listener-confirmed tihais missed by detect_tihais (e.g. a bol tihai
  that lands on the mukhda pickup before Sam rather than squarely on Sam).
  Merged into expression.json by analyze_performance.
- voice_in_accompaniment: ranges where the listener hears the singer right
  through, but the vocal stem has gaps because the separator put the voice in
  no_vocals.wav (a very low voice sitting on the tanpura's mandra Sa: Yaman
  5:56-6:00 is digital silence in vocals.wav). Inside these ranges only, gaps in
  the vocal pitch track are filled, in order: (1) raw pitch frames the loudness
  filter dropped (work/f0_crepe.csv, confident and within a fifth of the voice),
  (2) pitch read from no_vocals.wav, searched within a fifth of the voice on
  either side of the gap, (3) a gap of at most 1 s with the same note (within
  50 cents) on both sides is held at that pitch, at low confidence: the listener
  heard the note held through it. Never done automatically: elsewhere the
  tanpura drone would be read as singing.
"""

from __future__ import annotations

import json
from pathlib import Path


def load(perf_dir: Path) -> dict:
    p = perf_dir / "corrections.json"
    return json.loads(p.read_text()) if p.exists() else {"no_voice": [], "drop_notes": []}


def drop_no_voice(frames: list, corr: dict) -> list:
    spans = [(c["start"], c["end"]) for c in corr.get("no_voice", [])]
    return [f for f in frames if not any(a <= f.t < b for a, b in spans)]


RECOVER_GAP_S = 0.05  # a hole in the vocal pitch track at least this long is filled
RECOVER_CONTEXT_S = 1.5  # voice either side of a gap that sets the pitch search range
RECOVER_RANGE_ST = 7  # search within +/- a fifth of that voice


RECOVER_RAW_CONF = 0.5  # raw pitch frames restored only at this confidence or more
BRIDGE_MAX_S = 1.0  # a held note bridged across a gap at most this long
BRIDGE_CENTS = 50.0  # ...when the pitch either side is this close


def _gaps(frames: list, a: float, b: float) -> list[tuple[float, float]]:
    edges = [a] + sorted(f.t for f in frames if a <= f.t <= b) + [b]
    return [(x, y) for x, y in zip(edges, edges[1:]) if y - x >= RECOVER_GAP_S]


def _ref_hz(frames: list, g0: float, g1: float) -> float | None:
    import numpy as np
    near = [f.hz for f in frames if g0 - RECOVER_CONTEXT_S <= f.t <= g1 + RECOVER_CONTEXT_S and not (g0 < f.t < g1)]
    return float(np.median(near)) if near else None


def recover_voice(frames: list, corr: dict, no_vocals_wav: Path, raw_f0_csv: Path | None = None) -> list:
    """Fill gaps in the vocal pitch frames inside listener-marked
    `voice_in_accompaniment` ranges (see the module docstring)."""
    spans = [(float(c["start"]), float(c["end"])) for c in corr.get("voice_in_accompaniment", [])]
    if not spans or not frames:
        return frames
    import math

    from .transcribe import Frame

    step = 0.01
    raw_f0_csv = Path(raw_f0_csv) if raw_f0_csv else Path(no_vocals_wav).with_name("f0_crepe.csv")
    if raw_f0_csv.is_file():
        import csv
        raw = []
        with raw_f0_csv.open() as fh:
            for row in csv.DictReader(fh):
                t, hz, c = float(row["time"]), float(row["frequency"]), float(row["confidence"])
                if c >= RECOVER_RAW_CONF and hz > 50 and any(a <= t <= b for a, b in spans):
                    raw.append(Frame(round(t, 4), hz, round(c * 0.8, 4)))
        extra = []
        for a, b in spans:
            for g0, g1 in _gaps(frames, a, b):
                ref = _ref_hz(frames, g0, g1)
                if ref is None:
                    continue
                extra += [f for f in raw if g0 < f.t < g1 and abs(1200 * math.log2(f.hz / ref)) <= RECOVER_RANGE_ST * 100]
        frames = sorted(frames + extra, key=lambda f: f.t)
    if Path(no_vocals_wav).is_file():
        frames = _from_accompaniment(frames, spans, Path(no_vocals_wav), step)
    bridged = []
    for a, b in spans:
        for g0, g1 in _gaps(frames, a, b):
            if g1 - g0 > BRIDGE_MAX_S or g0 <= a or g1 >= b:
                continue
            left = [f for f in frames if g0 - 0.15 <= f.t <= g0]
            right = [f for f in frames if g1 <= f.t <= g1 + 0.15]
            if not left or not right:
                continue
            hl = sorted(f.hz for f in left)[len(left) // 2]
            hr = sorted(f.hz for f in right)[len(right) // 2]
            if abs(1200 * math.log2(hr / hl)) > BRIDGE_CENTS:
                continue
            n = int(round((g1 - g0) / step))
            for k in range(1, n):
                u = k / n
                bridged.append(Frame(round(g0 + k * step, 4), hl * (hr / hl) ** u, 0.3))
    return sorted(frames + bridged, key=lambda f: f.t) if bridged else frames


def _from_accompaniment(frames: list, spans: list, no_vocals_wav: Path, step: float) -> list:
    import numpy as np
    import soundfile as sf
    import librosa

    from .transcribe import Frame

    info = sf.info(str(no_vocals_wav))
    added: list = []
    for a, b in spans:
        inside = sorted(f.t for f in frames if a <= f.t <= b)
        edges = [a] + inside + [b]
        gaps = [(x, y) for x, y in zip(edges, edges[1:]) if y - x >= RECOVER_GAP_S]
        if not gaps:
            continue
        y, _ = sf.read(str(no_vocals_wav), start=int((a - 1.0) * info.samplerate),
                       stop=int((b + 1.0) * info.samplerate), dtype="float32", always_2d=True)
        y = librosa.resample(y.mean(1), orig_sr=info.samplerate, target_sr=16000)
        t0 = a - 1.0
        for g0, g1 in gaps:
            near = [f.hz for f in frames if g0 - RECOVER_CONTEXT_S <= f.t <= g1 + RECOVER_CONTEXT_S
                    and not (g0 < f.t < g1)]
            if not near:
                continue
            ref = float(np.median(near))
            fmin, fmax = ref * 2 ** (-RECOVER_RANGE_ST / 12), ref * 2 ** (RECOVER_RANGE_ST / 12)
            f0, voiced, prob = librosa.pyin(y, fmin=max(40.0, fmin), fmax=fmax, sr=16000,
                                            frame_length=4096, hop_length=160, fill_na=0.0)
            ts = t0 + np.arange(len(f0)) * step
            for t, hz, v, pr in zip(ts, f0, voiced, prob):
                if v and hz > 50 and g0 + step / 2 < t < g1 - step / 2:
                    added.append(Frame(round(float(t), 4), float(hz), round(float(pr) * 0.8, 4)))
    return sorted(frames + added, key=lambda f: f.t) if added else frames


def flag_listener_notes(notes: list, corr: dict) -> list:
    for c in corr.get("drop_notes", []):
        for n in notes:
            if c["start"] <= n.t < c["end"] and n.label in c["labels"] and n.flag is None:
                n.flag = "listener"
    return notes
