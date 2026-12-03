"""Build real-tabla theka loops for the /basics page.

Teentaal, Ektaal and Jhaptaal are cut from our own recordings: two avartans,
Sam to Sam, at stretches where the tabla tracker is confident and the singer
is quiet. Demucs (htdemucs, CPU) pulls the tabla forward where that sharpens
the matra pulse; Jhaptaal keeps the plain accompaniment stem because Demucs
puts most of that tabla in "other".

Dadra, Rupak and Keherwa come from single-cycle tabla loops by Vijay Khare /
TablaRadio.com on the Internet Archive (items Dadra31, 8Beats-Kaharwa-Taal).

    python -m pipeline.build_thekas            # writes player/thekas/*.flac + thekas.json
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "player" / "thekas"
SR = 44100
PRE = 0.03   # loop points sit this far before the Sam attack
XF = 0.025   # crossfade length at the seam (inside the pre-attack gap)

CATALOG = [
    # id, slug, sams (s0, s1, s2) from sam.json, matras, mix, credit
    dict(id="teentaal", slug="todi-ghulam-ali", sams=(182.146, 190.228, 198.389), matras=16,
         mix="tabla", credit="Todi — Ghulam Ali"),
    dict(id="ektaal", slug="pt-jasraj-side-b", sams=(468.69, 471.75, 474.76), matras=12,
         mix="tabla", shelf_db=-9, credit="Gujari Todi — Pt. Jasraj (drut ektaal)"),
    dict(id="jhaptaal", slug="desh-kalyan-chattopadhyay", sams=(1167.11, 1172.65, 1178.34), matras=10,
         mix="percussive", credit="Desh — Kalyan Chattopadhyay"),
]

ARCHIVE = [
    dict(id="dadra", item="Dadra31", file="Dadra-5 1.mp3", matras=6,
         credit="Vijay Khare · Tabla Studio (Internet Archive)"),
    dict(id="rupak", item="Dadra31", file="Roopak-2 1.mp3", matras=7,
         credit="Vijay Khare · Tabla Studio (Internet Archive)"),
    dict(id="keherwa", item="8Beats-Kaharwa-Taal", file="Kaharwa-Beats-5.wav", matras=8,
         credit="TablaRadio.com (Internet Archive)"),
]


def onset_env(y: np.ndarray):
    hop = 256
    env = librosa.onset.onset_strength(y=y.astype(np.float32), sr=SR, hop_length=hop)
    return env, hop


def snap(y: np.ndarray, t: float, win: float = 0.12) -> float:
    """Move a tracked Sam to the strongest stroke attack within ±win seconds."""
    env, hop = onset_env(y)
    times = np.arange(len(env)) * hop / SR
    m = (times >= t - win) & (times <= t + win)
    if not m.any():
        return t
    return float(times[m][np.argmax(env[m])])


def loudness_norm(y: np.ndarray, target_lufs: float = -18.0) -> np.ndarray:
    """Match perceived loudness (K-weighted LUFS), not raw RMS: bayan-heavy clips carry most
    of their energy below 120 Hz, which RMS counts fully but ears and laptop speakers don't."""
    import pyloudnorm
    y = y - np.mean(y)
    lufs = pyloudnorm.Meter(SR).integrated_loudness(np.tile(y, max(1, int(np.ceil(3.0 * SR / len(y))))))
    y = y * 10 ** ((target_lufs - lufs) / 20)
    # soft-knee limiter above 0.7 so loud bayan strokes don't force the whole clip down
    t = 0.7
    over = np.abs(y) > t
    y[over] = np.sign(y[over]) * (t + (1 - t) * np.tanh((np.abs(y[over]) - t) / (1 - t)))
    return y * 0.97


def seamless(y: np.ndarray, a: int, b: int) -> np.ndarray:
    """Loop body y[a:b] whose start is crossfaded with y[b:b+XF] so the wrap is continuous."""
    body = y[a:b].copy()
    n = int(XF * SR)
    ramp = np.linspace(0.0, 1.0, n)
    body[:n] = y[a:a + n] * ramp + y[b:b + n] * (1 - ramp)
    return body


def demucs_tabla(wav: Path, work: Path) -> np.ndarray:
    subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", "cpu", "-o", str(work), str(wav)],
                   check=True, capture_output=True)
    stem = lambda k: sf.read(work / "htdemucs" / wav.stem / f"{k}.wav")[0].mean(axis=1)
    return stem("drums") + stem("bass") + 0.35 * stem("other")


def build_catalog(spec: dict, tmp: Path) -> dict:
    src = ROOT / "data" / spec["slug"] / "work" / "no_vocals.wav"
    s0, s1, s2 = spec["sams"]
    pad = 1.0
    with sf.SoundFile(src) as f:
        f.seek(int((s0 - pad) * f.samplerate))
        x = f.read(int((s2 - s0 + 2 * pad) * f.samplerate))
        if f.samplerate != SR:
            raise SystemExit(f"{src}: expected {SR} Hz")
    x = x.mean(axis=1) if x.ndim > 1 else x
    if spec["mix"] == "tabla":
        wav = tmp / f"{spec['id']}.wav"
        sf.write(wav, x, SR)
        y = demucs_tabla(wav, tmp / "sep")[: len(x)]
    elif spec["mix"] == "percussive":
        # keep stroke attacks, pull sustained harmonium/sarangi bleed down ~10 dB
        harm, perc = librosa.decompose.hpss(librosa.stft(x.astype(np.float32)), margin=(1.0, 2.0))
        y = librosa.istft(perc + 0.3 * harm, length=len(x))
    else:
        y = x
    if spec.get("shelf_db"):
        # this bayan booms around 90 Hz and hides the dayan bols; tilt it down below ~150 Hz
        import scipy.signal
        b_, a_ = scipy.signal.butter(2, 150 / (SR / 2))
        y = y + (10 ** (spec["shelf_db"] / 20) - 1) * scipy.signal.filtfilt(b_, a_, y)
    sams = [snap(y, t - (s0 - pad)) for t in (s0, s1, s2)]
    a, b = int((sams[0] - PRE) * SR), int((sams[2] - PRE) * SR)
    body = loudness_norm(seamless(y, a, b))
    # matra times inside the loop: even matras between the tracked Sams of each cycle
    m = spec["matras"]
    rel = [t - (sams[0] - PRE) for t in sams]
    beats = [rel[c] + (rel[c + 1] - rel[c]) * k / m for c in (0, 1) for k in range(m)]
    return dict(file=f"{spec['id']}.flac", body=body, beats=beats, cycles=2,
                source=dict(slug=spec["slug"], t=round(s0, 2)), credit=spec["credit"])


def build_archive(spec: dict, tmp: Path) -> dict:
    url = f"https://archive.org/download/{spec['item']}/{urllib.parse.quote(spec['file'])}"
    dl = tmp / spec["file"].replace(" ", "_")
    urllib.request.urlretrieve(url, dl)
    y, _ = librosa.load(dl, sr=SR, mono=True)
    env, hop = onset_env(y)
    first = float(librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=hop,
                                             units="time", backtrack=True)[0])
    # the file is one seamless cycle; rotating it keeps the seam and puts Sam near t=0
    shift = max(0, int((first - PRE) * SR))
    y = np.roll(y, -shift)
    k = int(0.004 * SR)                  # the sample loops end mid-ring: tiny fades stop the seam click
    y[:k] *= np.linspace(0, 1, k)
    y[-k:] *= np.linspace(1, 0, k)
    dur = len(y) / SR
    m = spec["matras"]
    lead = first - shift / SR
    beats = [lead + dur * k / m for k in range(m)]
    return dict(file=f"{spec['id']}.flac", body=loudness_norm(y.copy()), raw=y, beats=beats, cycles=1,
                source=dict(archive=spec["item"], file=spec["file"]), credit=spec["credit"])


# Chautaal from recorded tabla strokes: (loop, matra index 1-based) for each bol we need.
STROKES = {
    "Dha": ("dadra", 1), "Dhi": ("dadra", 2), "Na": ("dadra", 3), "Ti": ("dadra", 5),
    "Ge": ("keherwa", 2), "Ka": ("keherwa", 6), "Tin": ("rupak", 1),
}
# Dha Dha | Din Ta | KiTa Dha | Din Ta | TiTa KaTa | GaDi GaNa — khali Din (3, 7) as open Tin
CHAUTAAL = [["Dha"], ["Dha"], ["Tin"], ["Na"], ["Ka", "Na"], ["Dha"],
            ["Tin"], ["Na"], ["Ti", "Na"], ["Ka", "Na"], ["Ge", "Dhi"], ["Ge", "Na"]]


def stroke(loop: dict, idx: int) -> np.ndarray:
    """One recorded stroke: from just before its attack to the next stroke in its loop."""
    y = np.concatenate([loop["raw"]] * 3)
    L = len(loop["raw"]) / SR                # work in the middle copy so pre-roll never goes negative
    b = [x + L for x in loop["beats"]]
    t = snap(y, b[idx - 1], win=0.06)
    nxt = b[idx] if idx < len(b) else b[0] + L
    nxt = snap(y, nxt, win=0.06)
    seg = y[int((t - PRE) * SR):int((nxt - PRE) * SR)].copy()
    k = int(0.03 * SR)
    seg[-k:] *= np.linspace(1, 0, k)
    return seg


def build_chautaal(loops: dict, matra: float = 0.46, cycles: int = 2) -> dict:
    rng = np.random.default_rng(12)
    hits = {bol: stroke(loops[src], i) for bol, (src, i) in STROKES.items()}
    n = int(matra * cycles * len(CHAUTAAL) * SR)
    out = np.zeros(n + SR)
    beats = []
    for c in range(cycles):
        for m, bols in enumerate(CHAUTAAL):
            t0 = (c * len(CHAUTAAL) + m) * matra
            beats.append(t0 + PRE)
            sub = matra / len(bols)
            for j, bol in enumerate(bols):
                h = hits[bol]
                t = t0 + j * sub + rng.normal(0, 0.004) * (t0 > 0)
                g = (1.15 if m == 0 and j == 0 else 1.0) * (0.8 if j else 1.0) * 10 ** (rng.normal(0, 0.6) / 20)
                seg = h[:int((sub + PRE + 0.06) * SR)].copy()     # damp at the next stroke, like a hand would
                f = int(0.025 * SR)
                if len(seg) > f:
                    seg[-f:] *= np.linspace(1, 0, f)
                a = max(0, int(t * SR))
                out[a:a + len(seg)] += g * seg
    tail = out[n:].copy()                    # ring past the loop end wraps onto the start
    out = out[:n]
    out[:len(tail)] += tail[:n]
    return dict(file="chautaal.flac", body=loudness_norm(out), beats=beats, cycles=cycles,
                source=dict(assembled=sorted({s for s, _ in STROKES.values()})),
                credit="Assembled from recorded tabla strokes (Vijay Khare / TablaRadio loops) — tabla, not pakhawaj")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for spec in CATALOG:
            manifest[spec["id"]] = build_catalog(spec, tmp)
        for spec in ARCHIVE:
            manifest[spec["id"]] = build_archive(spec, tmp)
    manifest["chautaal"] = build_chautaal(manifest)
    for tid, r in manifest.items():
        r.pop("raw", None)
        body = r.pop("body")
        sf.write(OUT / r["file"], body.astype(np.float32), SR, format="FLAC", subtype="PCM_16")
        r["duration"] = round(len(body) / SR, 4)
        r["v"] = hashlib.sha1(body.astype(np.float32).tobytes()).hexdigest()[:8]   # cache-buster
        r["beats"] = [round(b, 4) for b in r["beats"]]
        print(f"{tid:9s} {r['duration']:6.2f}s  {r['cycles']} cycle(s)  {r['credit']}")
    (OUT / "thekas.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
