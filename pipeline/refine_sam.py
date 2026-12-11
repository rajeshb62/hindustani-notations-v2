#!/usr/bin/env python3
"""Refine tracked Sams onto the exact Dha stroke at 1 ms resolution.

track_sam finds Sams on a 20 ms grid from a ~93 ms FFT, then snaps within a
few hundred ms. Checked against the tabla waveform (Bhide Todi), that leaves
two kinds of error:

* timing: Sams on the right stroke but 0-30 ms off its attack, early on some
  strokes and late on others;
* wrong stroke: a propagated vilambit Sam put on a soft pickup stroke ~0.17 s
  before the Dha (the singer's Sam syllable starts with the Dha, not the
  pickup), or on a filler 0.3-0.45 s before it.

For each Sam this pass looks at the tabla stem (work/no_vocals.wav) around it:

1. Stroke onsets are the steepest rise of the log envelope (4 ms RMS) in a
   dayan band (1.5-8 kHz) and a bayan band (50-200 Hz); fronts within 25 ms
   are one stroke. Its onset (the start of the knock) is where the dayan
   envelope (bayan for bayan-only strokes) first reaches 20% of the way from
   the floor to the stroke's peak.
2. Each stroke is scored as a Dha: dayan attack x (bayan jump + bayan
   resonance over the next ~0.4 s, or less at fast laya).
3. Listener taps keep their stroke and only move onto its onset. Tracked Sams
   move to a different stroke only within 0.3 matra (max 0.65 s), only when
   it scores clearly higher (1.6x) once weighted by how well it fits midway
   between the neighbouring Sams, and only to a clear Dha; otherwise they
   snap to the stroke they are on. A Sam with no stroke nearby is left where
   it is.

Writes the result back to data/<slug>/sam.json (old time kept as `t_tracked`
on every Sam that changed) and moves matching `sam` times in bandish.json.

    .venv/bin/python -m pipeline.refine_sam todi-ashwini-bhide
    .venv/bin/python -m pipeline.refine_sam todi-ashwini-bhide --dry-run

Listener taps (data/<slug>/sam_taps.json, the S key in the player) are applied
with --apply-taps: each tap goes on the Dha just before it (within 0.45 s; a tap
lags the stroke) and replaces the Sam within half a cycle of it or fills a gap.
No other Sam moves here. serve.py runs pipeline.propagate_taps after a tap, which
calls this first and then re-solves the Sams around each verified tap.

    .venv/bin/python -m pipeline.refine_sam todi-ashwini-bhide --apply-taps
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from .run import DATA

ENV_FS = 1000  # envelope rate (1 ms)
CTX_S = 2.0  # audio context either side of the search window, for normalisation
ON_STROKE_S = 0.045  # a Sam within this of an onset is "on" that stroke
MOVE_RATIO = 1.6  # a different stroke must score this much higher to win
MIN_DHA_MOVE = 2.0  # ...and be a clear Dha (fillers and noise score ~0.2-1.3, real Sam Dhas 2.4+)


class _Tabla:
    """Reads short windows of the tabla stem as 1 ms bayan / dayan envelopes."""

    def __init__(self, wav: Path):
        self.wav = wav
        info = sf.info(str(wav))
        self.sr = info.samplerate
        self.dur = info.frames / info.samplerate
        self.sos_b = sig.butter(4, [50, 200], "bandpass", fs=self.sr, output="sos")
        self.sos_d = sig.butter(4, [1500, 8000], "bandpass", fs=self.sr, output="sos")

    def envelopes(self, a: float, b: float) -> tuple[float, np.ndarray, np.ndarray]:
        a = max(0.0, a)
        b = min(self.dur, b)
        y, _ = sf.read(str(self.wav), start=int(a * self.sr), stop=int(b * self.sr),
                       dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        step = max(1, self.sr // ENV_FS)
        n_rms = max(1, int(self.sr * 0.004))
        out = []
        for sos in (self.sos_b, self.sos_d):
            x = sig.sosfiltfilt(sos, y)
            e = np.sqrt(np.convolve(x * x, np.ones(n_rms) / n_rms, mode="same"))[::step]
            out.append(e / (np.percentile(e, 97) + 1e-9))
        return a, out[0], out[1]


def _fronts(env: np.ndarray) -> np.ndarray:
    """Attack fronts: peaks of the (lightly smoothed) log-envelope slope."""
    le = np.log(env + 1e-4)
    slope = np.convolve(np.diff(le, prepend=le[0]), np.ones(3) / 3, mode="same")
    pk, _ = sig.find_peaks(slope, height=np.percentile(slope, 99), distance=25)
    return pk


def strokes(env_b: np.ndarray, env_d: np.ndarray, res_s: float) -> list[dict]:
    """Tabla strokes in a window: onset index and Dha score."""
    fr = sorted([(int(p), "d") for p in _fronts(env_d)] + [(int(p), "b") for p in _fronts(env_b)])
    clusters: list[list[tuple[int, str]]] = []
    for p, band in fr:
        if clusters and p - clusters[-1][0][0] <= 25:
            clusters[-1].append((p, band))
        else:
            clusters.append([(p, band)])
    n = len(env_b)
    res_n = max(30, int(res_s * ENV_FS))
    out: list[dict] = []
    for c in clusters:
        # Time the stroke by its dayan front: the zero-phase 50-200 Hz filter smears the bayan
        # attack ~10 ms early. Bayan-only strokes (Ge) fall back to the bayan front.
        has_d = any(band == "d" for _, band in c)
        front = next((p for p, band in c if band == "d"), c[0][0])
        if front < 160 or front + res_n >= n:
            continue
        # The log slope also fires on faint filter pre-ringing; the knock starts where the
        # envelope crosses 20% of the way from the floor to the stroke's peak.
        env = env_d if has_d else env_b
        pk_i = front + int(np.argmax(env[front : front + 40]))
        floor = float(np.median(env[front - 60 : front - 5]))
        thr = floor + 0.2 * (float(env[pk_i]) - floor)
        seg = env[front - 10 : pk_i + 1]
        on = front - 10 + int(np.argmax(seg >= thr)) if (seg >= thr).any() else front
        base_b = float(np.median(env_b[on - 150 : on - 10]))
        d_pk = float(env_d[on : on + 35].max())
        b_jump = max(0.0, float(env_b[on : on + 45].max()) - base_b)
        b_res = max(0.0, float(env_b[on + 20 : on + res_n].mean()) - base_b)
        st = {"i": on, "dha": (0.15 + d_pk) * (0.25 + b_res + 0.5 * b_jump)}
        if out and on - out[-1]["i"] <= 10:  # two fronts of one knock
            if st["dha"] > out[-1]["dha"]:
                out[-1] = st
            continue
        out.append(st)
    return out


def refine_section(tabla: _Tabla, sams: list[dict], matras: int = 16) -> list[dict]:
    """Refine one section's Sams (time-ordered). Returns new dicts; never reorders."""
    orig = [float(s["t"]) for s in sams]
    out = []
    for k, s in enumerate(sams):
        t = orig[k]
        cyc = float(s.get("cycle_s") or 0.0)
        if cyc <= 0 and len(orig) > 1:
            cyc = orig[k + 1] - t if k + 1 < len(orig) else t - orig[k - 1]
        matra = cyc / matras if cyc > 0 else 0.3
        is_tap = s.get("source") == "tap"
        win = min(0.65, 0.3 * matra)
        res_s = min(0.40, 0.9 * matra)
        a, env_b, env_d = tabla.envelopes(t - win - CTX_S, t + win + CTX_S + res_s)
        found = strokes(env_b, env_d, res_s)
        cands = []
        for st in found:
            off = a + st["i"] / ENV_FS - t
            if abs(off) <= win:
                cands.append({**st, "off": off})
        new = dict(s)
        if not cands:
            out.append(new)
            continue
        on = [c for c in cands if abs(c["off"]) <= ON_STROKE_S]
        cur = min(on, key=lambda c: abs(c["off"])) if on else None
        choice = cur
        if not is_tap:
            # Fit between neighbours: a moved Sam should sit about midway between the Sams on
            # either side (cycle-length smoothness), sigma 3% of a cycle.
            sigma = max(0.06, 0.03 * cyc)
            pred = 0.5 * (orig[k - 1] + orig[k + 1]) if 0 < k < len(orig) - 1 else None

            def total(c: dict) -> float:
                fit = 1.0 if pred is None else math.exp(-0.5 * ((t + c["off"] - pred) / sigma) ** 2)
                near = math.exp(-0.5 * (c["off"] / (0.6 * win)) ** 2)
                return c["dha"] * fit * (0.5 + 0.5 * near)

            best = max(cands, key=total)
            if best is not cur and best["dha"] >= MIN_DHA_MOVE and (
                cur is None or total(best) >= MOVE_RATIO * total(cur)
            ):
                choice = best
        if choice is None:
            out.append(new)
            continue
        t_new = round(t + choice["off"], 3)
        if abs(t_new - t) >= 0.001:
            new["t_tracked"] = s.get("t_tracked", round(t, 3))
            new["t"] = t_new
            new["refine"] = "stroke" if abs(choice["off"]) > ON_STROKE_S else "onset"
        out.append(new)
    return out


def refine_recording(slug: str, dry_run: bool = False) -> dict:
    d = DATA / slug
    sam_path = d / "sam.json"
    data = json.loads(sam_path.read_text())
    tabla = _Tabla(d / "work" / "no_vocals.wav")
    sams = sorted(data["sams"], key=lambda s: s["t"])
    sections = data.get("sections") or []
    taal_cfg_path = d / "taal.json"
    taal_secs = json.loads(taal_cfg_path.read_text()).get("sections", []) if taal_cfg_path.exists() else []

    refined: list[dict] = []
    done: set[int] = set()
    for sec in sections or [{"start": 0, "end": None}]:
        lo = float(sec.get("start") or 0) - 2.0
        hi = float(sec["end"]) + 2.0 if sec.get("end") is not None else math.inf
        idx = [i for i, s in enumerate(sams) if lo <= s["t"] <= hi and i not in done]
        matras = next((int(x.get("matras", 16)) for x in taal_secs if x.get("start") == sec.get("start")), 16)
        refined.extend(refine_section(tabla, [sams[i] for i in idx], matras=matras))
        done.update(idx)
    refined.extend(sams[i] for i in range(len(sams)) if i not in done)
    refined.sort(key=lambda s: s["t"])

    moved = {round(float(s["t_tracked"]), 3): s["t"] for s in refined if "t_tracked" in s}
    data["sams"] = refined
    data["anchors"] = sorted(moved.get(round(float(a), 3), a) for a in data.get("anchors", []))
    data["refined"] = "pipeline.refine_sam: Sams on the Dha stroke onset (1 ms)"

    bandish_path = d / "bandish.json"
    bandish_moved = 0
    bandish = None
    if bandish_path.exists():
        bandish = json.loads(bandish_path.read_text())
        for sec in bandish.get("sections", []):
            for o in sec.get("occurrences", []):
                nt = moved.get(round(float(o["sam"]), 3))
                if nt is not None:
                    o["sam"] = nt
                    o["end"] = round(max(float(o["end"]), nt + 1.0), 3)
                    bandish_moved += 1

    if not dry_run:
        sam_path.write_text(json.dumps(data, indent=1) + "\n")
        if bandish is not None and bandish_moved:
            bandish_path.write_text(json.dumps(bandish, indent=1, ensure_ascii=False) + "\n")
    return {"sams": refined, "bandish_moved": bandish_moved}


TAP_BACK_S = 0.45  # a tap lands after the stroke that was heard...
TAP_FWD_S = 0.15  # ...or, rarely, just before it
TAP_LAG_S = 0.15  # typical delay between hearing the Dha and pressing the key


def place_tap(tabla: _Tabla, tap: float) -> float:
    """The onset of the Dha the listener meant by a tap (else the tap itself)."""
    a, env_b, env_d = tabla.envelopes(tap - TAP_BACK_S - CTX_S, tap + TAP_FWD_S + CTX_S + 0.4)
    best, best_sc = tap, 0.0
    for st in strokes(env_b, env_d, 0.4):
        t = a + st["i"] / ENV_FS
        if not (tap - TAP_BACK_S <= t <= tap + TAP_FWD_S):
            continue
        sc = st["dha"] * math.exp(-0.5 * ((t - (tap - TAP_LAG_S)) / 0.15) ** 2)
        if sc > best_sc:
            best, best_sc = t, sc
    return round(best, 3)


TAP_DUP_S = 1.0  # taps closer than this are one Sam tapped twice; the later tap wins
TAP_SEEN_S = 0.02  # a tap this close to an applied tap (t_tapped) was already used
TAP_REPLACE_FRAC = 0.5  # a tap replaces a Sam within half a cycle of it: two Sams are never closer
# than that, and a tap for a missing Sam lands about a cycle from its neighbours. (A quarter
# cycle left Ghulam Ali taps 2.0 s from an 8 s-cycle Sam as a second Sam beside the old one.)


def _section_of(t: float, taal_secs: list[dict]) -> int | None:
    for i, sec in enumerate(taal_secs):
        lo = float(sec.get("start") or 0)
        hi = math.inf if sec.get("end") is None else float(sec["end"])
        if lo - 2.0 <= t <= hi + 2.0:
            return i
    return None


def apply_taps_to(sams: list[dict], placed: list[tuple[float, float]],
                  taal_secs: list[dict] | None = None) -> tuple[list[dict], dict[float, float]]:
    """Put each (tap, Dha) into the Sam list. No other Sam moves.

    Each tap is judged against the Sams as they were before any of these taps, never
    against another tap, so taps cannot replace one another in a chain. A tap replaces
    an existing Sam only when that Sam is in the same taal section and within half
    of its cycle; otherwise it adds a new Sam. Taps within a second of each other are one
    Sam tapped twice (the later tap wins). A tap that was already applied (it matches a
    Sam's `t_tapped`) is skipped, so the player re-sending its whole tap list is harmless.
    Near a section boundary a tap can replace a Sam on either side of it. Inside a section,
    a computer-placed Sam left within half the section's cycle of a new tap is dropped too:
    it cannot also be a Sam. (At a boundary the last slow and first fast Sams can both be
    real a few seconds apart, so nothing extra is dropped there.)
    Returns the new list and {old Sam time: new}."""
    taal_secs = taal_secs or []
    orig = sorted((dict(s) for s in sams), key=lambda s: s["t"])
    seen = [float(s["t_tapped"]) for s in orig if "t_tapped" in s]
    todo = sorted(placed)
    todo = [p for i, p in enumerate(todo)
            if i + 1 == len(todo) or todo[i + 1][0] - p[0] >= TAP_DUP_S]
    todo = [(tap, t) for tap, t in todo if all(abs(tap - x) > TAP_SEEN_S for x in seen)]

    def sec_key(t: float):
        return _section_of(t, taal_secs) if taal_secs else 0

    def secs_at(t: float) -> set:
        """Every section a tap at t may belong to (sections overlap by 2 s at boundaries)."""
        if not taal_secs:
            return {0}
        out = set()
        for k, sec in enumerate(taal_secs):
            lo = float(sec.get("start") or 0)
            hi = math.inf if sec.get("end") is None else float(sec["end"])
            if lo - 2.0 <= t <= hi + 2.0:
                out.add(k)
        return out or {None}

    def local_cycle(i: int) -> float:
        k = sec_key(orig[i]["t"])
        gaps = [abs(orig[j]["t"] - orig[i]["t"]) for j in (i - 1, i + 1)
                if 0 <= j < len(orig) and sec_key(orig[j]["t"]) == k]
        if gaps:
            return min(gaps)
        if k is not None and taal_secs:
            approx = taal_secs[k].get("cycle_s_approx")
            if approx:
                return float(sum(approx) / len(approx))
        return 4.0

    # Which original Sam (if any) each tap replaces; two taps never share one.
    claims: dict[int, tuple[float, float, float]] = {}
    adds: list[tuple[float, float]] = []
    for tap, t in todo:
        ks = secs_at(t)
        cand = [i for i, s in enumerate(orig) if sec_key(s["t"]) in ks]
        i = min(cand, key=lambda i: abs(orig[i]["t"] - t)) if cand else None
        if i is not None and abs(orig[i]["t"] - t) < TAP_REPLACE_FRAC * local_cycle(i):
            prev = claims.get(i)
            if prev is None or abs(orig[i]["t"] - t) < prev[0]:
                if prev is not None:
                    adds.append(prev[1:])
                claims[i] = (abs(orig[i]["t"] - t), tap, t)
                continue
        adds.append((tap, t))

    def entry(tap: float, t: float, base: dict | None) -> dict:
        k = sec_key(t)
        taal = (taal_secs[k].get("taal") if k is not None and taal_secs else None) \
            or (base or {}).get("taal") or "teentaal"
        return {"t": t, "corr": 1.0, "taal": taal, "source": "tap", "refine": "listener",
                "t_tapped": round(tap, 3)}

    out = list(orig)
    replaced: dict[float, float] = {}
    for i, (_, tap, t) in claims.items():
        e = entry(tap, t, orig[i])
        e["t_tracked"] = orig[i].get("t_tracked", orig[i]["t"])
        replaced[round(float(orig[i]["t"]), 3)] = t
        out[i] = {**orig[i], **e}
    out += [entry(tap, t, None) for tap, t in adds]
    out.sort(key=lambda s: s["t"])

    # A computer-placed Sam within half its own cycle of a new tap cannot also be a Sam.
    new_taps = [t for _, (_, _, t) in claims.items()] + [t for _, t in adds]
    claimed = set(claims)
    drop = set()
    for i, s in enumerate(orig):
        if i in claimed or s.get("refine") == "listener":
            continue
        k = sec_key(s["t"])
        approx = taal_secs[k].get("cycle_s_approx") if (taal_secs and k is not None) else None
        cyc = float(sum(approx) / len(approx)) if approx else local_cycle(i)
        near = [t for t in new_taps if secs_at(t) == {k} and abs(s["t"] - t) < TAP_REPLACE_FRAC * cyc]
        if near:
            drop.add(round(float(s["t"]), 3))
            replaced[round(float(s["t"]), 3)] = min(near, key=lambda t: abs(s["t"] - t))
    out = [s for s in out if not (round(float(s["t"]), 3) in drop and s.get("refine") != "listener")]

    # Cycle lengths of the tapped Sams and the Sams after them (within one taal section).
    tapped = {t for _, (_, _, t) in claims.items()} | {t for _, t in adds}
    for i, s in enumerate(out):
        same_prev = i and sec_key(out[i - 1]["t"]) == sec_key(s["t"])
        if s["t"] in tapped or (i and out[i - 1]["t"] in tapped) or "cycle_s" not in s:
            if same_prev:
                s["cycle_s"] = round(s["t"] - out[i - 1]["t"], 2)
            elif i + 1 < len(out) and sec_key(out[i + 1]["t"]) == sec_key(s["t"]):
                s["cycle_s"] = round(out[i + 1]["t"] - s["t"], 2)
            else:
                s["cycle_s"] = s.get("cycle_s", 0.0) if s["t"] not in tapped else 0.0
    return out, replaced


def apply_taps(slug: str) -> dict:
    """Apply listener taps (sam_taps.json) to sam.json without re-tracking anything else."""
    d = DATA / slug
    sam_path, taps_path = d / "sam.json", d / "sam_taps.json"
    taps = json.loads(taps_path.read_text()) if taps_path.exists() else []
    if not taps:
        return {"placed": [], "replaced": {}}
    data = json.loads(sam_path.read_text())
    taal_path = d / "taal.json"
    taal_secs = json.loads(taal_path.read_text()).get("sections", []) if taal_path.exists() else []
    tabla = _Tabla(d / "work" / "no_vocals.wav")
    # Taps the listener said were mistakes (e.g. S pressed for F) are never applied again.
    rejected = [float(x) for x in data.get("rejected_taps", [])]
    taps = [t for t in taps if all(abs(float(t) - r) > TAP_SEEN_S for r in rejected)]
    placed = [(float(t), place_tap(tabla, float(t))) for t in sorted(taps)]
    before = {s["t"] for s in data["sams"]}
    data["sams"], replaced = apply_taps_to(data["sams"], placed, taal_secs)
    used = {s["t"] for s in data["sams"]} - before
    placed = [(tap, t) for tap, t in placed if t in used]
    anchors = [replaced.get(round(float(a), 3), a) for a in data.get("anchors", [])]
    data["anchors"] = sorted(set(anchors) | used)
    data["taps_used"] = len(data["anchors"])
    sam_path.write_text(json.dumps(data, indent=1) + "\n")

    bandish_path = d / "bandish.json"
    if replaced and bandish_path.exists():
        bandish = json.loads(bandish_path.read_text())
        hit = False
        for sec in bandish.get("sections", []):
            for o in sec.get("occurrences", []):
                nt = replaced.get(round(float(o["sam"]), 3))
                if nt is not None:
                    o["sam"] = nt
                    o["end"] = round(max(float(o["end"]), nt + 1.0), 3)
                    hit = True
        if hit:
            bandish_path.write_text(json.dumps(bandish, indent=1, ensure_ascii=False) + "\n")

    # Drop the taps just applied; keep any the listener added meanwhile.
    done = {round(float(t), 3) for t in taps}
    left = [t for t in json.loads(taps_path.read_text()) if round(float(t), 3) not in done]
    taps_path.write_text(json.dumps(left, indent=1) + "\n")
    return {"placed": placed, "replaced": replaced}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("slugs", nargs="+")
    p.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    p.add_argument("--apply-taps", action="store_true",
                   help="only apply sam_taps.json: each tap replaces or adds one Sam, nothing else moves")
    args = p.parse_args()
    if args.apply_taps:
        for slug in args.slugs:
            res = apply_taps(slug)
            print(f"=== {slug}: {len(res['placed'])} taps applied ===")
            for tap, t in res["placed"]:
                old = next((o for o, n in res["replaced"].items() if n == t), None)
                what = f"replaced Sam {old:.3f}" if old is not None else "new Sam"
                print(f"  tap {tap:9.3f} -> Dha {t:9.3f} ({what})")
        return 0
    for slug in args.slugs:
        res = refine_recording(slug, dry_run=args.dry_run)
        ch = [s for s in res["sams"] if "t_tracked" in s]
        strokes_moved = [s for s in ch if s.get("refine") == "stroke"]
        print(f"=== {slug}: {len(ch)}/{len(res['sams'])} Sams refined, "
              f"{len(strokes_moved)} moved to another stroke, {res['bandish_moved']} bandish Sams updated ===")
        for s in ch:
            dt = (s["t"] - s["t_tracked"]) * 1000
            tag = "  <== stroke" if s.get("refine") == "stroke" else ""
            print(f"  {s['t_tracked']:9.3f} -> {s['t']:9.3f}  ({dt:+5.0f} ms) {s['source']}{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
