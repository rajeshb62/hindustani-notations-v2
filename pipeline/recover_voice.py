"""Re-transcribe only the listener-marked `voice_in_accompaniment` ranges.

    python3 -m pipeline.recover_voice <slug> [--dry-run]

corrections.recover_voice fills gaps in the vocal pitch track inside those ranges
with pitch from the accompaniment stem (see pipeline/corrections.py). A full
`retranscribe` would also apply every transcription change made since the
recording was last transcribed, so this command rebuilds notes and the pitch curve
only inside the marked ranges, using the recording's existing Sa and measured
swara positions, and leaves every other note as it is.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from . import corrections
from .run import DATA
from .transcribe import (
    absorb_passing,
    absorb_wavers,
    build_contour,
    error_spans,
    frames_to_notes,
    load_frames,
    prepare_frames,
    write_performance,
)

PAD_S = 3.0  # context either side of a range, so pitch smoothing has neighbours


def _samples(contour: dict) -> list[tuple[float, int]]:
    step = contour.get("step", 0.01)
    return [(round(t0 + k * step, 3), c) for t0, cs in contour.get("runs", []) for k, c in enumerate(cs)]


def _runs(samples: list[tuple[float, int]], step: float) -> list[list]:
    runs: list[list] = []
    prev = None
    for t, c in sorted(samples):
        if prev is None or t - prev > 1.5 * step:
            runs.append([round(t, 3), [c]])
        else:
            runs[-1][1].append(c)
        prev = t
    return runs


def recover(slug: str, dry_run: bool = False) -> dict:
    d = DATA / slug
    corr = corrections.load(d)
    spans = [(float(c["start"]), float(c["end"])) for c in corr.get("voice_in_accompaniment", [])]
    pp = d / "performance.json"
    perf = json.loads(pp.read_text())
    if not spans:
        return {"slug": slug, "spans": 0}
    sa_hz = float(perf["sa_hz"])
    cal = perf.get("calibration") or {}
    positions, sa_curve = cal.get("positions"), cal.get("sa_curve")
    raga, raga_sections = perf.get("raga"), perf.get("ragas")

    raw = load_frames(d / "work" / "f0.vad.csv")
    lo, hi = min(a for a, _ in spans) - PAD_S, max(b for _, b in spans) + PAD_S
    window = [f for f in raw if lo <= f.t <= hi]
    filled = corrections.recover_voice(window, corr, d / "work" / "no_vocals.wav")
    added = len(filled) - len(window)
    frames = corrections.drop_no_voice(prepare_frames(filled, sa_hz), corr)
    notes = frames_to_notes(frames, sa_hz, prepared=True, positions=positions, sa_curve=sa_curve)
    notes = absorb_passing(
        absorb_wavers(corrections.flag_listener_notes(notes, corr), raga, raga_sections=raga_sections),
        raga, raga_sections=raga_sections)

    # Format the rebuilt window exactly as write_performance does, then splice it in.
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp) / "p.json"
        old_contour = perf.get("contour") or {"step": 0.01, "runs": []}
        cr = (-2400.0, 3600.0)
        write_performance(notes, tp, title=perf["title"], audio_rel=perf["audio"], sa_hz=sa_hz,
                          sa_meta=perf.get("sa_estimate") or {}, calibration=perf.get("calibration"),
                          contour=build_contour(frames, sa_hz, cr, error_spans(notes, sa_hz), sa_curve=sa_curve),
                          raga=raga, raga_sections=raga_sections)
        win = json.loads(tp.read_text())

    inside = lambda t: any(a <= t < b for a, b in spans)
    old_in = [n for n in perf["notes"] if inside(n["t"])]
    new_in = [n for n in win["notes"] if inside(n["t"])]
    perf["notes"] = sorted([n for n in perf["notes"] if not inside(n["t"])] + new_in, key=lambda n: n["t"])
    step = old_contour.get("step", 0.01)
    samples = [s for s in _samples(old_contour) if not inside(s[0])] + [s for s in _samples(win["contour"]) if inside(s[0])]
    perf["contour"] = {**old_contour, "runs": _runs(samples, step)}
    kept = perf["notes"]
    perf["stats"].update(
        note_count=len(kept),
        mean_abs_cents=round(statistics.mean(abs(n["cents_off"]) for n in kept), 2),
        mean_conf=round(statistics.mean(n["conf"] for n in kept), 4),
        low_conf_notes=sum(1 for n in kept if n["conf"] < 0.35),
    )
    perf["recovered_voice"] = [{"start": a, "end": b} for a, b in spans]
    if not dry_run:
        pp.write_text(json.dumps(perf, separators=(",", ":")))  # same format as write_performance
    return {"slug": slug, "spans": len(spans), "frames_added": added, "old_notes": old_in, "new_notes": new_in}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slugs", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    fmt = lambda t: f"{int(t // 60)}:{t % 60:05.2f}"
    for slug in args.slugs:
        r = recover(slug, dry_run=args.dry_run)
        if not r["spans"]:
            print(f"=== {slug}: no voice_in_accompaniment ranges")
            continue
        print(f"=== {slug}: {r['frames_added']} pitch frames recovered; notes in the ranges "
              f"{len(r['old_notes'])} -> {len(r['new_notes'])}")
        print("  before: " + " ".join(f"{fmt(n['t'])}{n['label']}({n['dur']:.2f})" for n in r["old_notes"] if n["dur"] >= 0.1))
        print("  after:  " + " ".join(f"{fmt(n['t'])}{n['label']}({n['dur']:.2f})" for n in r["new_notes"] if n["dur"] >= 0.1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
