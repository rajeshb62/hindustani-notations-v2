"""The notes Hearing: Notes plays: the voice as transcribed, not the phase-aware names.

    python3 -m pipeline.hear_notes <slug> --source git:<rev>   # notes as committed before phase_notes
    python3 -m pipeline.hear_notes <slug> --source <file>      # e.g. a rebuilt performance.json

Phase-aware notes (phase_notes.py) are for reading: inside taan and Sargam passages a
note is named from the raga and fast neighbours merge, which matches the swaras the
singer sings. Played back, those few long steady notes lose the voice's movement
(Raja Kale 1:33-1:38: half the pitch frames more than 50 cents from the note played).
So the notes each cleaned run replaced are kept in performance.json `hear_notes`, and
the player plays them in place of the phase-aware note they fall inside.

A hear note is played only inside a phase-aware note (`raga_only`) that is still in
the transcription, so notes removed later (no-voice cleanup) stay silent. A
phase-aware note with no hear note inside it is played as itself.

phase_notes.py records hear_notes from now on. This command fills them in for
recordings cleaned before it did: from the performance.json committed just before
the cleanup (what Notes mode played then), or from a rebuild where git has none.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from bisect import bisect_left

from .run import DATA

TOL = 0.002  # note times are rounded to the millisecond


def within(display: list[dict], originals: list[dict]) -> list[dict]:
    """Originals whose onset falls inside a phase-aware (raga_only) display note."""
    spans = [(n["t"] - TOL, n["t"] + n["dur"] - TOL / 2) for n in display if n.get("raga_only")]
    starts = [a for a, _ in spans]
    keep = []
    for o in originals:
        if o.get("raga_only"):
            continue
        k = bisect_left(starts, o["t"] + 1e-9) - 1
        if k >= 0 and spans[k][0] <= o["t"] < spans[k][1]:
            keep.append({key: v for key, v in o.items() if key != "orn"})
    return keep


def play_notes(display: list[dict], hear: list[dict]) -> list[dict]:
    """What Hearing: Notes plays (the player does the same)."""
    hear = sorted(hear, key=lambda n: n["t"])
    ts = [h["t"] for h in hear]
    out = []
    for n in display:
        if not n.get("raga_only"):
            out.append(n)
            continue
        a, b = n["t"] - TOL, n["t"] + n["dur"] - TOL / 2
        inside = hear[bisect_left(ts, a):bisect_left(ts, b)]
        out += inside if inside else [n]
    return out


def coverage(display: list[dict], hear: list[dict]) -> dict:
    ro = [n for n in display if n.get("raga_only")]
    played = play_notes(display, hear)
    covered = sum(1 for n in ro if any(True for _ in within([n], hear)))
    return {"phase_aware_notes": len(ro), "with_hear_notes": covered, "hear_notes": len(hear),
            "notes_played": len(played)}


def _load_source(src: str, slug: str) -> list[dict]:
    if src.startswith("git:"):
        rev = src[4:]
        txt = subprocess.run(["git", "show", f"{rev}:data/{slug}/performance.json"], cwd=DATA.parent,
                             check=True, capture_output=True, text=True).stdout
    else:
        txt = open(src).read()
    perf = json.loads(txt)
    if perf.get("phase_notes") and not perf.get("hear_notes"):
        raise SystemExit(f"{src}: phase-aware notes without hear_notes; not the notes as transcribed")
    return sorted([n for n in perf["notes"] if not n.get("raga_only")] + list(perf.get("hear_notes") or []),
                  key=lambda n: n["t"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("--source", required=True, help="git:<rev> or a performance.json path")
    args = ap.parse_args()
    path = DATA / args.slug / "performance.json"
    perf = json.loads(path.read_text())
    if not perf.get("phase_notes"):
        raise SystemExit(f"{args.slug}: not phase-aware; Notes mode already plays its notes")
    hear = within(perf["notes"], _load_source(args.source, args.slug))
    perf["hear_notes"] = hear
    path.write_text(json.dumps(perf, separators=(",", ":")))
    print(args.slug, coverage(perf["notes"], hear))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
