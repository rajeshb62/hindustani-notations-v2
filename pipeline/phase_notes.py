"""Phase-aware note cleanup (trial): taans named from the raga, ornaments marked.

    python3 -m pipeline.phase_notes <slug> [--apply] [--types taan,sargam]

Reads performance.json and expression.json (phases). Writes
performance.phase.json next to them (or, with --apply, replaces performance.json;
it refuses a performance.json that is already phase-aware). Applied to Bhide's
Todi after the listener compared both by ear and preferred this version.

- Taan phases: a taan's voice never settles, so naming every pitch it slides
  through gives fragments with out-of-raga names (Bhide's Todi: 20.5 notes/s,
  15.6% of taan time out of raga, vs 3.4% in vistar). Inside taans, each note is
  named from the raga's swaras only (`raga_only`), same-name neighbours merge,
  and fragments under TAAN_MIN_S merge into the neighbour nearer in pitch.
- Sargam phases (`--types taan,sargam`): swara names sung fast, often at taan speed
  (sargam taans). Same cleanup as taans. In Desh 31:36.6-31:44.0 (41 swaras the
  listener heard sung): 84 names shown before, about 50 after, 37 of 41 right; all
  8 out-of-raga names there were slide flickers.
- Everywhere else: nothing is removed. Notes shorter than ORN_MAX_S are marked
  `orn` (kan swaras, glide ends, passing touches); the player shows them small.
  Against the listener's by-ear sargam (Ghulam Ali's Todi, Jasraj; 89 sung
  notes) the main notes (not `orn`) match far better than all notes: 109 vs 424
  shown, 60 vs 338 mismatches.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics

from .run import DATA

TAAN_MIN_S = 0.05
TAAN_MERGE_GAP_S = 0.05
ORN_MAX_S = 0.08
STD = {"S": 0, "r": 100, "R": 200, "g": 300, "G": 400, "M": 500, "M+": 600,
       "P": 700, "d": 800, "D": 900, "n": 1000, "N": 1100}


def _label(sw: str, octave: int) -> str:
    return sw + ("'" * octave if octave > 0 else "." * -octave)


def _snap(hz: float, sa: float, allowed: list[str], pos: dict) -> tuple[str, int, float]:
    c = 1200 * math.log2(hz / sa)
    o = math.floor(c / 1200)
    r = c - 1200 * o
    best = None
    for s in allowed:
        sc = float(pos.get(s, STD[s]))
        for cand, oo in ((sc, o), (sc + 1200, o + 1) if s == "S" else (sc, o)):
            e = r - cand
            if best is None or abs(e) < abs(best[2]):
                best = (s, oo, e)
    return best


def _taan(notes: list[dict], sa: float, allowed: list[str], pos: dict) -> list[dict]:
    out = []
    for n in notes:
        sw, o, e = _snap(n["hz"], sa, allowed, pos)
        out.append({**n, "swara": sw, "octave": o, "label": _label(sw, o), "cents_off": round(e, 2), "raga_only": 1})
    merged: list[dict] = []
    for n in out:
        m = merged[-1] if merged else None
        if m and m["label"] == n["label"] and n["t"] - (m["t"] + m["dur"]) < TAAN_MERGE_GAP_S:
            m["_parts"].append(n)
            m["dur"] = round(n["t"] + n["dur"] - m["t"], 3)
        else:
            merged.append({**n, "_parts": [n]})
    pc = lambda n: 1200 * math.log2(n["hz"] / sa)
    while len(merged) > 1:
        def adj(k: int) -> list[int]:
            n = merged[k]
            out_c = []
            if k > 0 and n["t"] - (merged[k - 1]["t"] + merged[k - 1]["dur"]) < TAAN_MERGE_GAP_S:
                out_c.append(k - 1)
            if k + 1 < len(merged) and merged[k + 1]["t"] - (n["t"] + n["dur"]) < TAAN_MERGE_GAP_S:
                out_c.append(k + 1)
            return out_c

        short = [(i, cands) for i, n in enumerate(merged) if n["dur"] < TAAN_MIN_S and (cands := adj(i))]
        if not short:
            break
        i, cands = min(short, key=lambda pair: merged[pair[0]]["dur"])
        n = merged[i]
        j = min(cands, key=lambda k: abs(pc(merged[k]) - pc(n)))
        m = merged[j]
        s, e = min(m["t"], n["t"]), max(m["t"] + m["dur"], n["t"] + n["dur"])
        m["t"], m["dur"] = round(s, 3), round(e - s, 3)
        m["_parts"] += n["_parts"]
        del merged[i]
    res = []
    for m in merged:
        parts = m.pop("_parts")
        w = sum(p["dur"] for p in parts) or 1.0
        m["conf"] = round(sum(p["conf"] * p["dur"] for p in parts) / w, 4)
        res.append(m)
    return res


def phase_notes(slug: str, types: tuple[str, ...] = ("taan",)) -> tuple[dict, dict]:
    """Clean the notes inside phases of `types`; mark ornaments elsewhere.

    A performance.json that is already phase-aware keeps its earlier cleanup: only the
    phase types not cleaned before are processed (its ornament marks stay as they are)."""
    d = DATA / slug
    perf = json.loads((d / "performance.json").read_text())
    prev = perf.get("phase_notes")
    done = set(prev.get("types", ["taan"])) if prev else set()
    todo = [t for t in types if t not in done]
    if not todo:
        raise SystemExit(f"{slug}: performance.json is already phase-aware for {sorted(done)}")
    label = "+".join(todo)
    expr = json.loads((d / "expression.json").read_text())
    ragas = json.loads((DATA.parent / "player" / "ragas.json").read_text())
    # Swaras per raga section (Jasraj's sides and Raja Kale's hold two ragas each).
    secs = perf.get("ragas") or [{"start": 0.0, "end": None, "raga": perf.get("raga")}]
    swaras_at = []
    for sec in secs:
        sw = (ragas.get(sec.get("raga") or "") or {}).get("swaras") or (perf.get("raga_check") or {}).get("swaras")
        if not sw:
            raise SystemExit(f"{slug}: no swaras known for raga {sec.get('raga')!r}")
        swaras_at.append({"start": float(sec.get("start") or 0.0),
                          "end": None if sec.get("end") is None else float(sec["end"]), "swaras": sw})

    def swaras(t: float) -> list[str]:
        for sec in swaras_at:
            if sec["start"] <= t and (sec["end"] is None or t < sec["end"]):
                return sec["swaras"]
        return swaras_at[0]["swaras"] if t < swaras_at[0]["start"] else swaras_at[-1]["swaras"]

    # Explicit subtype expansion so `--types taan,sargam` covers `bol_taan` and `sargam_taan`
    # without causing e.g. `--types vistar` to accidentally clean `bandish`/`tarana`/`bol_alap`.
    subtypes = {"taan": {"taan", "bol_taan"}, "sargam": {"sargam", "sargam_taan"}}
    target_types = {t for req in todo for t in subtypes.get(req, {req})}

    sa, pos = float(perf["sa_hz"]), perf.get("swara_positions") or {}
    spans = [
        (float(p["start"]), float(p["end"]))
        for p in expr.get("phases", [])
        if p.get("type") in target_types
    ]
    cleaned = lambda n: not n.get("raga_only") and any(a <= n["t"] < b for a, b in spans)

    notes, out, before = perf["notes"], [], {"n": 0, "oor": 0.0, "time": 0.0}
    after = 0
    i = 0
    while i < len(notes):
        if cleaned(notes[i]):
            allowed = swaras(notes[i]["t"])
            j = i
            while j < len(notes) and cleaned(notes[j]) and swaras(notes[j]["t"]) is allowed:
                j += 1
            run = [{k: v for k, v in n.items() if k != "orn"} for n in notes[i:j]]
            before["n"] += len(run)
            before["time"] += sum(n["dur"] for n in run)
            before["oor"] += sum(n["dur"] for n in run if n["swara"] not in allowed)
            res = _taan(run, sa, allowed, pos)
            after += len(res)
            out += res
            i = j
        else:
            n = dict(notes[i])
            if not prev and n["dur"] < ORN_MAX_S:
                n["orn"] = 1
            out.append(n)
            i += 1
    stats = {
        f"{label}_phases": len(spans),
        f"{label}_notes": [before["n"], after],
        f"{label}_out_of_raga_share": round(before["oor"] / max(before["time"], 1e-9), 3),
        f"{label}_notes_per_s": [round(before["n"] / max(before["time"], 1e-9), 1),
                                 round(after / max(before["time"], 1e-9), 1)],
        "ornaments": sum(1 for n in out if n.get("orn")),
        "notes": [len(notes), len(out)],
    }
    meta = {**(prev or {}), "swaras_at": swaras_at, "taan_min_s": TAAN_MIN_S, "orn_max_s": ORN_MAX_S,
            **stats, "types": sorted(done | set(todo))}
    new = {**perf, "notes": out, "phase_notes": meta}
    new["stats"] = {**perf["stats"], "note_count": len(out),
                    "mean_abs_cents": round(statistics.mean(abs(n["cents_off"]) for n in out), 2)}
    return new, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slugs", nargs="+")
    ap.add_argument("--apply", action="store_true", help="replace performance.json instead of writing performance.phase.json")
    ap.add_argument(
        "--types",
        default="taan",
        help="phase types to clean, comma-separated (taan also cleans bol_taan; sargam also cleans sargam_taan)",
    )
    args = ap.parse_args()
    types = tuple(t.strip() for t in args.types.split(",") if t.strip())
    for slug in args.slugs:
        new, st = phase_notes(slug, types)
        dest = DATA / slug / ("performance.json" if args.apply else "performance.phase.json")
        dest.write_text(json.dumps(new, separators=(",", ":")))
        print(f"=== {slug} -> {dest.name}: {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
