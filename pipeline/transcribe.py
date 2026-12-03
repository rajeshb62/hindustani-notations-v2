"""Group a filtered f0 track into Hz-first sargam notes."""

from __future__ import annotations

import base64
import bisect
import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from .swara import JUST_RATIOS as JUST_ORDER
from .swara import nearest_swara


@dataclass
class Frame:
    t: float
    hz: float
    conf: float


@dataclass
class Note:
    t: float
    dur: float
    hz: float
    conf: float
    cents_off: float
    swara: str
    octave: int
    label: str
    snap_quality: float
    # None = a note. Otherwise why it is an error, not something the singer
    # sang: "range" (flag_range: bleed / 2nd harmonic), "octave"
    # (flag_octave_flips), "listener" (corrections.py), "passing"
    # (absorb_passing: passed through, not meant) or "waver" (absorb_wavers:
    # a dip inside a held note). Players hide flagged notes.
    flag: str | None = None
    # Measured entry glide duration (seconds) from raw f0 / absorbed passing run.
    glide: float | None = None
    # True when a held swara was split at a vocal syllable/consonant re-articulation.
    onset: bool = False


def load_frames(path: Path) -> list[Frame]:
    frames: list[Frame] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hz = float(row["frequency"])
                if hz <= 50:
                    continue
                frames.append(
                    Frame(float(row["time"]), hz, float(row["confidence"]))
                )
            except (KeyError, ValueError):
                continue
    frames.sort(key=lambda x: x.t)
    return frames


def _deglitch(frames: list[Frame], sa_hz: float, window_sec: float = 1.4) -> list[Frame]:
    if not frames:
        return []
    cents = [1200.0 * math.log2(f.hz / sa_hz) for f in frames]
    times = [f.t for f in frames]
    n = len(cents)
    shifts = [0] * n
    left = right = 0
    for i, t in enumerate(times):
        while left < n and times[left] < t - window_sec:
            left += 1
        while right < n and times[right] <= t + window_sec:
            right += 1
        local = cents[left:right]
        ref = statistics.median(local) if local else cents[i]
        best_k = min(range(-3, 4), key=lambda k: abs(cents[i] + 1200.0 * k - ref))
        best = cents[i] + 1200.0 * best_k
        if best_k != 0 and abs(cents[i] - ref) > 650 and abs(best - ref) + 80 < abs(cents[i] - ref):
            shifts[i] = best_k

    # Guard contiguous runs of the same non-zero shift so smooth vocal phrases
    # moving >650 cents away from the local median (e.g. fast sargam/taans
    # descending from S' to g or N.) are never broken by an artificial octave
    # jump at their edges.
    out_cents = list(cents)
    i = 0
    while i < n:
        k = shifts[i]
        if k == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and shifts[j + 1] == k and times[j + 1] - times[j] <= 0.05:
            j += 1
        raw_edges: list[float] = []
        new_edges: list[float] = []
        if i > 0 and times[i] - times[i - 1] <= 0.05 and shifts[i - 1] == 0:
            raw_edges.append(abs(cents[i] - cents[i - 1]))
            new_edges.append(abs((cents[i] + 1200.0 * k) - cents[i - 1]))
        if j + 1 < n and times[j + 1] - times[j] <= 0.05 and shifts[j + 1] == 0:
            raw_edges.append(abs(cents[j + 1] - cents[j]))
            new_edges.append(abs(cents[j + 1] - (cents[j] + 1200.0 * k)))
        if not raw_edges or (all(re >= 500.0 for re in raw_edges) and sum(new_edges) < sum(raw_edges)):
            for m in range(i, j + 1):
                out_cents[m] = cents[m] + 1200.0 * k
        i = j + 1

    return [
        Frame(f.t, sa_hz * (2 ** (c / 1200.0)), f.conf) if c != oc else f
        for f, c, oc in zip(frames, out_cents, cents)
    ]


SLIP_MAX = 0.12     # longest general octave slip
SLIP_JUMP = 700.0   # a step this big between adjacent frames is not a glide
SLIP_TOL = 450.0    # ...and after moving it an octave it must be this close
SLIP_STEADY = 150.0 # pitch either side counts as steady below this step per frame
HELD_SLIP_MAX = 2.5       # longest flat exact-octave flip inside a held note
HELD_SLIP_TOL = 150.0     # exact-octave edge & flat-interior tolerance (cents)
HELD_SLIP_OUTER_TOL = 100.0  # outer held pitches must match within this (cents)
HELD_SLIP_MIN_SIDE = 25   # >= 250 ms steady pitch required on each side


def _fix_octave_slips(frames: list[Frame]) -> list[Frame]:
    """Move octave slips back:
    1) Short slips (<= SLIP_MAX): the pitch jumps about an octave between two
       adjacent frames and jumps back within SLIP_MAX (Ghulam Ali 11:54.0).
    2) Held-note exact-octave flips (<= HELD_SLIP_MAX): an unbroken 10-30 ms
       jump by +-1200c (+-150c) into a flat held pitch and an immediate jump
       back to the same held pitch (+-100c) with >=250 ms steady pitch on each
       side (e.g. FCPE 1.2s octave-halving inside a sustained S' in Jasraj B
       44:15), which is too long for SLIP_MAX and can fool _deglitch's 1.4 s
       median when neighboring octave glitches cluster."""
    if len(frames) < 3:
        return frames
    c = [1200.0 * math.log2(f.hz) for f in frames]
    t = [f.t for f in frames]

    def slip(a: int, b: int, tol: float = SLIP_TOL, min_jump: float = SLIP_JUMP) -> int:
        d = c[b] - c[a]
        if t[b] - t[a] > 0.03 or abs(d) < min_jump:
            return 0
        k = -1 if d > 0 else 1
        return k if abs(d + 1200.0 * k) <= tol else 0

    def held(m: int, step: int, limit: int = 40) -> int:  # frames of steady pitch from m outwards
        n = 1
        while 0 <= m + step < len(c) and abs(t[m + step] - t[m]) <= 0.015 \
                and abs(c[m + step] - c[m]) < SLIP_STEADY and n < limit:
            m += step
            n += 1
        return n

    out = list(c)
    i = 1
    while i < len(c) - 1:
        k = slip(i - 1, i)
        if not k:
            i += 1
            continue
        j = i
        while j + 1 < len(c) and t[j + 1] - t[i] <= SLIP_MAX and slip(j, j + 1) != -k:
            j += 1
        run = j - i + 1
        if j + 1 < len(c) and slip(j, j + 1) == -k and t[j] - t[i] < SLIP_MAX \
                and min(held(i - 1, -1), held(j + 1, 1)) >= max(3, run):
            for m in range(i, j + 1):
                out[m] = c[m] + 1200.0 * k
            i = j + 2  # the jump back is not the start of another slip
            continue

        # Held-note exact-octave flip (longer than SLIP_MAX, strictly flat inside).
        ek = slip(i - 1, i, tol=HELD_SLIP_TOL, min_jump=1200.0 - HELD_SLIP_TOL)
        if ek:
            j2 = i
            flat = True
            while j2 + 1 < len(c) and t[j2 + 1] - t[i] <= HELD_SLIP_MAX \
                    and slip(j2, j2 + 1, tol=HELD_SLIP_TOL, min_jump=1200.0 - HELD_SLIP_TOL) != -ek:
                if t[j2 + 1] - t[j2] > 0.03 or abs(c[j2 + 1] - c[i]) > HELD_SLIP_TOL:
                    flat = False
                    break
                j2 += 1
            if flat and j2 + 1 < len(c) \
                    and slip(j2, j2 + 1, tol=HELD_SLIP_TOL, min_jump=1200.0 - HELD_SLIP_TOL) == -ek \
                    and abs(c[j2 + 1] - c[i - 1]) <= HELD_SLIP_OUTER_TOL \
                    and min(held(i - 1, -1, 50), held(j2 + 1, 1, 50)) >= HELD_SLIP_MIN_SIDE:
                for m in range(i, j2 + 1):
                    out[m] = c[m] + 1200.0 * ek
                i = j2 + 2
                continue
        i += 1
    return [Frame(f.t, 2 ** (x / 1200.0), f.conf) if x != y else f for f, x, y in zip(frames, out, c)]


def _median_smooth(frames: list[Frame], win: int = 5) -> list[Frame]:
    if win < 3 or len(frames) < win:
        return frames
    if win % 2 == 0:
        win += 1
    half = win // 2
    hz = [f.hz for f in frames]
    out = []
    for i, f in enumerate(frames):
        sl = hz[max(0, i - half) : min(len(hz), i + half + 1)]
        out.append(Frame(f.t, statistics.median(sl), f.conf))
    return out


def prepare_frames(frames: list[Frame], sa_hz: float) -> list[Frame]:
    """Fix octave hops (long-window, then short slips), then remove
    single-frame spikes.

    The 3-frame median only kills 1-frame glitches; anything longer (kan swaras,
    gamak) survives. A wider window erased real 20 ms ornaments.
    """
    return _median_smooth(_fix_octave_slips(_deglitch(frames, sa_hz)), 3)


# Frame times are 10 ms steps in float; 0.02 can come out as 0.01999.
_EPS = 1e-6


@dataclass
class _Group:
    t0: float
    t1: float
    swara: str
    octave: int
    hz: list[float]
    conf: list[float]

    @property
    def dur(self) -> float:
        return (self.t1 - self.t0) + 0.01


def _merge_bridges(groups: list[_Group], bridge_max: float, gap_max: float) -> list[_Group]:
    """A-x-A → A when x is a sub-`bridge_max` flicker inside a held note.

    Ported from the legacy postprocess_notation.py that produced the known-good
    by-ear result. Repeats until stable.
    """
    changed = True
    while changed:
        changed = False
        out: list[_Group] = []
        i = 0
        while i < len(groups):
            if i + 2 < len(groups):
                a, x, b = groups[i], groups[i + 1], groups[i + 2]
                if (
                    a.swara == b.swara
                    and a.octave == b.octave
                    and x.dur + _EPS < bridge_max
                    and b.t0 - (a.t0 + a.dur) <= gap_max
                ):
                    out.append(_Group(a.t0, b.t1, a.swara, a.octave, a.hz + b.hz, a.conf + b.conf))
                    i += 3
                    changed = True
                    continue
            out.append(groups[i])
            i += 1
        groups = out
    return groups


def sa_at(t: float, sa_hz: float, sa_curve: list[list[float]] | None = None) -> float:
    """Interpolated Sa (Hz) at time `t` from a slow drift curve [[t, hz], ...]."""
    if not sa_curve:
        return sa_hz
    if len(sa_curve) == 1 or t <= sa_curve[0][0]:
        return sa_curve[0][1]
    if t >= sa_curve[-1][0]:
        return sa_curve[-1][1]
    lo, hi = 0, len(sa_curve) - 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if sa_curve[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, h0 = sa_curve[lo]
    t1, h1 = sa_curve[hi]
    if t1 <= t0:
        return h0
    frac = (t - t0) / (t1 - t0)
    return h0 * (h1 / h0) ** frac


def frames_to_notes(
    frames: list[Frame],
    sa_hz: float,
    gap_tol: float = 0.075,
    min_dur: float = 0.020,
    max_cents_for_merge: float = 45.0,
    bridge_max: float = 0.020,
    bridge_gap: float = 0.085,
    *,
    prepared: bool = False,
    positions: dict[str, float] | None = None,
    sa_curve: list[list[float]] | None = None,
) -> list[Note]:
    # `positions`: swara cents measured for this performance (calibrate.py);
    # None = the just-intonation table.
    # Defaults follow the by-ear known-good pipeline (gap 0.0748, bridge merge,
    # then a 20 ms floor). Two-frame kan swaras survive; lone frames do not.
    if not prepared:
        frames = prepare_frames(frames, sa_hz)
    if not frames:
        return []

    groups: list[_Group] = []
    cur: _Group | None = None
    for f in frames:
        local_sa = sa_at(f.t, sa_hz, sa_curve)
        hit = nearest_swara(f.hz, local_sa, positions)
        # Same swara in a different octave is a different note; merging across
        # octaves over-smooths and sounded worse by ear.
        if (
            cur is not None
            and hit.swara == cur.swara
            and hit.octave == cur.octave
            and abs(hit.cents_off) <= max_cents_for_merge
            and (f.t - cur.t1) <= gap_tol
        ):
            cur.t1 = f.t
            cur.hz.append(f.hz)
            cur.conf.append(f.conf)
        else:
            cur = _Group(f.t, f.t, hit.swara, hit.octave, [f.hz], [f.conf])
            groups.append(cur)

    groups = _merge_bridges(groups, bridge_max, bridge_gap)

    notes: list[Note] = []
    for g in groups:
        if g.dur + _EPS < min_dur:
            continue
        # confidence-weighted mean Hz
        w = [max(0.05, c) for c in g.conf]
        hz = sum(h * wi for h, wi in zip(g.hz, w)) / sum(w)
        local_sa = sa_at((g.t0 + g.t1) * 0.5, sa_hz, sa_curve)
        hit = nearest_swara(hz, local_sa, positions)
        # snap quality: 1 at 0 cents, 0 at 50 cents
        snap = max(0.0, 1.0 - abs(hit.cents_off) / 50.0)
        mean_conf = sum(g.conf) / len(g.conf)
        # Measure how long the voice spent entering this swara (>20 cents off
        # the target swara center at the start of the group).
        target_hz = hit.ideal_hz
        lead_frames = 0
        max_lead = max(1, int(len(g.hz) * 0.6))
        for h in g.hz[:max_lead]:
            if abs(1200.0 * math.log2(h / target_hz)) > 20.0:
                lead_frames += 1
            else:
                break
        glide = round(min(0.35, lead_frames * 0.01), 3) if lead_frames >= 2 else None
        notes.append(
            Note(
                t=round(g.t0, 3),
                dur=round(g.dur, 3),
                hz=round(hz, 3),
                conf=round(mean_conf * snap, 4),
                cents_off=round(hit.cents_off, 2),
                swara=hit.swara,
                octave=hit.octave,
                label=hit.label,
                snap_quality=round(snap, 4),
                glide=glide,
            )
        )
    return flag_octave_flips(flag_range(notes, sa_hz), sa_hz)


def singer_range(
    notes: list[Note], sa_hz: float, margin: float = 500.0, short: float = 0.080
) -> tuple[float, float]:
    """(low, high) cents from Sa the singer plausibly reaches.

    Time-weighted 1st-99th percentile of trusted notes, widened by `margin`
    (5 semitones). Relative to each singer: ICCR really does sing two octaves
    above its Sa, Jasraj almost never does.
    """
    # Skip short notes caught between swaras (>25 cents off): thousands of
    # glide fragments otherwise stretch the percentiles enough to admit bleed
    # (Paluskar's r'' at 2521 cents sits right at the edge).
    pts = sorted(
        (1200.0 * math.log2(n.hz / sa_hz), n.dur)
        for n in notes
        if n.flag in (None, "range")
        and not (n.dur + _EPS < short and abs(n.cents_off) > 25.0)
    )
    if not pts:
        return (-math.inf, math.inf)
    total = sum(w for _, w in pts)

    def pct(p: float) -> float:
        acc = 0.0
        for c, w in pts:
            acc += w
            if acc >= p * total:
                return c
        return pts[-1][0]

    return (pct(0.01) - margin, pct(0.99) + margin)


def flag_range(
    notes: list[Note],
    sa_hz: float,
    margin: float = 500.0,
    *,
    extra: float = 1200.0,
    max_step: float = 550.0,
    max_gap: float = 0.30,
) -> list[Note]:
    """Flag notes outside the singer's own range, whatever their length.

    These are an accompanying instrument (harmonium/sarangi doubling Sa an
    octave up) or the tracker locking onto the voice's 2nd harmonic — e.g.
    Jasraj side A 25:33, where held S' keeps jumping to S'' at exactly 2x.

    Rare genuine Taar-Saptak climbs (e.g. a 1-second climax in a 45-minute
    recording) sit above pct(0.99)+margin, so out-of-range notes within
    `extra` cents that connect melodically (gap <= max_gap, step <= max_step)
    to an in-range neighbor are kept; abrupt octave leaps stay flagged.
    """
    lo, hi = singer_range(notes, sa_hz, margin)
    cents = [1200.0 * math.log2(n.hz / sa_hz) for n in notes]
    out_idx: list[int] = []
    for i, n in enumerate(notes):
        if n.flag is None and not (lo <= cents[i] <= hi):
            n.flag = "range"
            out_idx.append(i)
    if out_idx and extra > 0:
        changed = True
        while changed:
            changed = False
            for i in out_idx:
                n = notes[i]
                if n.flag != "range":
                    continue
                if not (lo - extra <= cents[i] <= hi + extra):
                    continue
                connected = False
                if i > 0 and notes[i - 1].flag != "range":
                    dt = n.t - (notes[i - 1].t + notes[i - 1].dur)
                    if dt <= max_gap and abs(cents[i] - cents[i - 1]) <= max_step:
                        connected = True
                if not connected and i + 1 < len(notes) and notes[i + 1].flag != "range":
                    dt = notes[i + 1].t - (n.t + n.dur)
                    if dt <= max_gap and abs(cents[i + 1] - cents[i]) <= max_step:
                        connected = True
                if connected:
                    n.flag = None
                    changed = True
    return notes


def contour_range(notes: list[Note], sa_hz: float, margin: float = 500.0) -> tuple[float, float]:
    """Cents range for build_contour: singer_range widened to cover kept notes
    (including melodically connected high/low excursions rescued by flag_range)."""
    lo, hi = singer_range(notes, sa_hz, margin)
    kept = [1200.0 * math.log2(n.hz / sa_hz) for n in notes if n.flag is None]
    if kept:
        lo = min(lo, min(kept) - 60.0)
        hi = max(hi, max(kept) + 60.0)
    return (lo, hi)


def flag_octave_flips(
    notes: list[Note],
    sa_hz: float,
    short: float = 0.080,
    tol: float = 60.0,
    gap: float = 0.075,
) -> list[Note]:
    """Flag short notes that flicker exactly an octave away from their neighbour.

    E.g. Jasraj side A 21:46: P → M/M'/M/M' every 20-30 ms → P. No singer jumps
    an octave for 20 ms and back; it is bleed or a tracker harmonic. Grow the
    alternating cluster, then keep the octave that fits the notes just before
    and after it (P→M→P is a step, P→M'→P is a 1000-cent leap) and flag the other.
    """
    cents = [1200.0 * math.log2(n.hz / sa_hz) for n in notes]

    def joined(i: int, j: int) -> bool:
        a, b = notes[min(i, j)], notes[max(i, j)]
        return b.t - (a.t + a.dur) <= gap

    def octave_apart(i: int, j: int) -> bool:
        return abs(abs(cents[i] - cents[j]) - 1200.0) <= tol

    i = 0
    while i + 1 < len(notes):
        a, b = notes[i], notes[i + 1]
        if not (
            joined(i, i + 1)
            and octave_apart(i, i + 1)
            and min(a.dur, b.dur) + _EPS < short
            and "range" not in (a.flag, b.flag)
        ):
            i += 1
            continue
        low, high = sorted((cents[i], cents[i + 1]))

        def on_level(k: int) -> bool:
            return (
                notes[k].dur + _EPS < short
                and notes[k].flag != "range"
                and (abs(cents[k] - low) <= tol or abs(cents[k] - high) <= tol)
            )

        lo_i, hi_i = i, i + 1
        while lo_i - 1 >= 0 and joined(lo_i - 1, lo_i) and on_level(lo_i - 1):
            lo_i -= 1
        while hi_i + 1 < len(notes) and joined(hi_i, hi_i + 1) and on_level(hi_i + 1):
            hi_i += 1
        refs = [cents[k] for k in (lo_i - 1, hi_i + 1)
                if 0 <= k < len(notes) and joined(k, lo_i if k < lo_i else hi_i)]
        if refs:
            ref = sum(refs) / len(refs)
            bad = high if abs(high - ref) > abs(low - ref) else low
            for k in range(lo_i, hi_i + 1):
                if abs(cents[k] - bad) <= tol and notes[k].dur + _EPS < short:
                    notes[k].flag = "octave"
        i = hi_i + 1
    return notes


PASS_MAX = 0.12   # longest out-of-raga note still read as passed through
PASS_GAP = 0.05   # neighbours must be this close to the passing run


def _raga_at(t: float, raga: str | None, raga_sections: list[dict] | None) -> str | None:
    if raga_sections:
        for sec in raga_sections:
            if float(sec.get("start", 0.0)) <= t <= float(sec.get("end", 1e12)):
                return sec.get("raga") or raga
    return raga


def absorb_wavers(
    notes: list[Note],
    raga: str | None,
    *,
    raga_sections: list[dict] | None = None,
) -> list[Note]:
    """A short dip to the next semitone that is not in the raga, returning to
    the same note (Yaman N -> n 40 ms -> N, or P -> d -> P), is a waver in a
    held note, not a move: the three notes become one continuous note.

    The dip (<= PASS_MAX, one semitone either side, out of raga, joined on
    both sides, and on the held note's side of the dip note's centre: N n N
    only if that n is sharp) is flagged "waver"; the two sides merge into the first, so
    the player does not re-strike the note. Across six recordings the dip's
    median depth is ~60 cents from the sung note: it barely crosses the
    labelling boundary. The pitch curve is unchanged.
    """
    if not raga and not raga_sections:
        return notes
    from .raga import NAMES as GRID, RAGAS

    live = [n for n in notes if n.flag is None]

    def step(n: Note) -> int:
        return n.octave * 12 + GRID.index(n.swara)

    merged: set[int] = set()
    i = 0
    while i < len(live) - 2:
        a, m, b = live[i], live[i + 1], live[i + 2]
        rk = _raga_at(m.t, raga, raga_sections)
        if (
            not rk
            or rk != _raga_at(a.t, raga, raga_sections)
            or rk != _raga_at(b.t, raga, raga_sections)
        ):
            i += 1
            continue
        scale = RAGAS[rk]
        if (
            a.swara in scale
            and (a.swara, a.octave) == (b.swara, b.octave)
            and m.swara not in scale
            and m.dur <= PASS_MAX
            and abs(step(m) - step(a)) == 1
            # the dip stays on the held note's side of the dip note's centre
            and (m.cents_off > 0) == (step(a) > step(m))
            and m.t - (a.t + a.dur) <= PASS_GAP
            and b.t - (m.t + m.dur) <= PASS_GAP
        ):
            m.flag = "waver"
            w = a.dur + b.dur
            a.hz = round((a.hz * a.dur + b.hz * b.dur) / w, 3)
            a.cents_off = round((a.cents_off * a.dur + b.cents_off * b.dur) / w, 2)
            a.conf = round((a.conf * a.dur + b.conf * b.dur) / w, 4)
            a.snap_quality = round((a.snap_quality * a.dur + b.snap_quality * b.dur) / w, 4)
            a.dur = round(b.t + b.dur - a.t, 3)
            merged.add(id(b))
            del live[i + 1:i + 3]
            continue  # a may waver again with the note after b
        i += 1
    return [n for n in notes if id(n) not in merged]


def absorb_passing(
    notes: list[Note],
    raga: str | None,
    *,
    raga_sections: list[dict] | None = None,
) -> list[Note]:
    """Out-of-raga notes the voice only passes through between two neighbouring
    raga notes (Yaman 1:44: N -> n 30 ms -> D) are absorbed into those
    neighbours: the singer means N D, not N n D.

    A run of short (<= PASS_MAX) out-of-raga notes is flagged "passing" when
    the notes on either side are different raga swaras with no raga swara
    between them, and every note in the run lies between them in pitch. Its
    time is split between the neighbours at the run's midpoint. Held
    out-of-raga notes are left alone, and so is the pitch curve.
    """
    if not raga and not raga_sections:
        return notes
    from .raga import NAMES as GRID, RAGAS

    live = [n for n in notes if n.flag is None]

    def step(n: Note) -> int:  # semitone index across octaves
        return n.octave * 12 + GRID.index(n.swara)

    def raga_between(a: int, b: int, scale: set[str]) -> bool:
        lo, hi = sorted((a, b))
        return any(GRID[k % 12] in scale for k in range(lo + 1, hi))

    i = 1
    while i < len(live) - 1:
        rk = _raga_at(live[i].t, raga, raga_sections)
        if not rk:
            i += 1
            continue
        scale = RAGAS[rk]
        j = i
        while (
            j < len(live)
            and _raga_at(live[j].t, raga, raga_sections) == rk
            and live[j].swara not in scale
            and live[j].dur <= PASS_MAX
        ):
            j += 1
        if j == i or j >= len(live):
            i = max(j, i + 1)
            continue
        prev, nxt, run = live[i - 1], live[j], live[i:j]
        a, b = step(prev), step(nxt)
        if (
            _raga_at(prev.t, raga, raga_sections) == rk
            and _raga_at(nxt.t, raga, raga_sections) == rk
            and prev.swara in scale
            and nxt.swara in scale
            and a != b
            and not raga_between(a, b, scale)
            and all(min(a, b) < step(n) < max(a, b) for n in run)
            and run[0].t - (prev.t + prev.dur) <= PASS_GAP
            and nxt.t - (run[-1].t + run[-1].dur) <= PASS_GAP
        ):
            mid = (run[0].t + run[-1].t + run[-1].dur) / 2.0
            end = nxt.t + nxt.dur
            run_dur = (run[-1].t + run[-1].dur) - run[0].t
            prev.dur = round(mid - prev.t, 3)
            nxt.t, nxt.dur = round(mid, 3), round(end - mid, 3)
            nxt.glide = round(min(0.35, max(nxt.glide or 0.0, run_dur + (nxt.glide or 0.0) * 0.5)), 3)
            for n in run:
                n.flag = "passing"
        i = j
    return notes


def detect_syllable_onsets(
    vocals_wav: Path,
    *,
    flux_min: float = 2.2,
    dip_min: float = 4.5,
    rise_min: float = 5.5,
    nasal_flux_min: float = 3.5,
    nasal_dip_min: float = 3.0,
    nasal_rise_min: float = 1.0,
    min_rel_db: float = -24.0,
    sr: int = 16000,
    hop: int = 160,
) -> list[float]:
    """Find vocal consonant/syllable re-articulation onsets (seconds) in vocals_wav.

    Combines positive log-mel spectral flux (250-6000 Hz) with a preceding
    loudness dip (consonant closure) and sharp vowel rise, so smooth alap
    vibrato/meend is left untouched while repeated syllables on the same swara
    (sargam, bol-baant, crisp bandish lyrics) are caught. Also catches voiced
    nasal/liquid openings (e.g. repeated "ma-ma-ma"), where total RMS dips less
    than an unvoiced stop but upper-formant spectral flux spikes strongly.
    """
    if not vocals_wav or not vocals_wav.is_file():
        return []
    import librosa
    import numpy as np
    from scipy.signal import find_peaks

    y, file_sr = librosa.load(vocals_wav, sr=sr, mono=True)
    if y.size < hop * 4:
        return []
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=hop)[0]
    db = 20.0 * np.log10(rms + 1e-9)
    rel_db = db - float(np.percentile(db, 95))
    db_s = np.convolve(rel_db, [0.25, 0.5, 0.25], mode="same")

    S = librosa.feature.melspectrogram(
        y=y, sr=file_sr, n_fft=512, hop_length=hop, n_mels=40, fmin=250.0, fmax=6000.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    flux = np.maximum(0.0, np.diff(S_db, axis=1, prepend=S_db[:, :1])).mean(axis=0)
    flux_s = np.convolve(flux, [0.2, 0.6, 0.2], mode="same")

    peaks, _ = find_peaks(flux_s, height=flux_min, distance=8, prominence=1.0)
    step = hop / file_sr
    n = len(db_s)
    onsets: list[float] = []
    for p in peaks:
        if rel_db[p] < min_rel_db:
            continue
        pre_min = float(db_s[max(0, p - 6) : p + 1].min())
        pre_max = float(db_s[max(0, p - 18) : max(1, p - 1)].max())
        post_max = float(db_s[p : min(n, p + 9)].max())
        dip = pre_max - pre_min
        rise = post_max - pre_min
        if (dip >= dip_min and rise >= rise_min) or (
            float(flux_s[p]) >= nasal_flux_min and dip >= nasal_dip_min and rise >= nasal_rise_min
        ):
            onsets.append(round(float(p) * step, 3))
    return onsets


def split_on_onsets(
    notes: list[Note],
    onsets: list[float],
    min_part: float = 0.07,
) -> list[Note]:
    """Split live held notes at detected vocal syllable onsets.

    Leaves flagged error notes untouched (so error_spans is unaffected). Marks
    each split continuation with onset=True and clears its entry glide so Notes
    mode re-articulates the repeated swara instead of slurring across it.
    """
    if not onsets:
        return notes
    out: list[Note] = []
    for n in notes:
        if n.flag is not None or n.dur < 2.0 * min_part:
            out.append(n)
            continue
        t0 = n.t
        t1 = t0 + n.dur
        lo = bisect.bisect_left(onsets, t0 + min_part)
        hi = bisect.bisect_right(onsets, t1 - min_part)
        cuts: list[float] = []
        last = t0
        for c in onsets[lo:hi]:
            if c - last >= min_part and t1 - c >= min_part:
                cuts.append(c)
                last = c
        if not cuts:
            out.append(n)
            continue
        pts = [t0, *cuts, t1]
        for k in range(len(pts) - 1):
            out.append(
                Note(
                    t=round(pts[k], 3),
                    dur=round(pts[k + 1] - pts[k], 3),
                    hz=n.hz,
                    conf=n.conf,
                    cents_off=n.cents_off,
                    swara=n.swara,
                    octave=n.octave,
                    label=n.label,
                    snap_quality=n.snap_quality,
                    flag=None,
                    glide=n.glide if k == 0 else None,
                    onset=n.onset if k == 0 else True,
                )
            )
    return out


def _in_spans(t: float, c: float, spans: list[tuple[float, float, float | None]]) -> bool:
    """True if a frame at time t / pitch c falls in an error span.

    Spans are (start, end, level): level None drops everything in the span;
    otherwise only frames within 60 cents of that pitch (the flip's octave).
    """
    k = bisect.bisect_right(spans, (t, math.inf, math.inf))
    for s0, s1, level in spans[max(0, k - 3):k]:
        if s0 - _EPS <= t <= s1 + _EPS and (level is None or abs(c - level) <= 60.0):
            return True
    return False


def error_spans(notes: list[Note], sa_hz: float) -> list[tuple[float, float, float | None]]:
    """Where the pitch curve must stay silent: notes flagged as errors.

    Out-of-range notes drop their whole span. Octave flips drop only frames at
    the flipped pitch, widened by a few frames: flicker fragments too short to
    become notes still sit at that pitch just beside them.
    """
    spans: list[tuple[float, float, float | None]] = []
    for n in notes:
        if n.flag == "range":
            spans.append((n.t, n.t + n.dur - 0.01, None))
        elif n.flag in ("octave", "listener"):
            spans.append((n.t - 0.04, n.t + n.dur + 0.04, 1200.0 * math.log2(n.hz / sa_hz)))
    return sorted(spans)


def build_contour(
    frames: list[Frame],
    sa_hz: float,
    cents_range: tuple[float, float] | None = None,
    drop: list[tuple[float, float, float | None]] | None = None,
    sa_curve: list[list[float]] | None = None,
) -> dict:
    """Pitch curve for glide-faithful playback: runs of whole cents above Sa.

    Each run is [start_time, [cents, ...]] sampled every `step` seconds; a gap
    longer than 1.5 steps starts a new run (the player treats it as silence).
    Frames outside `cents_range` (see singer_range), or inside a `drop`
    interval (notes flagged range/octave), are left out as silence.
    """
    if not frames:
        return {"step": 0.01, "runs": []}
    diffs = sorted(b.t - a.t for a, b in zip(frames, frames[1:]) if b.t > a.t)
    step = round(diffs[len(diffs) // 2], 4) if diffs else 0.01
    runs: list[list] = []
    prev_t = None
    for f in frames:
        local_sa = sa_at(f.t, sa_hz, sa_curve)
        c = round(1200.0 * math.log2(f.hz / local_sa))
        if cents_range and not (cents_range[0] <= c <= cents_range[1]):
            continue
        if drop and _in_spans(f.t, c, drop):
            continue
        if prev_t is None or f.t - prev_t > 1.5 * step:
            runs.append([round(f.t, 3), [c]])
        else:
            runs[-1][1].append(c)
        prev_t = f.t
    return {"step": step, "runs": runs}


def build_envelope(
    vocals_wav: Path,
    step: float = 0.02,
    floor_db: float = 33.0,
    headroom_db: float = 3.0,
) -> dict | None:
    """Compact vocal RMS loudness envelope (uint8 base64, 0..255) for dynamic synth playback.

    Maps [p95 - floor_db, p95 + headroom_db] linearly to 0..255 at `step`-second
    intervals, lightly smoothed (3-tap) so swells, breaths, and consonant dips
    stay crisp without zipper noise.
    """
    if not vocals_wav or not vocals_wav.is_file():
        return None
    import numpy as np
    import soundfile as sf

    rms_chunks: list[np.ndarray] = []
    with sf.SoundFile(str(vocals_wav)) as f:
        sr = f.samplerate
        hop = max(1, int(round(sr * step)))
        block_hops = 500  # ~10 s per streaming chunk
        tail = np.empty((0,), dtype=np.float32)
        for block in f.blocks(blocksize=hop * block_hops, dtype="float32", always_2d=True):
            mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
            buf = np.concatenate((tail, mono)) if tail.size else mono
            n_frames = buf.size // hop
            if n_frames:
                frames = buf[: n_frames * hop].reshape(n_frames, hop)
                rms_chunks.append(np.sqrt(np.mean(frames * frames, axis=1)))
            tail = buf[n_frames * hop :]
        if tail.size:
            rms_chunks.append(np.array([float(np.sqrt(np.mean(tail * tail)))], dtype=np.float32))
    if not rms_chunks:
        return None
    rms = np.concatenate(rms_chunks)
    db = 20.0 * np.log10(rms + 1e-9)
    ref = float(np.percentile(db, 95))
    norm = np.clip((db - (ref - floor_db)) / (floor_db + headroom_db), 0.0, 1.0)
    if norm.size >= 3:
        norm = np.convolve(norm, np.array([0.2, 0.6, 0.2], dtype=np.float64), mode="same")
    quant = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    return {
        "step": round(step, 4),
        "ref_db": round(ref, 1),
        "b64": base64.b64encode(quant.tobytes()).decode("ascii"),
    }


def write_performance(
    notes: list[Note],
    dest: Path,
    *,
    title: str,
    audio_rel: str,
    sa_hz: float,
    sa_meta: dict,
    extra: dict | None = None,
    contour: dict | None = None,
    envelope: dict | None = None,
    calibration: dict | None = None,
    raga: str | None = None,
    raga_sections: list[dict] | None = None,
) -> None:
    """`notes` must still include flagged errors: build the contour's
    error_spans from them first. They are dropped here."""
    kept = [n for n in notes if n.flag is None]
    removed = [n for n in notes if n.flag is not None]
    payload = {
        "schema": "hindustani-notation-v1",
        "title": title,
        "audio": audio_rel,
        "sa_hz": sa_hz,
        "sa_source": sa_meta.get("sa_source"),
        "sa_estimate": sa_meta,
        "swara_system": "measured" if calibration else "just",
        # Errors (flag_range / flag_octave_flips) are removed from the
        # transcription; only an audit list of what was removed is kept.
        "notes": [
            {
                k: v
                for k, v in asdict(n).items()
                if k != "flag" and not (k == "glide" and v is None) and not (k == "onset" and not v)
            }
            for n in kept
        ],
        "removed_notes": [[n.t, n.dur, n.label, n.flag] for n in removed],
        "stats": {
            "note_count": len(kept),
            "mean_abs_cents": round(
                statistics.mean(abs(n.cents_off) for n in kept) if kept else 0.0, 2
            ),
            "mean_conf": round(
                statistics.mean(n.conf for n in kept) if kept else 0.0, 4
            ),
            "low_conf_notes": sum(1 for n in kept if n.conf < 0.35),
            "removed": {
                k: sum(1 for n in removed if n.flag == k) for k in ("range", "octave", "listener", "passing", "waver")
            },
        },
    }
    if raga_sections:
        from .raga import RAGAS

        held = [n for n in notes if n.flag is None and n.dur >= 0.15]
        total = sum(n.dur for n in held) or 1.0
        outside: dict[str, float] = {}
        sec_checks = []
        for sec in raga_sections:
            rk = sec["raga"]
            s0, s1 = float(sec["start"]), float(sec["end"])
            s_held = [n for n in held if s0 <= n.t <= s1]
            s_tot = sum(n.dur for n in s_held) or 1.0
            s_out: dict[str, float] = {}
            for n in s_held:
                if n.swara not in RAGAS[rk]:
                    s_out[n.swara] = s_out.get(n.swara, 0.0) + n.dur
                    outside[n.swara] = outside.get(n.swara, 0.0) + n.dur
            sec_checks.append({
                "start": s0,
                "end": s1,
                "raga": rk,
                "held_time_on_raga": round(1 - sum(s_out.values()) / s_tot, 4),
                "outside_seconds": {k: round(v, 1) for k, v in sorted(s_out.items(), key=lambda kv: -kv[1])},
            })
        payload["raga"] = raga or raga_sections[0]["raga"]
        payload["ragas"] = raga_sections
        payload["raga_check"] = {
            "held_time_on_raga": round(1 - sum(outside.values()) / total, 4),
            "sections": sec_checks,
        }
    elif raga:
        from .raga import RAGAS

        # Check, not constraint: how much trusted, held singing sits on the
        # raga's swaras, and which other swaras appear (and for how long).
        held = [n for n in notes if n.flag is None and n.dur >= 0.15]
        total = sum(n.dur for n in held) or 1.0
        outside: dict[str, float] = {}
        for n in held:
            if n.swara not in RAGAS[raga]:
                outside[n.swara] = outside.get(n.swara, 0.0) + n.dur
        payload["raga"] = raga
        payload["raga_check"] = {
            "swaras": sorted(RAGAS[raga], key=list(JUST_ORDER).index),
            "held_time_on_raga": round(1 - sum(outside.values()) / total, 4),
            "outside_seconds": {k: round(v, 1) for k, v in sorted(outside.items(), key=lambda kv: -kv[1])},
        }
    if calibration:
        # Cents above Sa the player uses to label and synthesize each swara.
        payload["swara_positions"] = calibration["positions"]
        payload["calibration"] = calibration
        if calibration.get("sa_curve"):
            payload["sa_curve"] = calibration["sa_curve"]
    if contour:
        payload["contour"] = contour
    if envelope:
        payload["envelope"] = envelope
    if extra:
        payload["pipeline"] = extra
    # Compact separators: the contour alone is ~100k numbers.
    dest.write_text(json.dumps(payload, separators=(",", ":")))
