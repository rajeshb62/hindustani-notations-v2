"""Fit Sa and the swara positions to this performance.

The just table is a starting point, not how any singer sings: Jasraj side A
holds komal Ga at ~310 cents (table 294), komal Dha at ~808 (792), and every
held Sa and Pa ~8 cents sharp of the pinned Sa. Intonation depends on raga
and singer, so positions are measured per performance, from its own held,
trusted notes:

1. Sa: the median offset of held Sa and Pa (the fixed reference swaras) is a
   Sa error, not intonation, so shift Sa by it.
2. Other swaras: median of their held notes, clamped to +/-30 cents of the
   table so a bad batch cannot turn one swara into its neighbour. Swaras with
   too few held notes keep the table value.
3. Relabel everything against the measured positions.
"""

from __future__ import annotations

import statistics

from .swara import SWARA_CENTS
from .transcribe import Frame, Note, frames_to_notes

FIXED = ("S", "P")


def _held(notes: list[Note], min_dur: float) -> list[Note]:
    return [n for n in notes if n.flag is None and n.dur >= min_dur]


def refine_sa(
    notes: list[Note], sa_hz: float, min_notes: int = 20, min_dur: float = 0.15
) -> tuple[float, dict]:
    held = [n for n in _held(notes, min_dur) if n.swara in FIXED]
    if len(held) < min_notes:
        return sa_hz, {"shift_cents": 0.0, "n": len(held), "applied": False}
    shift = statistics.median(n.cents_off for n in held)
    return (
        sa_hz * 2.0 ** (shift / 1200.0),
        {"shift_cents": round(shift, 2), "n": len(held), "applied": True},
    )


def measure_positions(
    notes: list[Note],
    min_notes: int = 8,
    min_dur: float = 0.15,
    clamp: float = 30.0,
) -> tuple[dict[str, float], dict[str, dict]]:
    positions: dict[str, float] = {}
    meta: dict[str, dict] = {}
    held = _held(notes, min_dur)
    for sw, table in SWARA_CENTS.items():
        offs = [n.cents_off for n in held if n.swara == sw]
        if sw in FIXED or len(offs) < min_notes:
            positions[sw] = round(table, 1)
            meta[sw] = {"source": "fixed" if sw in FIXED else "table", "n": len(offs)}
            continue
        off = max(-clamp, min(clamp, statistics.median(offs)))
        positions[sw] = round(table + off, 1)
        meta[sw] = {"source": "measured", "n": len(offs), "shift_cents": round(off, 1)}
    return positions, meta


def fit_sa_curve(
    notes: list[Note],
    sa_hz: float,
    bin_sec: float = 180.0,
    min_bin_notes: int = 8,
    min_span_cents: float = 5.0,
    clamp: float = 35.0,
) -> tuple[list[list[float]] | None, dict]:
    """Track slow Sa / tape-speed drift across long recordings from held S and P.

    Archival cassette transfers and 30-45 min live recordings often drift 10-23
    cents over the tape. Only activates when smoothed bin medians span at least
    `min_span_cents`.
    """
    held = [n for n in _held(notes, 0.15) if n.swara in FIXED]
    if len(held) < min_bin_notes * 2:
        return None, {"applied": False, "span_cents": 0.0, "bins": 0}
    dur = max(n.t for n in held)
    n_bins = max(1, int(dur // bin_sec) + 1)
    raw_bins: list[tuple[float, float]] = []
    for k in range(n_bins):
        sub = [n for n in held if k * bin_sec <= n.t < (k + 1) * bin_sec]
        if len(sub) >= min_bin_notes:
            t_mid = statistics.median(n.t for n in sub)
            off = max(-clamp, min(clamp, statistics.median(n.cents_off for n in sub)))
            raw_bins.append((t_mid, off))
    if len(raw_bins) < 2:
        return None, {"applied": False, "span_cents": 0.0, "bins": len(raw_bins)}
    # Lightly smooth interior bins [0.2, 0.6, 0.2] while preserving endpoint levels.
    offs = [o for _, o in raw_bins]
    smooth = []
    for i in range(len(offs)):
        if i == 0 or i == len(offs) - 1:
            smooth.append(offs[i])
        else:
            smooth.append(0.2 * offs[i - 1] + 0.6 * offs[i] + 0.2 * offs[i + 1])
    span = max(smooth) - min(smooth)
    if span < min_span_cents:
        return None, {"applied": False, "span_cents": round(span, 1), "bins": len(raw_bins)}
    curve = [[round(t, 1), round(sa_hz * 2.0 ** (o / 1200.0), 3)] for (t, _), o in zip(raw_bins, smooth)]
    return curve, {"applied": True, "span_cents": round(span, 1), "bins": len(curve)}


def calibrated_notes(
    frames: list[Frame], sa_pin: float
) -> tuple[list[Note], float, dict]:
    """frames must already be prepare_frames()'d. Returns notes, Sa, calibration."""
    first = frames_to_notes(frames, sa_pin, prepared=True)
    sa_hz, sa_info = refine_sa(first, sa_pin)
    table_notes = frames_to_notes(frames, sa_hz, prepared=True)
    sa_curve, drift_info = fit_sa_curve(table_notes, sa_hz)
    if sa_curve:
        table_notes = frames_to_notes(frames, sa_hz, prepared=True, sa_curve=sa_curve)
    positions, pos_meta = measure_positions(table_notes)
    notes = frames_to_notes(frames, sa_hz, prepared=True, positions=positions, sa_curve=sa_curve)
    cal = {
        "sa_pin_hz": sa_pin,
        "sa_refine": sa_info,
        "sa_drift": drift_info,
        "positions": positions,
        "swaras": pos_meta,
    }
    if sa_curve:
        cal["sa_curve"] = sa_curve
    return notes, sa_hz, cal
