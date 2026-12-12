#!/usr/bin/env python3
"""Legacy helper for propagating listener Sam taps across a Sam grid.

Note: Manual Sam marking in the UI has been retired and historical manual Sams
are archived in `data/<slug>/manual_sams_archive.json`. Active Sam estimation
now uses the automated zero-tap 3-modality solver (`pipeline.audit_sam`), and
human Sam input is qualitative ("check again" via `feedback.json`). The beat-grid
helper (`_FastGrid`) and propagation routines remain here as library utilities.

Original design: once a tap is placed on its Dha (refine_sam.apply_taps), each tap is:

1. verified against the tabla stem (work/no_vocals.wav):
   * fast laya (matra < 0.78 s): matra beats are tracked and the taal's
     bayan/khali profile (track_sam.TAAL_BAYAN_PROFILE: bass on the bhari
     matras, none on the khali) is folded over three cycles around the tap;
   * slow laya: the cycles either side of the tap are compared with the
     tabla pattern of cycles bounded by taps (bass envelope over one cycle);
   A tap the tabla clearly puts elsewhere is "disputed": it stays (the
   listener's ear), nothing is propagated from it, and it is flagged.
2. propagated: every computer-placed Sam between the neighbouring taps (or
   the section edge when there is none) is re-solved with the taps as fixed
   anchors - an anchored phase Viterbi over the beat grid (fast) or a
   cycle-pattern dynamic programme (slow) - then snapped onto its Dha
   (refine_sam.refine_section).
3. diagnosed: the old Sams of each re-solved stretch are compared with the
   new ones to name why they were wrong - "timing" (same cycles, < 1.5
   matra), "phase" (right cycle length, drifted off phase), or "cycle"
   (wrong cycle length / laya: Sams added or removed). If the laya now runs
   outside the section's cycle_s_approx, taal.json is widened so the player
   keeps counting. If another taal's profile fits the stretch's tabla
   clearly better than the section's own ("taal"), or a tap is disputed,
   the stretch needs a khayal-level look: it is listed under needs_review.

Every decision is logged in sam.json under tap_reviews; bandish.json mukhda
occurrences follow their Sams.

    .venv/bin/python -m pipeline.propagate_taps desh-kalyan-chattopadhyay
    .venv/bin/python -m pipeline.propagate_taps desh-kalyan-chattopadhyay --all --dry-run

serve.py runs this after the listener taps Sams; when anything needs review it
fires the webhook so the agent can reassess the taal or sections.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as sig
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .refine_sam import _Tabla, apply_taps, refine_section
from .run import DATA
from .track_sam import TAAL_BAYAN_PROFILE

SR = 22050
HOP = 220  # ~10 ms
SLOW_MATRA_S = 0.78  # as track_sam: slower matras are tracked cycle by cycle, not beat by beat
SKIP_PENALTY = 6.5  # phase Viterbi: cost of a dropped/doubled beat between anchors
TAIL_SKIP_PENALTY = 10.0  # higher cost on unanchored tails (no downstream anchor to pull back)
ANCHOR_BONUS = 80.0
SLOW_BINS = 96
SLOW_GRID_S = 0.25
DISPUTE_GAIN = 0.5  # fast: fold-score gain needed to dispute a tap 2+ beats off
DISPUTE_GAIN_SLOW = 0.3  # slow: cycle-pattern gain needed to dispute a tap 2+ matras off
TAAL_FLAG_RATIO = 1.25  # another taal must fold this much better to flag the section's taal
REVIEW_KEEP = 200


# ----------------------------------------------------------------------------- features

def _profile(taal: str, matras: int) -> np.ndarray:
    w = np.array(TAAL_BAYAN_PROFILE.get(taal.lower(), []), dtype=float)
    if len(w) != matras:  # unknown taal: Sam heavy, the rest flat
        w = np.zeros(matras)
        w[0] = 1.0
    w = w - w.mean()
    return w / (np.abs(w).max() + 1e-9)


def _load(wav: Path, a: float, b: float) -> tuple[float, np.ndarray]:
    info = sf.info(str(wav))
    a = max(0.0, a)
    b = min(info.frames / info.samplerate, b)
    y, sr = sf.read(str(wav), start=int(a * info.samplerate), stop=int(b * info.samplerate),
                    dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return a, y


def _features(wav: Path, a: float, b: float, onset: bool = True) -> dict:
    t0, y = _load(wav, a, b)
    z = sig.sosfiltfilt(sig.butter(4, [40, 160], "bandpass", fs=SR, output="sos"), y)
    eb = np.sqrt(np.convolve(z ** 2, np.ones(2 * HOP) / (2 * HOP), "same"))[::HOP]
    feats = {"t0": t0, "h": HOP / SR, "lb": np.log(eb + 1e-6)}
    if onset:
        on = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        n = min(len(eb), len(on))
        feats["lb"], feats["on"] = feats["lb"][:n], on[:n]
    return feats


# ----------------------------------------------------------------------------- fast laya

def _matra_curve(F: dict, lo: float, hi: float, win: float = 12.0, step: float = 2.0):
    """Matra period over time: onset autocorrelation (lag + 2x + 4x comb), Viterbi-smoothed."""
    h, on = F["h"], F["on"]
    T = len(on) * h
    lags = np.arange(max(2, int(lo / h)), int(hi / h) + 1)
    centers = np.arange(min(win / 2, T / 2), max(T - win / 2, T / 2) + 1e-9, step)
    S = []
    for c in centers:
        i0, i1 = int(max(0.0, c - win / 2) / h), int(min(T, c + win / 2) / h)
        o = on[i0:i1] - on[i0:i1].mean()
        spec = np.fft.rfft(o, 2 * len(o))
        ac = np.fft.irfft(spec * np.conj(spec))[: len(o)]
        ac = ac / (ac[0] + 1e-9)
        g = lambda L: ac[L] if L < len(ac) else 0.0  # noqa: E731
        S.append([g(L) + 0.5 * g(2 * L) + 0.5 * g(4 * L) for L in lags])
    S = np.array(S)
    n, m = S.shape
    D = S[0].copy()
    back = np.zeros((n, m), dtype=int)
    for i in range(1, n):
        nd = np.full(m, -1e9)
        for j in range(m):
            k = np.arange(max(0, j - 2), min(m, j + 3))
            v = D[k] - 0.3 * np.abs(k - j)
            b = int(np.argmax(v))
            nd[j], back[i, j] = v[b] + S[i, j], k[b]
        D = nd
    path = [int(np.argmax(D))]
    for i in range(n - 1, 0, -1):
        path.append(back[i, path[-1]])
    return centers + F["t0"], lags[np.array(path[::-1])] * h


def _beats(F: dict, curve) -> np.ndarray:
    """Dynamic-programming beat tracker (Ellis) following the local matra period."""
    h, on = F["h"], F["on"]
    o = on / (np.percentile(on, 95) + 1e-9)
    n = len(o)
    ts, ps = curve
    per = np.interp(F["t0"] + np.arange(n) * h, ts, ps) / h
    score = np.zeros(n)
    back = -np.ones(n, dtype=int)
    for i in range(n):
        lo, hi = int(i - 1.4 * per[i]), int(i - 0.7 * per[i])
        if lo < 0:
            score[i] = o[i]
            continue
        js = np.arange(lo, hi + 1)
        v = score[js] - 60.0 * np.log((i - js) / per[i]) ** 2
        k = int(np.argmax(v))
        score[i], back[i] = o[i] + v[k], js[k]
    tail = max(1, int(per[-1]))
    i = n - tail + int(np.argmax(score[n - tail:]))
    out = []
    while i >= 0:
        out.append(i)
        i = back[i]
    return F["t0"] + np.array(out[::-1]) * h


def _beat_bass(F: dict, bt: np.ndarray) -> np.ndarray:
    """Locally z-scored bass at each beat (the bayan's presence on that matra)."""
    h, lb = F["h"], F["lb"]
    ibi = np.diff(bt)
    ibi = np.r_[ibi, ibi[-1] if len(ibi) else 0.3]
    idx = lambda t: int(np.clip(round((t - F["t0"]) / h), 0, len(lb) - 1))  # noqa: E731
    bass = np.array([lb[idx(t): max(idx(t) + 1, idx(t + 0.6 * d))].max() for t, d in zip(bt, ibi)])
    z = np.empty_like(bass)
    for i in range(len(bass)):
        w = bass[max(0, i - 16): i + 16]
        z[i] = (bass[i] - np.median(w)) / (np.std(w) + 1e-6)
    return z


def _phase_viterbi(
    z: np.ndarray,
    w: np.ndarray,
    anchors_idx: list[int],
    skip_penalty: float = SKIP_PENALTY,
    tail_skip_penalty: float = TAIL_SKIP_PENALTY,
) -> np.ndarray:
    """Matra index (0 = Sam) of every beat: +1 per beat, a dropped/doubled beat costs skip_penalty.

    `w` may be a 1-D profile of length Q or a 2-D per-beat profile matrix of shape (len(z), Q).
    Outside the outermost anchors (unanchored leading/trailing tails), `tail_skip_penalty` is used
    so a single excursion cannot drift unchecked without a downstream anchor.
    """
    n = len(z)
    if w.ndim == 2:
        Q = w.shape[1]
        em = z[:, None] * w
    else:
        Q = len(w)
        em = np.outer(z, w)
    for i in anchors_idx:
        em[i] -= ANCHOR_BONUS
        em[i, 0] += ANCHOR_BONUS
    i_lo, i_hi = (min(anchors_idx), max(anchors_idx)) if len(anchors_idx) >= 2 else (-1, -1)
    D = em[0].copy()
    back = np.zeros((n, Q), dtype=int)
    q = np.arange(Q)
    for i in range(1, n):
        sp = skip_penalty if (i_lo <= i <= i_hi) else tail_skip_penalty
        c = np.stack([D[(q - 1) % Q], D[(q - 2) % Q] - sp, D - sp])
        k = np.argmax(c, axis=0)
        D = c[k, q] + em[i]
        back[i] = np.where(k == 0, (q - 1) % Q, np.where(k == 1, (q - 2) % Q, q))
    path = [int(np.argmax(D))]
    for i in range(n - 1, 0, -1):
        path.append(back[i, path[-1]])
    return np.array(path[::-1])


def _sams_from_path(bt: np.ndarray, path: np.ndarray, Q: int) -> list[float]:
    out = []
    for i in range(len(path)):
        if path[i] == 0 and not (i and path[i - 1] == 0):
            out.append(float(bt[i]))
        elif i and path[i - 1] == Q - 1 and path[i] == 1:  # a dropped beat skipped Sam
            out.append(float(0.5 * (bt[i - 1] + bt[i])))
    return out


def _fold_score(z: np.ndarray, i: int, w: np.ndarray, offset: int, ncyc: int = 3) -> float:
    Q = len(w)
    v = []
    for c in range(-(ncyc // 2), ncyc // 2 + 1):
        b = i + offset + Q * c
        if 0 <= b and b + Q <= len(z):
            v.append(float(np.dot(z[b: b + Q], w)) / Q)
    return float(np.mean(v)) if v else 0.0


class _FastGrid:
    """Beat grid and bayan evidence over one stretch of a fast-laya section."""

    def __init__(self, wav: Path, a: float, b: float, sec: dict):
        self.matras = int(sec.get("matras") or 16)
        self.taal = str(sec.get("taal") or "teentaal")
        approx = sec.get("cycle_s_approx") or [6.0, 4.0]
        # Tight around the section's range, so the half- and double-time levels stay out.
        lo = 0.85 * min(approx) / self.matras
        hi = 1.2 * max(approx) / self.matras
        self.F = _features(wav, a - 8.0, b + 8.0)
        self.curve = _matra_curve(self.F, max(0.1, lo), max(lo + 0.05, hi))
        self.bt = _beats(self.F, self.curve)
        self.z = _beat_bass(self.F, self.bt)
        self.w = _profile(self.taal, self.matras)

    def nearest(self, t: float) -> int:
        return int(np.argmin(np.abs(self.bt - t)))

    def verify(self, tap: float) -> dict:
        i = self.nearest(tap)
        sc = {o: _fold_score(self.z, i, self.w, o) for o in range(-self.matras // 2, self.matras // 2)}
        best = max(sc, key=sc.get)
        near = max(sc[o] for o in (-1, 0, 1))
        gain = sc[best] - near
        if abs(best) <= 1:
            verdict = "confirmed"
        elif gain >= DISPUTE_GAIN:
            verdict = "disputed"
        else:
            verdict = "weak"
        ibi = float(np.median(np.diff(self.bt[max(0, i - 8): i + 8])))
        return {"verdict": verdict, "best_offset_matras": int(best), "gain": round(gain, 2),
                "tabla_sam": round(float(self.bt[i] + best * ibi), 3)}

    def empirical_profiles(self, anchors: list[float], blend: float = 0.75) -> np.ndarray:
        """Learn tempo-local matra-level bayan profiles (shape (len(bt), matras)) from confirmed
        cycles, safely blended with the canonical taal profile.

        Weighting reference cycles by local matra-period similarity lets a section that changes
        laya (and tabla theka phrasing) adapt cleanly to each laya regime without hard splits.
        """
        n, Q = len(self.z), self.matras
        w_can = self.w
        if n == 0:
            return np.zeros((0, Q), dtype=float)
        wn = (w_can - w_can.mean()) / (np.linalg.norm(w_can - w_can.mean()) + 1e-9)
        beat_ps = np.interp(self.bt, self.curve[0], self.curve[1])
        vecs: list[np.ndarray] = []
        vec_ps: list[float] = []
        for a in anchors:
            if not (self.bt[0] - 0.5 <= a <= self.bt[-1] + 0.5):
                continue
            bi = self.nearest(a)
            if bi + Q <= n:
                v = self.z[bi: bi + Q]
                vn = (v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-9)
                if float(np.dot(vn, wn)) > 0.20:
                    vecs.append(v)
                    vec_ps.append(float(beat_ps[bi]))
        if len(vecs) < 6 and n >= 4 * Q:
            idx = [self.nearest(a) for a in anchors if self.bt[0] - 0.5 <= a <= self.bt[-1] + 0.5]
            p1 = _phase_viterbi(self.z, w_can, idx, skip_penalty=max(SKIP_PENALTY, 8.0))
            for i in range(len(p1) - Q):
                if p1[i] == 0 and (i == 0 or p1[i - 1] != 0) and p1[i + Q - 1] == Q - 1:
                    v = self.z[i: i + Q]
                    vn = (v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-9)
                    if float(np.dot(vn, wn)) > 0.45:
                        vecs.append(v)
                        vec_ps.append(float(beat_ps[i]))
        if len(vecs) < 3:
            return np.broadcast_to(w_can, (n, Q)).copy()

        V = np.asarray(vecs, dtype=float)
        P = np.asarray(vec_ps, dtype=float)
        W = np.empty((n, Q), dtype=float)
        for i in range(n):
            pi = max(1e-6, float(beat_ps[i]))
            wts = np.exp(-0.5 * ((P - pi) / (0.15 * pi)) ** 2)
            eff = float(wts.sum())
            if eff >= 2.0:
                emp = (wts[:, None] * V).sum(axis=0) / eff
                emp = emp - emp.mean()
                emp = emp / (np.abs(emp).max() + 1e-9)
                corr = float(np.dot(emp, w_can) / (np.linalg.norm(emp) * np.linalg.norm(w_can) + 1e-9))
                if corr >= 0.35:
                    alpha = min(blend, blend * eff / 6.0)
                    wi = alpha * emp + (1.0 - alpha) * w_can
                    wi = wi - wi.mean()
                    W[i] = wi / (np.abs(wi).max() + 1e-9)
                    continue
            W[i] = w_can
        return W

    def solve(self, anchors: list[float], *, skip_penalty: float = SKIP_PENALTY) -> list[float]:
        bt = self.bt.copy()
        idx = []
        for a in anchors:
            i = int(np.argmin(np.abs(bt - a)))
            bt[i] = a  # the anchor is the beat
            idx.append(i)
        W_use = self.empirical_profiles(anchors)
        path = _phase_viterbi(self.z, W_use, idx, skip_penalty=skip_penalty)
        sams = _sams_from_path(bt, path, self.matras)
        for a in anchors:  # exact anchor times
            if sams:
                k = int(np.argmin([abs(s - a) for s in sams]))
                if abs(sams[k] - a) < 0.5:
                    sams[k] = a
                    continue
            sams.append(a)
        return sorted(sams)

    def taal_check(self, a: float, b: float) -> dict | None:
        """Does another taal's bayan profile fold the stretch's beats clearly better?"""
        i0, i1 = self.nearest(a), self.nearest(b)
        if i1 - i0 < 6 * self.matras:
            return None

        def fit(w: np.ndarray) -> float:
            Q = len(w)
            best = -1e9
            for o in range(Q):
                cyc = [float(np.dot(self.z[s: s + Q], w)) / Q
                       for s in range(i0 + o, i1 - Q + 1, Q)]
                if cyc:
                    best = max(best, float(np.mean(cyc)))
            return best

        own = fit(self.w)
        others = {name: fit(_profile(name, len(p))) for name, p in TAAL_BAYAN_PROFILE.items()
                  if len(p) != self.matras}
        name, val = max(others.items(), key=lambda kv: kv[1])
        flag = val > 0.05 and val > TAAL_FLAG_RATIO * max(own, 0.0)
        return {"own": round(own, 3), "best_other": name, "other": round(val, 3), "flag": bool(flag)}


# ----------------------------------------------------------------------------- slow laya

class _SlowGrid:
    """Cycle-pattern evidence over a slow (vilambit) section."""

    def __init__(self, wav: Path, sec: dict, sams: list[dict]):
        self.matras = int(sec.get("matras") or 12)
        self.taal = str(sec.get("taal") or "ektaal")
        approx = sec.get("cycle_s_approx") or [60.0, 45.0]
        self.cmin, self.cmax = 0.8 * min(approx), 1.25 * max(approx)
        start = float(sec["start"])
        end = float(sec["end"]) if sec.get("end") is not None else sf.info(str(wav)).duration
        F = _features(wav, start - 5.0, end + 5.0, onset=False)
        step = 5  # 50 ms
        lb = F["lb"][: len(F["lb"]) // step * step].reshape(-1, step).mean(axis=1)
        self.h = F["h"] * step
        self.t0 = F["t0"]
        lb = lb - uniform_filter1d(lb, max(3, int(60.0 / self.h)))
        self.e = gaussian_filter1d(lb, 0.6 / self.h)
        self.start, self.end = start, end
        self.T = self._template(sams)

    def prof(self, a: float, b: float) -> np.ndarray:
        ts = np.linspace(a, b, SLOW_BINS, endpoint=False)
        i = np.clip(((ts - self.t0) / self.h).astype(int), 0, len(self.e) - 1)
        p = self.e[i]
        return (p - p.mean()) / (p.std() + 1e-9)

    def corr(self, a: float, b: float) -> float:
        return float(np.dot(self.prof(a, b), self.T) / SLOW_BINS)

    def _template(self, sams: list[dict]) -> np.ndarray:
        def cycles(rows):
            return [(x["t"], y["t"]) for x, y in zip(rows, rows[1:])
                    if self.cmin <= y["t"] - x["t"] <= self.cmax]
        inside = [s for s in sams if self.start - 2 <= s["t"] <= self.end + 2]
        taps = [s for s in inside if s.get("source") == "tap"]
        pairs = cycles(taps) or cycles(inside)
        if pairs:
            m = np.mean([self.prof(a, b) for a, b in pairs], axis=0)
        else:  # the taal's bayan profile as a step pattern
            w = _profile(self.taal, self.matras)
            m = np.repeat(w, int(math.ceil(SLOW_BINS / self.matras)))[:SLOW_BINS]
        return (m - m.mean()) / (m.std() + 1e-9)

    def verify(self, tap: float, prev: float | None, nxt: float | None) -> dict:
        matra = (self.cmin + self.cmax) / 2 / self.matras
        shifts = np.arange(-0.25, 0.2501, 1.0 / (4 * self.matras)) * matra * self.matras
        sc = {}
        for d in shifts:
            s = tap + d
            v = []
            if prev is not None and self.cmin <= s - prev <= self.cmax:
                v.append(self.corr(prev, s))
            if nxt is not None and self.cmin <= nxt - s <= self.cmax:
                v.append(self.corr(s, nxt))
            if v:
                sc[float(d)] = float(np.mean(v))
        if not sc:
            return {"verdict": "unchecked"}
        best = max(sc, key=sc.get)
        here = max(v for d, v in sc.items() if abs(d) <= matra + 1e-9)
        off = best / matra
        gain = sc[best] - here
        verdict = "confirmed" if abs(off) <= 1 else ("disputed" if abs(off) >= 2 and gain >= DISPUTE_GAIN_SLOW else "weak")
        return {"verdict": verdict, "best_offset_matras": round(off, 1), "gain": round(gain, 2),
                "tabla_sam": round(tap + best, 3)}

    def _between(self, A: float, B: float) -> list[float]:
        G = B - A
        best_path, best_val = [A, B], -1e9
        for N in range(max(1, int(G // self.cmax)), int(math.ceil(G / self.cmin)) + 1):
            if not (self.cmin <= G / N <= self.cmax):
                continue
            exp = G / N
            nodes = np.r_[A, np.arange(A + self.cmin, B - self.cmin + 1e-9, SLOW_GRID_S), B]
            L = len(nodes)
            val = np.full((N + 1, L), -1e9)
            back = np.zeros((N + 1, L), dtype=int)
            val[0, 0] = 0.0
            for k in range(1, N + 1):
                for j in (range(1, L - 1) if k < N else [L - 1]):
                    ii = np.where((nodes[j] - nodes >= self.cmin) & (nodes[j] - nodes <= self.cmax)
                                  & (val[k - 1] > -1e8))[0]
                    if not len(ii):
                        continue
                    v = [val[k - 1, i] + self.corr(nodes[i], nodes[j])
                         - 5.0 * ((nodes[j] - nodes[i]) / exp - 1) ** 2 for i in ii]
                    b = int(np.argmax(v))
                    val[k, j], back[k, j] = v[b], ii[b]
            if val[N, L - 1] < -1e8:
                continue
            mean = val[N, L - 1] / N
            if mean > best_val:
                j, path = L - 1, [B]
                for k in range(N, 0, -1):
                    j = back[k, j]
                    path.append(float(nodes[j]))
                best_val, best_path = mean, path[::-1]
        return best_path

    def _outward(self, A: float, cyc: float, direction: int, limit: float) -> list[float]:
        out, s = [], A
        while True:
            gs = np.arange(0.85 * cyc, 1.15 * cyc + 1e-9, SLOW_GRID_S)
            cand = [(self.corr(*sorted((s, s + direction * g))) - 5.0 * (g / cyc - 1) ** 2, g) for g in gs]
            _, g = max(cand)
            s = s + direction * g
            if (direction > 0 and s > limit) or (direction < 0 and s < limit):
                return out
            out.append(float(s))
            cyc = g

    def solve(self, anchors: list[float], a: float, b: float, typical: float) -> list[float]:
        anchors = sorted(anchors)
        out = list(anchors)
        for A, B in zip(anchors, anchors[1:]):
            out += self._between(A, B)[1:-1]
        if anchors and a < anchors[0] - self.cmin:
            out += self._outward(anchors[0], typical, -1, a)
        if anchors and b > anchors[-1] + self.cmin:
            out += self._outward(anchors[-1], typical, 1, b)
        return sorted(set(round(x, 3) for x in out))


# ----------------------------------------------------------------------------- driver

def _section_of(t: float, secs: list[dict]) -> int | None:
    for i, s in enumerate(secs):
        hi = math.inf if s.get("end") is None else float(s["end"])
        if float(s["start"]) - 2.0 <= t <= hi + 2.0:
            return i
    return None


def _tidy(solved: list[float], anchors: list[float], first: float, last: float,
          dropped: list[float]) -> list[float]:
    """No computed Sam crowds a tap or another Sam (< half a cycle), none falls outside the
    old grid's extent unless a tap put it there, and none returns where one was dropped."""
    solved = sorted(solved)
    if len(solved) < 2:
        return solved
    cyc = float(np.median(np.diff(solved)))
    is_anchor = lambda t: any(abs(t - x) < 1e-3 for x in anchors)  # noqa: E731
    keep = []
    for t in solved:
        if not is_anchor(t):
            if any(abs(t - x) < 0.5 * cyc for x in anchors):
                continue
            if t < first - 0.5 * cyc or t > last + 0.5 * cyc:
                continue
            if any(abs(t - x) < 0.5 * cyc for x in dropped):
                continue
            if keep and t - keep[-1] < 0.5 * cyc:
                continue
        elif keep and t - keep[-1] < 0.5 * cyc and not is_anchor(keep[-1]):
            keep.pop()
        keep.append(t)
    return keep


def _diagnose(old: list[float], new: list[float], matra: float) -> dict:
    """Why the old Sams of a stretch were wrong, judged against the re-solved ones."""
    if not new:
        return {"cause": "none"}
    off = [min(new, key=lambda n: abs(n - o)) - o for o in old]
    med_off = float(np.median(np.abs(off))) if off else 0.0
    oc = np.diff(old) if len(old) > 1 else np.array([])
    nc = np.diff(new) if len(new) > 1 else np.array([])
    ratio = float(np.median(oc) / np.median(nc)) if len(oc) and len(nc) else 1.0
    # Detect localized phase-drifted runs (e.g. 3+ consecutive Sams off by >= 0.85 matra)
    # even when the stretch as a whole has a small median offset.
    phase_run = max_phase_run = 0
    for d in off:
        if abs(d) >= 0.85 * matra:
            phase_run += 1
            max_phase_run = max(max_phase_run, phase_run)
        else:
            phase_run = 0
    if abs(len(new) - len(old)) >= max(2, 0.1 * len(new)) or abs(ratio - 1) > 0.1:
        cause = "cycle"
    elif med_off > 1.5 * matra or max_phase_run >= 3:
        cause = "phase"
    elif med_off > 0.05:
        cause = "timing"
    else:
        cause = "none"
    return {"cause": cause, "old_count": len(old), "new_count": len(new),
            "median_shift_s": round(med_off, 3), "old_new_cycle_ratio": round(ratio, 3)}


def propagate(slug: str, new_taps: list[float] | None = None, all_taps: bool = False,
              dry_run: bool = False) -> dict:
    d = DATA / slug
    sam_path, taal_path = d / "sam.json", d / "taal.json"
    wav = d / "work" / "no_vocals.wav"
    data = json.loads(sam_path.read_text())
    taal_cfg = json.loads(taal_path.read_text())
    secs = taal_cfg.get("sections", [])
    sams = sorted(data["sams"], key=lambda s: s["t"])
    taps_all = sorted(s["t"] for s in sams if s.get("source") == "tap")
    todo = taps_all if all_taps else sorted(new_taps or [])
    report = {"slug": slug, "reviews": [], "needs_review": [], "taal_widened": []}
    if not todo:
        return report

    by_sec: dict[int, list[float]] = {}
    for t in todo:
        k = _section_of(t, secs)
        if k is not None:
            by_sec.setdefault(k, []).append(t)

    new_list = list(sams)
    taal_changed = False
    tabla = _Tabla(wav)
    for k, sec_taps in sorted(by_sec.items()):
        sec = secs[k]
        start = float(sec["start"])
        end = float(sec["end"]) if sec.get("end") is not None else sf.info(str(wav)).duration
        in_sec = [s for s in new_list if _section_of(s["t"], secs) == k]
        anchors = sorted(s["t"] for s in in_sec if s.get("source") == "tap")
        matras = int(sec.get("matras") or 16)
        approx = sec.get("cycle_s_approx") or [6.0, 4.0]
        slow = (float(np.mean(approx)) / matras) >= SLOW_MATRA_S

        # Past the outermost taps the old grid's extent stands: the tabla may start late or stop
        # early (Desh drut: it stops at 39:44.75 and only the singer's cadence follows), and
        # a Sam once dropped by hand is never re-created.
        old_first = min((s["t"] for s in in_sec), default=start)
        old_last = max((s["t"] for s in in_sec), default=end)
        dropped = [float(x["t"] if isinstance(x, dict) else x) for x in data.get("dropped_sams", [])]

        # The stretch each new tap governs: from the tap before it to the tap after it.
        spans = []
        for t in sec_taps:
            prev = max([a for a in anchors if a < t - 1e-6], default=start)
            nxt = min([a for a in anchors if a > t + 1e-6], default=end)
            spans.append([prev, nxt])
        spans.sort()
        merged = []
        for a, b in spans:
            if merged and a <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])

        grid_slow = _SlowGrid(wav, sec, new_list) if slow else None
        for a, b in merged:
            span_anchors = [x for x in anchors if a - 1e-6 <= x <= b + 1e-6]
            fast = None if slow else _FastGrid(wav, a, b, sec)
            verdicts = {}
            for t in sec_taps:
                if not (a - 1e-6 <= t <= b + 1e-6):
                    continue
                if slow:
                    prev = max([x for x in anchors if x < t - 1e-6] +
                               [s["t"] for s in in_sec if s["t"] < t - 1e-6], default=None)
                    nxt = min([x for x in anchors if x > t + 1e-6] +
                              [s["t"] for s in in_sec if s["t"] > t + 1e-6], default=None)
                    verdicts[t] = grid_slow.verify(t, prev, nxt)
                else:
                    verdicts[t] = fast.verify(t)
            disputed = [t for t, v in verdicts.items() if v["verdict"] == "disputed"]
            use = [x for x in span_anchors if x not in disputed]
            old = [s["t"] for s in in_sec if a + 1e-6 < s["t"] < b - 1e-6]
            if slow:
                typical = float(np.median(np.diff(anchors))) if len(anchors) > 1 else float(np.mean(approx))
                typical = min(max(typical, grid_slow.cmin), grid_slow.cmax)
                solved = grid_slow.solve(use, a, b, typical)
            else:
                solved = fast.solve(use)
            solved = [t for t in solved if a - 1e-6 <= t <= b + 1e-6]
            solved = _tidy(solved, use, old_first, old_last, dropped)
            new_ts = [t for t in solved if not any(abs(t - x) < 1e-3 for x in anchors)
                      and start - 1.0 <= t <= end + 1.0]
            matra = (float(np.median(np.diff(solved))) if len(solved) > 1 else float(np.mean(approx))) / matras
            diag = _diagnose(old, sorted(new_ts + [x for x in anchors if a + 1e-6 < x < b - 1e-6]), matra)
            taal_note = None if slow else fast.taal_check(a, b)

            # Re-place the stretch's computer-placed Sams only when the tap exposed a structural
            # error (phase drift or a wrong cycle length). A timing-only difference (< 1.5 matra)
            # means the neighbours were right to within this method's resolution: keep them.
            if diag.get("cause") in ("timing", "none") or not any(
                    v["verdict"] != "disputed" for v in verdicts.values()):
                new_ts = []
                keep = list(new_list)
            else:
                keep = [s for s in new_list
                        if not (a + 1e-6 < s["t"] < b - 1e-6 and s.get("source") != "tap"
                                and _section_of(s["t"], secs) == k)]
            fresh = [{"t": round(t, 3), "taal": sec.get("taal"), "source": "seeded",
                      "refine": "tap-propagation", "corr": 0.5} for t in new_ts
                     if a + 1e-6 < t < b - 1e-6]
            sec_rows = sorted([s for s in keep if _section_of(s["t"], secs) == k] + fresh, key=lambda s: s["t"])
            for i, s in enumerate(sec_rows):
                s["cycle_s"] = round((sec_rows[i + 1]["t"] - s["t"]) if i + 1 < len(sec_rows)
                                     else (s["t"] - sec_rows[i - 1]["t"]) if i else 0.0, 2)
            snapped = {id(s): r for s, r in zip(sec_rows, refine_section(tabla, sec_rows, matras))}
            for s in fresh:
                r = snapped[id(s)]
                s["t"] = r["t"]
            new_list = sorted([s for s in keep] + fresh, key=lambda s: s["t"])
            in_sec = [s for s in new_list if _section_of(s["t"], secs) == k]

            review = {"span": [round(a, 3), round(b, 3)], "section": k, "taal": sec.get("taal"),
                      "laya": "slow" if slow else "fast",
                      "taps": {f"{t:.3f}": v for t, v in verdicts.items()}, **diag}
            if taal_note:
                review["taal_check"] = taal_note
            report["reviews"].append(review)
            if disputed:
                report["needs_review"].append({"span": review["span"], "why": "tap the tabla puts elsewhere",
                                               "taps": disputed})
            if taal_note and taal_note["flag"]:
                report["needs_review"].append({"span": review["span"], "why":
                                               f"{taal_note['best_other']} fits the tabla better than {sec.get('taal')}"})

        # The laya may have run outside the section's range: widen it so the player keeps counting.
        rows = sorted(s["t"] for s in new_list if _section_of(s["t"], secs) == k)
        cyc = np.diff(rows)
        if len(cyc) >= 4:  # judged on the 2nd shortest/longest: one settling cycle is not a laya
            srt = np.sort(cyc)
            lo_c, hi_c = float(srt[1]), float(srt[-2])
            old_lo, old_hi = min(approx), max(approx)
            if lo_c < 0.9 * old_lo or hi_c > 1.1 * old_hi:
                sec["cycle_s_approx"] = [round(max(old_hi, hi_c), 2), round(min(old_lo, lo_c), 2)]
                report["taal_widened"].append({"section": k, "from": approx, "to": sec["cycle_s_approx"]})
                taal_changed = True

    if dry_run:
        return report

    # Refresh cycle lengths and section summaries.
    for i, s in enumerate(new_list):
        k = _section_of(s["t"], secs)
        nb = [new_list[j]["t"] for j in (i - 1, i + 1) if 0 <= j < len(new_list)
              and _section_of(new_list[j]["t"], secs) == k]
        if i and new_list[i - 1]["t"] in nb:
            s["cycle_s"] = round(s["t"] - new_list[i - 1]["t"], 2)
        elif nb:
            s["cycle_s"] = round(nb[0] - s["t"], 2)
    for summ in data.get("sections", []):
        rows = [s for s in new_list if float(summ["start"]) - 2 <= s["t"] <= float(summ.get("end") or 1e9) + 2]
        cyc = [s["cycle_s"] for s in rows if s.get("cycle_s")]
        summ["count"] = len(rows)
        if cyc:
            summ["cycle_s_range"] = [round(min(cyc), 2), round(max(cyc), 2)]
    replaced = {}
    old_ts = [s["t"] for s in sams]
    new_ts_all = [s["t"] for s in new_list]
    for t in old_ts:
        if t in new_ts_all:
            continue
        near = min(new_ts_all, key=lambda n: abs(n - t)) if new_ts_all else None
        replaced[round(t, 3)] = near
    data["sams"] = new_list
    data["tap_reviews"] = (data.get("tap_reviews", []) + report["reviews"])[-REVIEW_KEEP:]
    if report["needs_review"]:
        data["needs_review"] = report["needs_review"]
    sam_path.write_text(json.dumps(data, indent=1) + "\n")
    if taal_changed:
        taal_path.write_text(json.dumps(taal_cfg, indent=1, ensure_ascii=False) + "\n")

    bandish_path = d / "bandish.json"
    if bandish_path.exists() and replaced:
        bandish = json.loads(bandish_path.read_text())
        hit = False
        for sec in bandish.get("sections", []):
            occs = []
            for o in sec.get("occurrences", []):
                t = round(float(o["sam"]), 3)
                if t not in replaced:
                    occs.append(o)
                    continue
                nt = replaced[t]
                cyc = next((s.get("cycle_s") or 0 for s in new_list if s["t"] == nt), 0) if nt is not None else 0
                hit = True
                if nt is not None and abs(nt - t) <= 0.35 * max(cyc, 1e-6):
                    occs.append({**o, "sam": nt, "end": round(max(float(o["end"]), nt + 0.65), 3)})
            sec["occurrences"] = occs
        if hit:
            bandish_path.write_text(json.dumps(bandish, indent=1, ensure_ascii=False) + "\n")
    return report


def _summary(rep: dict) -> str:
    causes = [r.get("cause") for r in rep["reviews"]]
    verdicts = [v["verdict"] for r in rep["reviews"] for v in r["taps"].values()]
    parts = [f"{len(rep['reviews'])} stretches re-solved"]
    if verdicts:
        parts.append("taps " + ", ".join(f"{verdicts.count(v)} {v}" for v in sorted(set(verdicts))))
    if causes:
        parts.append("causes " + ", ".join(f"{causes.count(c)} {c}" for c in sorted(set(causes))))
    if rep["taal_widened"]:
        parts.append("taal.json cycle range widened")
    return "; ".join(parts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("slugs", nargs="+")
    p.add_argument("--all", action="store_true",
                   help="propagate from every tapped Sam already in sam.json (not only new taps)")
    p.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = p.parse_args()
    for slug in args.slugs:
        new = []
        if not args.all and not args.dry_run:
            res = apply_taps(slug)
            new = [t for _, t in res["placed"]]
        rep = propagate(slug, new_taps=new, all_taps=args.all, dry_run=args.dry_run)
        print(f"{slug}: {_summary(rep)}")
        for r in rep["reviews"]:
            taps = "; ".join(f"{t} {v['verdict']} ({v.get('best_offset_matras', '?')} matra)"
                             for t, v in r["taps"].items())
            extra = f" taal-check {r['taal_check']}" if r.get("taal_check") else ""
            print(f"  {r['span'][0]:9.3f}-{r['span'][1]:9.3f} {r['laya']}: cause {r.get('cause')} "
                  f"({r.get('old_count')}->{r.get('new_count')} Sams, shift {r.get('median_shift_s')} s, "
                  f"cycle ratio {r.get('old_new_cycle_ratio')}) taps: {taps}{extra}")
        for w in rep["taal_widened"]:
            print(f"  taal.json section {w['section']} cycle_s_approx {w['from']} -> {w['to']}")
        print(f"needs_review: {len(rep['needs_review'])}")
        for n in rep["needs_review"]:
            print(f"  {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
