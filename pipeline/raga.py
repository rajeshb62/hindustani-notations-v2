"""Raga scales (swara sets only — not the full grammar of chalan/pakad).

Used to pick Sa when the tanpura is ambiguous: a tanpura peak can be Sa, Pa
or Ma, and an octave either way. The right Sa is the one that puts the
singing on the raga's swaras (Paluskar's Todi: 92% at Sa=161.5 Hz vs 44% at
the tanpura's strongest peak, which was Pa).
"""

from __future__ import annotations

import math

import numpy as np

NAMES = ["S", "r", "R", "g", "G", "M", "M+", "P", "d", "D", "n", "N"]

RAGAS: dict[str, set[str]] = {
    "todi": {"S", "r", "g", "M+", "P", "d", "N"},  # Miyan ki Todi
    "gujari-todi": {"S", "r", "g", "M+", "d", "N"},  # Todi without Pa
    "abiri-todi": {"S", "R", "g", "G", "M", "P", "d", "D", "n", "N"},  # Jaunpuri + Desi Todi + Dev Gandhar
    "ramdasi-malhar": {"S", "R", "g", "G", "M", "P", "D", "n", "N"},  # both Ga & Ni; D in n D N S'
    "shyam-kalyan": {"S", "R", "G", "M", "M+", "P", "D", "N"},  # M+ ascending, M descending
    "bhairav": {"S", "r", "G", "M", "P", "d", "N"},
    "bhairavi": {"S", "r", "g", "M", "P", "d", "n"},
    "yaman": {"S", "R", "G", "M+", "P", "D", "N"},
    "bilawal": {"S", "R", "G", "M", "P", "D", "N"},
    "alhaiya-bilawal": {"S", "R", "G", "M", "P", "D", "n", "N"},
    "khamaj": {"S", "R", "G", "M", "P", "D", "n", "N"},
    "kafi": {"S", "R", "g", "M", "P", "D", "n"},
    "asavari": {"S", "R", "g", "M", "P", "d", "n"},
    "darbari": {"S", "R", "g", "M", "P", "d", "n"},
    "marwa": {"S", "r", "G", "M+", "D", "N"},
    "purvi": {"S", "r", "G", "M", "M+", "P", "d", "N"},
    "malkauns": {"S", "g", "M", "d", "n"},
    "bhimpalasi": {"S", "R", "g", "M", "P", "D", "n"},
    "bageshri": {"S", "R", "g", "M", "P", "D", "n"},
    "desh": {"S", "R", "G", "M", "P", "D", "n", "N"},
    "chhayanat": {"S", "R", "G", "M", "M+", "P", "D", "N"},  # tivra Ma as an accidental
    "shuddh-kalyan": {"S", "R", "G", "M+", "P", "D", "N"},  # M+ and N sparing
    "suha": {"S", "R", "g", "M", "P", "n", "N"},  # Suha Kanada: no Dhaivat; shuddh Ni sparing in ascent
    "bihag": {"S", "R", "G", "M", "M+", "P", "D", "N"},
    "abhogi": {"S", "R", "g", "M", "D"},  # Abhogi Kanada: no Pa, no Ni  # tivra Ma as an accent; R, D weak in aroh
}

# Aaroh / avaroh as commonly taught (Bhatkhande-style), for listening along in
# the player; singers and gharanas vary, especially in vakra (zigzag) turns.
# "." = mandra, "'" = taar. Only ragas of recordings in the catalog so far.
AAROH_AVAROH: dict[str, dict[str, str]] = {
    "yaman": {"aaroh": "N. R G M+ P D N S'", "avaroh": "S' N D P M+ G R S",
              "note": "Sa and Pa are often skipped going up (N. R G M+ D N S')"},
    "desh": {"aaroh": "S R M P N S'", "avaroh": "S' n D P M G R G N. S",
             "note": "shuddh Ni going up, komal Ni coming down; G and D skipped going up"},
    "chhayanat": {"aaroh": "S R G M P N D S'", "avaroh": "S' N D P M+ P D P G M R S",
                  "note": "tivra Ma only as a touch in P M+ P"},
    "todi": {"aaroh": "S r g M+ P d N S'", "avaroh": "S' N d P M+ g r S",
             "note": "Miyan ki Todi; Pa is often skipped going up (S r g M+ d N S')"},
    "gujari-todi": {"aaroh": "S r g M+ d N S'", "avaroh": "S' N d M+ g r S",
                    "note": "Todi without Pa; komal Dha and komal Re are the resting pillars"},
    "abiri-todi": {"aaroh": "n. S R G M P d n S'", "avaroh": "S' n D d P M g R S",
                   "note": "rare Mewati morning raga blending Jaunpuri, Desi Todi, and Dev Gandhar"},
    "ramdasi-malhar": {"aaroh": "N. S R G M P n D N S'", "avaroh": "S' n P M G g R S",
                       "note": "monsoon Malhar with both Gandhars and both Nishads; Dha appears in n D N S'"},
    "shyam-kalyan": {"aaroh": "N. S R M+ P N S'", "avaroh": "S' N D P M+ P G M R S",
                     "note": "evening Kalyan raga; tivra Ma in ascent, shuddh Ma in G M R S descent"},
    "bhairavi": {"aaroh": "S r g M P d n S'", "avaroh": "S' n d P M g r S",
                 "note": "all komal swaras; in practice singers touch other swaras as accents"},
    "abhogi": {"aaroh": "S R g M D S'", "avaroh": "S' D M g R S",
               "note": "no Pa and no Ni; Kanada turn g M R S"},
    "bihag": {"aaroh": "N. S G M P N S'", "avaroh": "S' N D P M+ G M G R S",
              "note": "R and D skipped going up; tivra Ma only in P M+ G M G"},
    "marwa": {"aaroh": "N. r G M+ D N S'", "avaroh": "S' N D M+ G r S",
              "note": "no Pa; komal Re and shuddh Dha are the resting pillars, Sa is avoided or lightly touched"},
    "shuddh-kalyan": {"aaroh": "S R G P D S'", "avaroh": "S' N D P M+ G R S",
                      "note": "Bhupali's shape going up; N and tivra Ma only coming down; G R S N. D. P. S is the signature turn"},
    "suha": {"aaroh": "n. S R M P n S'", "avaroh": "S' n P M g M R S",
             "note": "Kanada-family raga with no Dhaivat; komal Ga is taken from Ma in the signature (M)g M R S turn; shuddh Ni appears sparingly in ascent"},
    "malkauns": {"aaroh": "n. S g M d n S'", "avaroh": "S' n d M g S",
                 "note": "pentatonic Bhairavi-thaat raga (no Re, no Pa); komal Ga and shuddh Ma are the pillars"},
    "khamaj": {"aaroh": "S G M P D N S'", "avaroh": "S' n D P M G R S",
               "note": "shuddh Ni going up, komal Ni coming down; Re skipped in ascent"},
}

# Authentic signature pakad / chalan motifs (swara tuples, octave-agnostic) per raga.
PAKADS: dict[str, list[tuple[str, ...]]] = {
    "todi": [("d", "N", "S", "r", "g", "r", "S"), ("M+", "d", "M+", "g", "r", "S"), ("r", "g", "r", "g", "r", "S"), ("M+", "d", "N", "S", "r")],
    "gujari-todi": [("M+", "d", "M+", "g", "r", "S"), ("g", "M+", "d", "N", "S"), ("d", "M+", "g", "r", "S"), ("N", "d", "M+", "g", "r")],
    "abiri-todi": [("n", "D", "d", "P", "M"), ("P", "M", "G", "g", "R"), ("n", "S", "R", "G", "M", "P"), ("d", "P", "M", "g", "R")],
    "ramdasi-malhar": [("P", "M", "G", "g", "R"), ("n", "D", "N", "S"), ("R", "P", "M", "G", "R"), ("S", "n", "P", "M", "R")],
    "shyam-kalyan": [("R", "M+", "P", "G", "M", "R"), ("P", "M+", "P", "G", "M", "R"), ("S", "R", "M+", "P", "N"), ("G", "M", "R", "S", "N")],
    "chhayanat": [("P", "R", "G", "M", "P"), ("P", "M+", "P", "D", "P"), ("G", "M", "R", "S"), ("R", "G", "M", "P", "R")],
    "yaman": [("N", "R", "G", "M+", "D", "N"), ("P", "M+", "G", "R", "S"), ("N", "R", "G", "R", "S"), ("G", "M+", "D", "N", "S")],
    "desh": [("R", "M", "P", "N", "S"), ("n", "D", "P", "M", "G", "R"), ("R", "G", "N", "S"), ("P", "D", "M", "G", "R")],
    "abhogi": [("g", "M", "D", "M", "g", "R"), ("D", "S", "R", "g", "M"), ("M", "g", "R", "S"), ("S", "R", "g", "M", "D")],
    "marwa": [("D", "M+", "G", "r", "G"), ("N", "r", "G", "M+", "D"), ("G", "M+", "D", "M+", "G", "r"), ("r", "G", "M+", "G", "r", "S")],
    "bihag": [("N", "S", "G", "M", "P"), ("P", "M+", "G", "M", "G"), ("M", "G", "R", "S"), ("G", "M", "P", "N", "S")],
    "shuddh-kalyan": [("G", "R", "S", "N", "D", "P"), ("P", "R", "S"), ("G", "P", "D", "P"), ("P", "M+", "G", "R", "S")],
    "suha": [("P", "M", "g", "M", "R", "S"), ("R", "M", "g", "M", "P"), ("M", "P", "n", "P"), ("n", "S", "R", "g", "M", "P")],
    "bhairavi": [("g", "M", "d", "P", "g", "M", "r", "S"), ("S", "r", "g", "M", "P"), ("d", "P", "M", "g", "r", "S")],
    "malkauns": [("M", "g", "M", "d", "n", "d", "M"), ("g", "M", "g", "S"), ("n", "S", "g", "M", "g", "S"), ("d", "n", "S", "g", "M")],
    "khamaj": [("n", "D", "M", "P", "D", "M", "G"), ("G", "M", "P", "D", "N", "S"), ("P", "D", "M", "G", "R", "S"), ("G", "M", "n", "D", "P")],
}

# Swaras characteristically sung with slow, expressive andolan in each raga.
ANDOLIT: dict[str, set[str]] = {
    "todi": {"g", "d"},
    "gujari-todi": {"g", "d"},
    "abiri-todi": {"g", "d"},
    "ramdasi-malhar": {"g", "n", "R"},
    "shyam-kalyan": {"R", "G", "N"},
    "chhayanat": {"R", "G", "M"},
    "yaman": {"G", "N", "R"},
    "desh": {"R", "n", "M"},
    "abhogi": {"g", "D"},
    "marwa": {"r", "D"},
    "bihag": {"G", "N"},
    "bhairavi": {"g", "d", "r"},
    "shuddh-kalyan": {"G", "R"},
    "suha": {"g", "n"},
    "malkauns": {"g", "d"},
    "khamaj": {"G", "n"},
}


def swara_class(hz: np.ndarray, sa_hz: float) -> np.ndarray:
    """Index into NAMES of the nearest 100-cent swara class (octave-folded)."""
    cents = (1200.0 * np.log2(hz / sa_hz)) % 1200.0
    return (((cents + 50.0) % 1200.0) // 100.0).astype(int)


def raga_fit(hz: np.ndarray, sa_hz: float, swaras: set[str]) -> float:
    """Fraction of voiced frames whose swara class is in the raga."""
    if len(hz) == 0:
        return 0.0
    allowed = np.array([n in swaras for n in NAMES])
    return float(allowed[swara_class(hz, sa_hz)].mean())


def choose_sa(candidates: list[float], hz: np.ndarray, swaras: set[str]) -> dict:
    """Best Sa for this raga among tanpura peaks read as Sa, Pa or Ma.

    Octave: the one whose [Sa, 2 Sa) band (widened a semitone down) holds the
    most singing, i.e. treat the voice's main register as madhya saptak.
    """
    tried = []
    for c in candidates:
        for as_what, ratio in (("sa", 1.0), ("pa", 2 / 3), ("ma", 3 / 4)):
            sa = c * ratio
            tried.append({"hz": round(sa, 3), "peak": c, "peak_as": as_what,
                          "fit": round(raga_fit(hz, sa, swaras), 4)})
    # Near-ties (within 1%) go to the stronger tanpura peak: candidates are
    # tried in tanpura-score order, so take the first one close to the best.
    top = max(x["fit"] for x in tried)
    best = next(x for x in tried if x["fit"] >= top - 0.01)
    sa = best["hz"]
    lo_semitone = 2 ** (-100 / 1200)
    octs = []
    for k in range(-2, 3):
        s = sa * 2.0**k
        share = float(((hz >= s * lo_semitone) & (hz < 2 * s * lo_semitone)).mean())
        octs.append((share, s))
    share, sa = max(octs)
    return {"sa_hz": round(sa, 3), "fit": best["fit"], "madhya_share": round(share, 3),
            "candidates": sorted(tried, key=lambda x: -x["fit"])[:8]}
