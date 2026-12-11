#!/usr/bin/env python3
"""Download the recordings from the Internet Archive (NCPA collection).

Audio is not kept in git. Each performance's recording is fetched to the path
its performance.json expects and checked by size:

    python3 -m pipeline.fetch_audio            # every performance
    python3 -m pipeline.fetch_audio <slug> ...
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# slug: (archive.org identifier, file in the item, local name, size in bytes)
SOURCES: dict[str, tuple[str, str, str, int]] = {
    "iccr-1854-side-b": (
        "dni.ncaa.ICCR-1854-AC",  # Vocal Recital by Pandit Raja Kale
        "ICCR-1854-AC_SIDE_B.mp3", "ICCR-1854-AC_SIDE_B.mp3", 23457792,
    ),
    "pt-jasraj-side-a": (
        "dni.ncaa.SF-SFC000755-AC",  # Hindustani Vocal Recital by Pandit Jasraj
        "SF-SFC000755-AC_SIDE_A.mp3", "source_audio.mp3", 42998784,
    ),
    "pt-jasraj-side-b": (
        "dni.ncaa.SF-SFC000755-AC",
        "SF-SFC000755-AC_SIDE_B.mp3", "SF-SFC000755-AC_SIDE_B.mp3", 43328640,
    ),
    "todi-paluskar-side-a": (
        "dni.ncaa.SKSS-T206-AC",  # A Collection of Bandishes in Raga Todi (Vol. I)
        "SKSS-T206-AC_SIDE_A.mp3", "SKSS-T206-AC_SIDE_A.mp3", 27480576,
    ),
    "todi-ghulam-ali": (
        "dni.ncaa.SKSS-T206-AC",
        "SKSS-T206-AC_SIDE_B.mp3", "SKSS-T206-AC_SIDE_B.mp3", 28987392,
    ),
    "todi-ashwini-bhide": (
        "dni.ncaa.SKSS-T208-AC",  # A Collection of Bandishes in Raga Todi (Vol. III)
        "SKSS-T208-AC_SIDE_A.mp3", "SKSS-T208-AC_SIDE_A.mp3", 29272320,
    ),
    "desh-kalyan-chattopadhyay": (
        "dni.ncaa.ICCR-923-AC",  # Vocal recital by Shri Kalyan Chattopadhyay
        "ICCR-923-AC_SIDE_A.mp3", "ICCR-923-AC_SIDE_A.mp3", 38402688,
    ),
    "bihag-khadim-hussain-khan": (
        "dni.ncaa.SF-SFC001103-AC",  # Hindustani Vocal Recital by Ustad Khadim Hussain Khan
        "SF-SFC001103-AC_SIDE_A.mp3", "SF-SFC001103-AC_SIDE_A.mp3", 44914176,
    ),
    "yaman-madhav-umdekar": (
        "dni.ncaa.SF-SFC000980-AC",  # Hindustani Vocal Recital by Pandit Madhav Umdekar
        "SF-SFC000980-AC_SIDE_A.mp3", "SF-SFC000980-AC_SIDE_A.mp3", 29298432,
    ),
    "abhogi-ajoy-chakraborty": (
        # Vocal Recital by Pandit Ajoy Chakraborty (Vol. II). The archive lists
        # Bhairavi; side A is Abhogi (S R g M D, no Pa/Ni; Sa 138.6 Hz).
        "dni.ncaa.SPK-89-AC",
        "SPK-89-AC_SIDE_A.mp3", "SPK-89-AC_SIDE_A.mp3", 45341568,
    ),
    "marwa-maya-motagaonkar": (
        # Vocal Recital by Dr. Maya Motagaonkar (Vol. I) — Raga Marwa
        # (dry close-mic vocal + tanpura + tabla, no harmonium/sarangi).
        "dni.ncaa.SKSS-F65-AC",
        "SKSS-F65-AC_SIDE_A.mp3", "SKSS-F65-AC_SIDE_A.mp3", 45077760,
    ),
    "shuddh-kalyan-amit-mukherjee": (
        # Vocal Recital by Shri Amit Mukherjee (ICCR) — Raga Shuddh Kalyan (0:00-45:51)
        # & Raga Suha opening alap + drut Teentaal tarana (45:52-47:03).
        # (tanpura + tabla; cleanest tape of the shortlist, voice 55 dB over hiss).
        "dni.ncaa.ICCR-1634-AC",
        "ICCR-1634-AC_SIDE_A.mp3", "ICCR-1634-AC_SIDE_A.mp3", 45177984,
    ),
    "malkauns-prabha-atre": (
        # Vocal Recital by Dr. Prabha Atre (SKSS) — Raga Malkauns ("Man samajh baavare",
        # 0:00-11:34) & Manjh Khamaj thumri ("Jamuna kinare mora gaanv", 11:41-27:57).
        # Studio-clean solo vocal, 16 dB dynamic range, 57 dB voice-over-hiss, no sarangi.
        "dni.ncaa.SKSS-O153-AC",
        "SKSS-O153-AC_SIDE_A.mp3", "SKSS-O153-AC_SIDE_A.mp3", 26837376,
    ),
}


# Direct Internet Archive storage nodes (d1, d2, dir) from archive.org/metadata/<ident>.
# Streaming directly from d1/d2 bypasses the archive.org/download/ 302 redirect (often 1-2s)
# and avoids slow overloaded regional mirrors while keeping archive.org/download/ as fallback.
DIRECT_MIRRORS: dict[str, tuple[str, str | None, str]] = {
    "iccr-1854-side-b": ("ia903103.us.archive.org", "ia803103.us.archive.org", "/19/items/dni.ncaa.ICCR-1854-AC"),
    "pt-jasraj-side-a": ("ia601803.us.archive.org", "ia801803.us.archive.org", "/10/items/dni.ncaa.SF-SFC000755-AC"),
    "pt-jasraj-side-b": ("ia601803.us.archive.org", "ia801803.us.archive.org", "/10/items/dni.ncaa.SF-SFC000755-AC"),
    "todi-paluskar-side-a": ("ia601801.us.archive.org", "ia801801.us.archive.org", "/34/items/dni.ncaa.SKSS-T206-AC"),
    "todi-ghulam-ali": ("ia601801.us.archive.org", "ia801801.us.archive.org", "/34/items/dni.ncaa.SKSS-T206-AC"),
    "todi-ashwini-bhide": ("ia601806.us.archive.org", "ia801806.us.archive.org", "/3/items/dni.ncaa.SKSS-T208-AC"),
    "desh-kalyan-chattopadhyay": ("ia903109.us.archive.org", "ia803109.us.archive.org", "/29/items/dni.ncaa.ICCR-923-AC"),
    "bihag-khadim-hussain-khan": ("ia601608.us.archive.org", "ia801608.us.archive.org", "/5/items/dni.ncaa.SF-SFC001103-AC"),
    "yaman-madhav-umdekar": ("ia601008.us.archive.org", "ia801008.us.archive.org", "/28/items/dni.ncaa.SF-SFC000980-AC"),
    "abhogi-ajoy-chakraborty": ("dn801307.us.archive.org", None, "/0/items/dni.ncaa.SPK-89-AC"),
    "marwa-maya-motagaonkar": ("dn801705.us.archive.org", None, "/0/items/dni.ncaa.SKSS-F65-AC"),
    "shuddh-kalyan-amit-mukherjee": ("ia903108.us.archive.org", "ia803108.us.archive.org", "/8/items/dni.ncaa.ICCR-1634-AC"),
    "malkauns-prabha-atre": ("ia600101.us.archive.org", "ia800101.us.archive.org", "/22/items/dni.ncaa.SKSS-O153-AC"),
}


def canonical_audio_url(slug: str) -> str:
    ident, name, _, _ = SOURCES[slug]
    return f"https://archive.org/download/{ident}/{name}"


def audio_urls(slug: str) -> list[str]:
    """Return ordered streaming URLs: direct IA storage hosts first, canonical redirect last."""
    _, name, _, _ = SOURCES[slug]
    urls: list[str] = []
    mirror = DIRECT_MIRRORS.get(slug)
    if mirror:
        d1, d2, item_dir = mirror
        for host in (d1, d2):
            if host:
                u = f"https://{host}{item_dir}/{name}"
                if u not in urls:
                    urls.append(u)
    canon = canonical_audio_url(slug)
    if canon not in urls:
        urls.append(canon)
    return urls


def fetch(slug: str) -> str:
    ident, name, local, size = SOURCES[slug]
    dest = DATA / slug / local
    if dest.exists() and dest.stat().st_size == size:
        return f"{slug}: already present"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        dest.unlink()
    url = f"https://archive.org/download/{ident}/{name}"
    tmp = dest.with_suffix(".part")
    print(f"{slug}: downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    got = tmp.stat().st_size
    if got != size:
        tmp.unlink()
        raise RuntimeError(f"{slug}: expected {size} bytes, got {got}")
    tmp.rename(dest)
    return f"{slug}: ok ({size / 1e6:.1f} MB)"


def main() -> int:
    for slug in sys.argv[1:] or list(SOURCES):
        print(fetch(slug))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
