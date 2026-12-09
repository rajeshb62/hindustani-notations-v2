"""Shared paths and train/holdout split for automated evals.

HOLDOUT_SLUGS are frozen for generalization checks so hill-climbing agents cannot
overfit heuristics or hand-curated overrides to every recording in the repo.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PLAYER = ROOT / "player"
DEPLOY = ROOT / "deploy"

# Frozen holdout recordings: span female + male voices, multi-raga + single-raga,
# published + unpublished, feedback-rich, sargam-labeled, and refined + unrefined Sams.
HOLDOUT_SLUGS: tuple[str, ...] = (
    "malkauns-prabha-atre",
    "abhogi-ajoy-chakraborty",
    "todi-ghulam-ali",
)


def active_slugs(data_dir: Path = DATA) -> list[str]:
    """Return all non-hidden recordings with a performance.json."""
    if not data_dir.exists():
        return []
    return sorted(
        d.name
        for d in data_dir.iterdir()
        if d.is_dir()
        and (d / "performance.json").is_file()
        and not (d / "hidden.json").exists()
    )


def split_of(slug: str) -> str:
    return "holdout" if slug in HOLDOUT_SLUGS else "dev"
