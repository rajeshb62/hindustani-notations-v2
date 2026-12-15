"""Pre-publish schema integrity, privacy leak scan, and payload size gate.

Runs `pipeline.publish.build` into a temporary directory and asserts:
1. No private/local files (`feedback.json`, `wah.json`, `corrections.json`,
   `report.json`, `.local/`, audio stems, CSVs) exist in the publish tree.
2. No local filesystem paths (`/Users/`, `/home/`, Windows drive paths) or
   credential patterns leak into any published text/JSON/HTML/JS asset.
3. All published (and optionally all active) recordings pass schema and
   cross-file referential integrity invariants.
4. Tracks uncompressed and gzipped payload sizes for published tracks.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import tempfile
from pathlib import Path

from pipeline.fetch_audio import SOURCES
from pipeline.publish import build, published_slugs
from pipeline.raga import RAGAS
from pipeline.swara import SWARA_CENTS
from pipeline.track_sam import TAAL_BAYAN_PROFILE

from .config import DATA, PLAYER, ROOT, active_slugs

FORBIDDEN_FILENAMES = {
    "feedback.json",
    "wah.json",
    "corrections.json",
    "report.json",
    "sa_estimate.json",
    "sargam_labels.json",
    "sam_taps.json",
    "manual_sams_archive.json",
    "hidden.json",
    "serve.py",
    "webhook.json",
    ".env",
    ".env.local",
}

FORBIDDEN_EXTENSIONS = {".mp3", ".wav", ".csv", ".npz", ".py", ".pyc"}

TEXT_EXTENSIONS = {".json", ".html", ".js", ".cjs", ".mjs", ".css", ".txt", ".md"}

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("macos_tmp_path", re.compile(r"/var/folders/")),
    ("bearer_secret", re.compile(r"Bearer\s+[A-Za-z0-9._\-=]{20,}")),
    ("openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
)

KNOWN_TAALS = set(TAAL_BAYAN_PROFILE) | {"chautaal", "vilambit", "drut", "madhya", "free"}


def _is_finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_no_nan(obj, path: str, errors: list[str]) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        errors.append(f"{path}: non-finite float {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, float) and not math.isfinite(v):
                errors.append(f"{path}[{i}]: non-finite float {v}")
                break
            elif isinstance(v, (dict, list)):
                _check_no_nan(v, f"{path}[{i}]", errors)


def validate_track(slug: str, data_dir: Path = DATA, known_ragas: set[str] | None = None) -> dict:
    """Validate schema & cross-file invariants for one recording folder."""
    d = data_dir / slug
    errors: list[str] = []
    warnings: list[str] = []
    ragas_ok = known_ragas if known_ragas is not None else set(RAGAS)

    perf_path = d / "performance.json"
    if not perf_path.is_file():
        return {"slug": slug, "pass": False, "errors": ["missing performance.json"], "warnings": []}

    try:
        perf = json.loads(perf_path.read_text())
    except ValueError as exc:
        return {"slug": slug, "pass": False, "errors": [f"invalid performance.json: {exc}"], "warnings": []}

    for req in ("title", "audio", "sa_hz", "notes", "stats"):
        if req not in perf:
            errors.append(f"performance.json missing '{req}'")

    sa_hz = perf.get("sa_hz")
    if not _is_finite_num(sa_hz) or not (55.0 <= float(sa_hz) <= 500.0):
        errors.append(f"performance.json sa_hz out of range: {sa_hz}")

    notes = perf.get("notes")
    max_t = 0.0
    if not isinstance(notes, list) or not notes:
        errors.append("performance.json notes must be a non-empty list")
    else:
        prev_t = -1.0
        bad_notes = 0
        for i, n in enumerate(notes):
            t, dur, hz = n.get("t"), n.get("dur"), n.get("hz")
            sw = n.get("swara")
            if not (_is_finite_num(t) and _is_finite_num(dur) and _is_finite_num(hz)):
                bad_notes += 1
                continue
            if t < 0 or dur <= 0 or hz <= 0:
                bad_notes += 1
                continue
            if t < prev_t - 1e-6:
                errors.append(f"performance.json notes not sorted at index {i} ({t} < {prev_t})")
                break
            if sw not in SWARA_CENTS:
                errors.append(f"performance.json unknown swara '{sw}' at index {i}")
                break
            prev_t = t
            if t + dur > max_t:
                max_t = t + dur
        if bad_notes:
            errors.append(f"performance.json has {bad_notes} malformed notes")

    raga = perf.get("raga")
    if raga and str(raga).lower() not in ragas_ok:
        warnings.append(f"performance.json raga '{raga}' not in known ragas")
    for idx, sec in enumerate(perf.get("ragas") or []):
        sr = sec.get("raga")
        if sr and str(sr).lower() not in ragas_ok:
            warnings.append(f"performance.json ragas[{idx}] '{sr}' not in known ragas")
        s0, s1 = sec.get("start"), sec.get("end")
        if s0 is not None and s1 is not None and float(s0) > float(s1):
            errors.append(f"performance.json ragas[{idx}] start > end ({s0} > {s1})")

    contour = perf.get("contour")
    if isinstance(contour, dict) and isinstance(contour.get("runs"), list):
        prev_rt = -1.0
        for idx, run in enumerate(contour["runs"]):
            if not (isinstance(run, list) and len(run) == 2 and _is_finite_num(run[0]) and isinstance(run[1], list)):
                errors.append(f"performance.json contour.runs[{idx}] malformed")
                break
            if run[0] < prev_rt - 1e-6:
                errors.append(f"performance.json contour.runs not monotonic at {idx}")
                break
            prev_rt = run[0]

    # taal.json
    taal_path = d / "taal.json"
    taal_sections: list[dict] = []
    if taal_path.is_file():
        try:
            taal_obj = json.loads(taal_path.read_text())
            taal_sections = taal_obj.get("sections", []) if isinstance(taal_obj, dict) else []
            prev_end = 0.0
            for idx, sec in enumerate(taal_sections):
                s0 = sec.get("start")
                s1 = sec.get("end")
                if not _is_finite_num(s0) or float(s0) < 0:
                    errors.append(f"taal.json sections[{idx}] invalid start: {s0}")
                elif float(s0) < prev_end - 1.0:
                    warnings.append(f"taal.json sections[{idx}] overlaps previous ({s0} < {prev_end})")
                if s1 is not None:
                    if not _is_finite_num(s1) or float(s1) <= float(s0 or 0):
                        errors.append(f"taal.json sections[{idx}] invalid end: {s1}")
                    else:
                        prev_end = float(s1)
        except ValueError as exc:
            errors.append(f"invalid taal.json: {exc}")

    # sam.json
    sam_path = d / "sam.json"
    if sam_path.is_file():
        try:
            sam_obj = json.loads(sam_path.read_text())
            sams = sam_obj.get("sams", []) if isinstance(sam_obj, dict) else sam_obj
            if not isinstance(sams, list):
                errors.append("sam.json sams is not a list")
            else:
                prev_st = -1.0
                for idx, s in enumerate(sams):
                    st = s.get("t") if isinstance(s, dict) else None
                    if not _is_finite_num(st) or float(st) < 0:
                        errors.append(f"sam.json sams[{idx}] invalid t: {st}")
                        break
                    if float(st) <= prev_st:
                        errors.append(f"sam.json sams not strictly increasing at {idx} ({st} <= {prev_st})")
                        break
                    if max_t > 0 and float(st) > max_t + 120.0:
                        errors.append(f"sam.json sams[{idx}] t={st} exceeds recording end ({max_t:.1f}s)")
                        break
                    prev_st = float(st)
        except ValueError as exc:
            errors.append(f"invalid sam.json: {exc}")

    # bandish.json
    bandish_path = d / "bandish.json"
    has_bandish_mukhda = False
    if bandish_path.is_file():
        try:
            b_obj = json.loads(bandish_path.read_text())
            if not isinstance(b_obj, dict) or not isinstance(b_obj.get("sections"), list):
                errors.append("bandish.json missing sections list")
            else:
                for si, sec in enumerate(b_obj["sections"]):
                    if not isinstance(sec, dict):
                        errors.append(f"bandish.json sections[{si}] is not an object")
                        continue
                    s0, s1 = sec.get("start"), sec.get("end")
                    sec_bounds_ok = _is_finite_num(s0) and _is_finite_num(s1) and float(s0) < float(s1)
                    if not sec_bounds_ok:
                        errors.append(f"bandish.json sections[{si}] invalid start/end ({s0}, {s1})")
                    mukhda = (sec.get("mukhda") or "").strip()
                    if mukhda:
                        has_bandish_mukhda = True

                    a_lines = sec.get("antara") or []
                    if not isinstance(a_lines, list):
                        errors.append(f"bandish.json sections[{si}].antara is not a list")
                        a_lines = []
                    st_lines = sec.get("sthayi") or []
                    if not isinstance(st_lines, list):
                        errors.append(f"bandish.json sections[{si}].sthayi is not a list")
                        st_lines = []

                    # Sam-word containment checks
                    sw = sec.get("sam_word")
                    if isinstance(sw, str) and sw.strip():
                        if mukhda and sw.strip().lower() not in mukhda.lower():
                            errors.append(f"bandish.json sections[{si}].sam_word {sw!r} not in mukhda")
                    asw = sec.get("antara_sam_word")
                    if isinstance(asw, str) and asw.strip():
                        first_ant = (a_lines[0].get("text") or "") if a_lines and isinstance(a_lines[0], dict) else ""
                        if not first_ant or asw.strip().lower() not in first_ant.lower():
                            errors.append(
                                f"bandish.json sections[{si}].antara_sam_word {asw!r} not in antara[0]"
                            )
                    for group_name, lines in (("sthayi", st_lines), ("antara", a_lines)):
                        for li, line in enumerate(lines):
                            if not isinstance(line, dict):
                                continue
                            lsw = line.get("sam_word")
                            if isinstance(lsw, str) and lsw.strip():
                                ltxt = line.get("text") or ""
                                if lsw.strip().lower() not in ltxt.lower():
                                    errors.append(
                                        f"bandish.json sections[{si}].{group_name}[{li}].sam_word {lsw!r} not in text"
                                    )

                    for oi, occ in enumerate(sec.get("occurrences") or []):
                        if not isinstance(occ, dict):
                            errors.append(f"bandish.json sections[{si}].occurrences[{oi}] invalid object")
                            continue
                        o0, o1 = occ.get("start"), occ.get("end")
                        if (o0 is not None and not _is_finite_num(o0)) or (o1 is not None and not _is_finite_num(o1)):
                            errors.append(f"bandish.json sections[{si}].occurrences[{oi}] non-numeric bounds")
                        elif o0 is not None and o1 is not None and float(o0) > float(o1):
                            errors.append(f"bandish.json sections[{si}].occurrences[{oi}] start > end")

                    # antara_start / antara_end checks
                    ant_s, ant_e = sec.get("antara_start"), sec.get("antara_end")
                    ant_s_ok = ant_s is None or _is_finite_num(ant_s)
                    ant_e_ok = ant_e is None or _is_finite_num(ant_e)
                    if not ant_s_ok:
                        errors.append(f"bandish.json sections[{si}].antara_start non-numeric ({ant_s!r})")
                    if not ant_e_ok:
                        errors.append(f"bandish.json sections[{si}].antara_end non-numeric ({ant_e!r})")
                    if (ant_s is not None or ant_e is not None) and not a_lines:
                        errors.append(f"bandish.json sections[{si}] antara bounds without antara lines")
                    if ant_s is not None and ant_e is not None and ant_s_ok and ant_e_ok:
                        if float(ant_s) >= float(ant_e):
                            errors.append(f"bandish.json sections[{si}] antara_start >= antara_end")
                    if sec_bounds_ok:
                        if ant_s is not None and ant_s_ok and not (float(s0) - 1.5 <= float(ant_s) <= float(s1) + 1.5):
                            errors.append(f"bandish.json sections[{si}].antara_start outside section")
                        if ant_e is not None and ant_e_ok and not (float(s0) - 1.5 <= float(ant_e) <= float(s1) + 1.5):
                            errors.append(f"bandish.json sections[{si}].antara_end outside section")

                    # antara_ranges checks
                    raw_ranges = sec.get("antara_ranges")
                    if raw_ranges is not None and not isinstance(raw_ranges, list):
                        errors.append(f"bandish.json sections[{si}].antara_ranges is not a list")
                        raw_ranges = []
                    if raw_ranges and not a_lines:
                        errors.append(f"bandish.json sections[{si}].antara_ranges without antara lines")
                    prev_r1: float | None = None
                    valid_ranges: list[tuple[float, float]] = []
                    for ri, ar in enumerate(raw_ranges or []):
                        if (
                            not isinstance(ar, list)
                            or len(ar) < 2
                            or not _is_finite_num(ar[0])
                            or not _is_finite_num(ar[1])
                            or float(ar[0]) >= float(ar[1])
                        ):
                            errors.append(f"bandish.json sections[{si}].antara_ranges[{ri}] invalid range")
                            continue
                        r0, r1 = float(ar[0]), float(ar[1])
                        if sec_bounds_ok and (r0 < float(s0) - 1.5 or r1 > float(s1) + 1.5):
                            errors.append(f"bandish.json sections[{si}].antara_ranges[{ri}] outside section")
                        if prev_r1 is not None and r0 < prev_r1 - 1e-3:
                            errors.append(f"bandish.json sections[{si}].antara_ranges[{ri}] overlaps or out of order")
                        prev_r1 = r1
                        valid_ranges.append((r0, r1))
                        if len(ar) >= 3:
                            ridx = ar[2]
                            if isinstance(ridx, bool) or not isinstance(ridx, int) or ridx < 0 or ridx >= len(a_lines):
                                errors.append(f"bandish.json sections[{si}].antara_ranges[{ri}] invalid line_idx")
                    if valid_ranges:
                        if ant_s is not None and ant_s_ok and abs(float(ant_s) - valid_ranges[0][0]) > 1.0:
                            errors.append(
                                f"bandish.json sections[{si}].antara_start ({ant_s}) != antara_ranges[0][0] ({valid_ranges[0][0]})"
                            )
                        if ant_e is not None and ant_e_ok and abs(float(ant_e) - valid_ranges[-1][1]) > 1.0:
                            errors.append(
                                f"bandish.json sections[{si}].antara_end ({ant_e}) != antara_ranges[-1][1] ({valid_ranges[-1][1]})"
                            )
        except ValueError as exc:
            errors.append(f"invalid bandish.json: {exc}")

    # expression.json
    expr_path = d / "expression.json"
    if expr_path.is_file():
        try:
            e_obj = json.loads(expr_path.read_text())
            phases = e_obj.get("phases") if isinstance(e_obj, dict) else None
            if not isinstance(phases, list):
                errors.append("expression.json missing phases list")
            else:
                has_bandish_phase = False
                for pi, ph in enumerate(phases):
                    p0, p1 = ph.get("start"), ph.get("end")
                    if not (_is_finite_num(p0) and _is_finite_num(p1)) or float(p0) > float(p1):
                        errors.append(f"expression.json phases[{pi}] invalid range ({p0}, {p1})")
                        break
                    ptype = ph.get("type")
                    if not ptype:
                        errors.append(f"expression.json phases[{pi}] missing type")
                        break
                    if ptype in ("bandish", "tarana"):
                        has_bandish_phase = True
                if has_bandish_mukhda and not has_bandish_phase:
                    warnings.append(
                        "bandish.json has mukhda sections but expression.json has no bandish/tarana phases (lyrics UI will stay dim)"
                    )
        except ValueError as exc:
            errors.append(f"invalid expression.json: {exc}")

    return {
        "slug": slug,
        "pass": not errors,
        "errors": errors,
        "warnings": warnings,
    }


def scan_built_site(built: Path, expected_slugs: list[str]) -> dict:
    """Scan a built publish tree for privacy leaks, forbidden files, and payload sizes."""
    errors: list[str] = []
    leaks: list[dict] = []
    payloads: dict[str, dict] = {}
    total_raw = 0
    total_gz = 0

    for p in sorted(built.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(built))
        if p.name in FORBIDDEN_FILENAMES or p.suffix.lower() in FORBIDDEN_EXTENSIONS:
            errors.append(f"forbidden file in publish output: {rel}")
            continue

        raw = p.read_bytes()
        total_raw += len(raw)
        if p.suffix.lower() in TEXT_EXTENSIONS:
            gz = gzip.compress(raw, compresslevel=6)
            total_gz += len(gz)
            if p.name == "performance.json":
                slug = p.parent.name
                payloads[slug] = {
                    "raw_kb": round(len(raw) / 1024, 1),
                    "gzip_kb": round(len(gz) / 1024, 1),
                }
            text = raw.decode("utf-8", errors="ignore")
            for name, pat in LEAK_PATTERNS:
                m = pat.search(text)
                if m:
                    leaks.append({"file": rel, "pattern": name, "match": m.group(0)[:80]})
        else:
            total_gz += len(raw)

    # Structural assertions on the built output
    cfg_path = built / "config.json"
    if not cfg_path.is_file() or json.loads(cfg_path.read_text()) != {"readonly": True}:
        errors.append("built config.json is not {'readonly': True}")

    tracks_path = built / "api" / "_tracks.json"
    if not tracks_path.is_file() or json.loads(tracks_path.read_text()) != expected_slugs:
        errors.append("built api/_tracks.json does not match deploy/published.json")

    for slug in expected_slugs:
        perf_p = built / "data" / slug / "performance.json"
        if not perf_p.is_file():
            errors.append(f"built missing data/{slug}/performance.json")
            continue
        perf = json.loads(perf_p.read_text())
        if not str(perf.get("audio", "")).startswith("https://archive.org/download/"):
            errors.append(f"built data/{slug}/performance.json audio is not an Archive.org HTTPS URL")
        if "pipeline" in perf:
            errors.append(f"built data/{slug}/performance.json still contains internal 'pipeline' key")

    if leaks:
        errors.append(f"found {len(leaks)} privacy/path/secret leaks in publish output")

    return {
        "pass": not errors,
        "errors": errors,
        "leaks": leaks,
        "payloads": payloads,
        "total_raw_mb": round(total_raw / (1024 * 1024), 2),
        "total_gzip_mb": round(total_gz / (1024 * 1024), 2),
    }


def run_publish_gate(root: Path = ROOT, check_all_tracks: bool = True) -> dict:
    """Run full pre-publish gate: build scan + schema integrity."""
    slugs = published_slugs(root)
    ragas_file = root / "player" / "ragas.json"
    known_ragas = set(RAGAS)
    if ragas_file.is_file():
        known_ragas |= {k.lower() for k in json.loads(ragas_file.read_text())}

    # Check deploy/published.json & catalog consistency
    meta_errors: list[str] = []
    catalog_path = root / "player" / "catalog.json"
    if not catalog_path.is_file():
        meta_errors.append("missing player/catalog.json")
        catalog_ids: set[str] = set()
    else:
        catalog = json.loads(catalog_path.read_text())
        catalog_ids = {c["id"] for c in catalog}
    for s in slugs:
        if s not in catalog_ids:
            meta_errors.append(f"published slug '{s}' missing from player/catalog.json")
        if s not in SOURCES:
            meta_errors.append(f"published slug '{s}' missing from pipeline/fetch_audio.py SOURCES")

    # Build publish tree in a temp dir and scan it
    build_scan: dict
    try:
        with tempfile.TemporaryDirectory() as tmp:
            built = Path(tmp)
            build(root, built, slugs)
            build_scan = scan_built_site(built, slugs)
    except SystemExit as exc:
        build_scan = {"pass": False, "errors": [str(exc)], "leaks": [], "payloads": {}}

    target_slugs = active_slugs(root / "data") if check_all_tracks else slugs
    track_results = [validate_track(s, root / "data", known_ragas) for s in target_slugs]
    failed_tracks = [t for t in track_results if not t["pass"]]

    all_passed = not meta_errors and build_scan["pass"] and not failed_tracks
    return {
        "suite": "publish_gate",
        "gate": True,
        "pass": all_passed,
        "published_slugs": slugs,
        "meta_errors": meta_errors,
        "build_scan": build_scan,
        "tracks_checked": len(track_results),
        "tracks_passed": len(track_results) - len(failed_tracks),
        "failed_tracks": failed_tracks,
        "warnings": [
            {"slug": t["slug"], "warnings": t["warnings"]}
            for t in track_results
            if t["warnings"]
        ],
    }
