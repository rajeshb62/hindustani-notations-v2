#!/usr/bin/env python3
"""Publish the listener site (read-only player + /basics) to Vercel.

The public site is a static, read-only copy of player/: no feedback panel, no
Sam taps, no local API. It carries only the recordings listed in
deploy/published.json, and streams their audio from the Internet Archive.

    python3 -m pipeline.publish --dry-run     # build and show what would change
    python3 -m pipeline.publish --no-deploy   # update the deploy folder only
    python3 -m pipeline.publish               # update it and deploy to production

The deploy folder (default ~/hn_deploy/yaman) is the one linked to the Vercel
project; everything in it except .vercel/ is rebuilt on each publish.

The one server part is deploy/api/: the Wah! endpoint (/api/wah/<slug>), which keeps the
public site's listeners' Wah!s in the project's Upstash Redis store. It accepts only the
published recordings, listed for it in api/_tracks.json.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from pipeline.fetch_audio import SOURCES, audio_urls, canonical_audio_url

LOCAL_PATH_RE = re.compile(r"(^|[\s\"'])(/Users/|/home/|[A-Za-z]:\\)")


def sanitize_performance(perf: dict) -> dict:
    """Return a copy of performance.json safe for public publishing (no local paths or internal plumbing)."""
    out = {k: v for k, v in perf.items() if k != "pipeline"}
    if isinstance(out.get("sa_estimate"), dict):
        out["sa_estimate"] = {k: v for k, v in out["sa_estimate"].items() if k != "audio_used"}

    def _scrub(val):
        if isinstance(val, dict):
            return {k: _scrub(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_scrub(v) for v in val]
        if isinstance(val, str) and LOCAL_PATH_RE.search(val):
            return Path(val).name
        return val

    return _scrub(out)


def pack_notes(notes: list[dict]) -> dict:
    """Pack verbose note dicts into delta-encoded columnar integer arrays for fast transfer & parsing."""
    dt: list[int] = []
    dur: list[int] = []
    dh: list[int] = []
    conf: list[int] = []
    flags: list[int] = []
    glides: list[int] = []
    prev_t = 0
    prev_h = 0
    for n in notes:
        ti = round(float(n["t"]) * 1000)
        dt.append(ti - prev_t)
        prev_t = ti
        dur.append(round(float(n["dur"]) * 1000))
        hi = round(float(n["hz"]) * 10)
        dh.append(hi - prev_h)
        prev_h = hi
        conf.append(round(float(n.get("conf", 0.0)) * 100))
        fl = (
            (1 if n.get("orn") else 0)
            | (2 if n.get("onset") else 0)
            | (4 if n.get("raga_only") else 0)
        )
        g = n.get("glide")
        if g:
            fl |= 8
            glides.append(round(float(g) * 1000))
        flags.append(fl)
    return {"tScale": 1000, "hScale": 10, "dt": dt, "d": dur, "dh": dh, "c": conf, "f": flags, "g": glides}


def pack_contour(contour: dict) -> dict:
    """Delta-encode contour runs into compact integers (step + [[t0_cs, [c0, dc1, ...]], ...])."""
    runs = contour.get("runs") or []
    druns: list[list] = []
    for run in runs:
        if not (isinstance(run, list) and len(run) == 2 and run[1]):
            continue
        rt0, arr = run
        r0 = round(float(rt0) * 100)
        c0 = round(float(arr[0]))
        diffs = [c0]
        prev = c0
        for v in arr[1:]:
            iv = round(float(v))
            diffs.append(iv - prev)
            prev = iv
        druns.append([r0, diffs])
    return {"step": contour.get("step", 0.01), "druns": druns}


def compute_pitch_range(perf: dict) -> list[float] | None:
    """Precompute [lo, hi] ambient pitch range (0.5th..99.5th percentile +/- 80c)."""
    vals: list[float] = []
    runs = (perf.get("contour") or {}).get("runs") if isinstance(perf.get("contour"), dict) else None
    if runs:
        stride = max(1, len(runs) // 400)
        for ri in range(0, len(runs), stride):
            arr = runs[ri][1]
            for k in range(0, len(arr), 8):
                vals.append(float(arr[k]))
    if len(vals) < 20:
        return None
    vals.sort()
    lo = vals[int(len(vals) * 0.005)] - 80.0
    hi = vals[int(len(vals) * 0.995)] + 80.0
    if hi - lo < 1100.0:
        mid = (lo + hi) * 0.5
        lo, hi = mid - 550.0, mid + 550.0
    return [round(lo, 1), round(hi, 1)]


def build_listener_track(perf: dict, track_dir: Path) -> tuple[dict, dict | None]:
    """Produce a slim, fast-loading listener performance.json plus an optional lazy detail.json."""
    out = sanitize_performance(perf)
    out.pop("removed_notes", None)

    pitch_range = compute_pitch_range(out)
    if pitch_range is not None:
        out["pitch_range"] = pitch_range

    detail: dict = {}
    contour = out.pop("contour", None)
    if isinstance(contour, dict) and contour.get("runs"):
        detail["contour_p"] = pack_contour(contour)
    envelope = out.pop("envelope", None)
    if isinstance(envelope, dict) and envelope.get("b64"):
        if "ref_db" in envelope:
            out["envelope_ref_db"] = envelope["ref_db"]
        detail["envelope"] = envelope
    # Hearing: Notes plays these in place of the phase-aware notes (pipeline/hear_notes.py);
    # only needed once Notes plays, so they ride with the lazily loaded detail.
    hear = out.pop("hear_notes", None)
    if isinstance(hear, list) and hear:
        detail["hear_notes_p"] = pack_notes(hear)
    if detail:
        out["detail"] = "detail.json"

    notes = out.get("notes")
    if isinstance(notes, list) and notes:
        out["notes_p"] = pack_notes(notes)
        out.pop("notes", None)

    # Bundle small overlay JSONs directly into performance.json so each track loads in 1 request.
    overlay: dict = {}
    taal_path = track_dir / "taal.json"
    taal_obj = None
    if taal_path.is_file():
        taal_obj = json.loads(taal_path.read_text())
        overlay["taal"] = taal_obj
    sam_path = track_dir / "sam.json"
    if sam_path.is_file():
        sam_obj = json.loads(sam_path.read_text())
        if isinstance(sam_obj, dict):
            compact_sam: dict = {
                "sams": [round(float(x["t"]), 3) if isinstance(x, dict) else round(float(x), 3)
                         for x in (sam_obj.get("sams") or [])]
            }
            if not (isinstance(taal_obj, dict) and taal_obj.get("sections")) and sam_obj.get("sections"):
                compact_sam["sections"] = sam_obj["sections"]
            overlay["sam"] = compact_sam
    for key, fname in (("bandish", "bandish.json"), ("expression", "expression.json")):
        fp = track_dir / fname
        if fp.is_file():
            overlay[key] = json.loads(fp.read_text())
    if overlay:
        out["overlay"] = overlay

    return out, (detail or None)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path.home() / "hn_deploy" / "yaman"
PROJECT = "hindustani-notations"
SITE = "https://hindustani-notations.vercel.app"

# All NCPA recordings are 128 kbps 48 kHz CBR MP3s (exact 384-byte, 24 ms frames).
# Cache the opening ~16.4s (683 frames = 262,272 bytes) at Vercel Edge via /api/head/<slug>.
CBR_FRAME_BYTES = 384
CBR_FRAME_DUR = 0.024
HEAD_FRAMES = 683
HEAD_BYTES = HEAD_FRAMES * CBR_FRAME_BYTES


def audio_head_meta(slug: str) -> dict:
    """Return fast-start metadata for a published track (CBR frame alignment + edge head URL)."""
    size = SOURCES[slug][3]
    urls = audio_urls(slug)
    cbr = size > HEAD_BYTES and (size % CBR_FRAME_BYTES == 0)
    head_bytes = min(HEAD_BYTES, size)
    meta: dict = {
        "urls": urls,
        "bytes": size,
        "headBytes": head_bytes,
        "frameBytes": CBR_FRAME_BYTES if cbr else 0,
        "frameDur": CBR_FRAME_DUR if cbr else 0.0,
        "duration": round((size // CBR_FRAME_BYTES) * CBR_FRAME_DUR, 3) if cbr else 0.0,
        "headUrl": f"/api/head/{slug}?v={size}" if cbr else None,
    }
    return meta

# Files the player and /basics load, copied from player/.
PLAYER_FILES = ["index.html", "basics.html", "ragas.json"]
# Per-recording files the player loads. feedback.json (private listening notes),
# wah.json (the local app's Wah!s: the public site's Wah!s are its listeners' own)
# and everything pipeline-internal stay local.
TRACK_FILES = ["performance.json", "bandish.json", "expression.json",
               "sam.json", "sam_taps.json", "taal.json"]
REQUIRED_TRACK_FILES = {"performance.json"}
KEEP = {".vercel"}


def published_slugs(root: Path) -> list[str]:
    return list(json.loads((root / "deploy" / "published.json").read_text())["tracks"])


def _short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:8]


def _safe_inline_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def minify_html(html: str) -> str:
    """Safely shrink published HTML by stripping HTML/CSS/full-line JS comments and indentation."""
    parts = re.split(r"(<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>)", html, flags=re.DOTALL | re.IGNORECASE)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        low = part.lower()
        if low.startswith("<style"):
            m = re.match(r"(<style\b[^>]*>)(.*?)(</style>)", part, flags=re.DOTALL | re.IGNORECASE)
            if m:
                css = re.sub(r"/\*.*?\*/", "", m.group(2), flags=re.DOTALL)
                css = "\n".join(line.strip() for line in css.splitlines() if line.strip())
                out.append(m.group(1) + css + m.group(3))
            else:
                out.append(part)
        elif low.startswith("<script"):
            m = re.match(r"(<script\b[^>]*>)(.*?)(</script>)", part, flags=re.DOTALL | re.IGNORECASE)
            if m and 'type="application/json"' not in m.group(1).lower():
                js_lines = []
                for line in m.group(2).splitlines():
                    s = line.strip()
                    if not s or s.startswith("//"):
                        continue
                    js_lines.append(s)
                out.append(m.group(1) + "\n".join(js_lines) + m.group(3))
            else:
                out.append(part)
        else:
            chunk = re.sub(r"<!--.*?-->", "", part, flags=re.DOTALL)
            chunk = "\n".join(line.strip() for line in chunk.splitlines() if line.strip())
            out.append(chunk)
    return "\n".join(p for p in out if p) + "\n"


def _inject_early_head(html: str, snippet: str) -> str:
    low = html.lower()
    for marker in ("<style", "</head>"):
        idx = low.find(marker)
        if idx >= 0:
            return html[:idx] + snippet + html[idx:]
    return html


def build(root: Path, dest: Path, slugs: list[str]) -> None:
    """Write the complete listener site into an empty folder ``dest``."""
    player, data = root / "player", root / "data"
    catalog = {c["id"]: c for c in json.loads((player / "catalog.json").read_text())}
    problems = []
    for slug in slugs:
        if slug not in catalog:
            problems.append(f"{slug}: not in player/catalog.json")
        if slug not in SOURCES:
            problems.append(f"{slug}: no Internet Archive source in pipeline/fetch_audio.py")
        for name in REQUIRED_TRACK_FILES:
            if not (data / slug / name).is_file():
                problems.append(f"{slug}: missing data/{slug}/{name}")
    if len(set(slugs)) != len(slugs):
        problems.append("deploy/published.json lists a recording twice")
    if problems:
        raise SystemExit("Cannot publish:\n  " + "\n  ".join(problems))

    for name in PLAYER_FILES:
        shutil.copy2(player / name, dest / name)
    shutil.copytree(player / "thekas", dest / "thekas",
                    ignore=shutil.ignore_patterns(".*"))
    shutil.copy2(root / "deploy" / "vercel.json", dest / "vercel.json")
    shutil.copytree(root / "deploy" / "api", dest / "api",
                    ignore=shutil.ignore_patterns(".*", "_tracks.json", "_audio.json"))
    (dest / "api" / "_tracks.json").write_text(json.dumps(slugs) + "\n")
    audio_meta = {s: audio_head_meta(s) for s in slugs}
    (dest / "api" / "_audio.json").write_text(json.dumps({
        s: {
            "urls": m["urls"],
            "bytes": m["bytes"],
            "headBytes": m["headBytes"],
            "frameBytes": m["frameBytes"],
        }
        for s, m in audio_meta.items()
    }, separators=(",", ":")) + "\n")
    (dest / "config.json").write_text(json.dumps({"readonly": True}))
    (dest / ".gitignore").write_text(".vercel\n")

    perf_hashes: dict[str, str] = {}
    for slug in slugs:
        out = dest / "data" / slug
        out.mkdir(parents=True)
        am = audio_meta[slug]
        for name in TRACK_FILES:
            src = data / slug / name
            if not src.is_file():
                continue
            if name == "performance.json":
                perf, detail = build_listener_track(json.loads(src.read_text()), data / slug)
                perf["audio"] = canonical_audio_url(slug)
                perf["audio_sources"] = am["urls"]
                perf["audio_bytes"] = am["bytes"]
                if am["headUrl"]:
                    perf["head_url"] = am["headUrl"]
                    perf["audio_head_bytes"] = am["headBytes"]
                    perf["audio_frame_bytes"] = am["frameBytes"]
                    perf["audio_frame_dur"] = am["frameDur"]
                    perf["duration"] = am["duration"]
                if detail is not None:
                    det_bytes = json.dumps(detail, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    (out / "detail.json").write_bytes(det_bytes)
                    perf["detail"] = f"detail.json?v={_short_hash(det_bytes)}"
                perf_bytes = json.dumps(perf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                (out / name).write_bytes(perf_bytes)
                perf_hashes[slug] = _short_hash(perf_bytes)
            else:
                shutil.copy2(src, out / name)

    pub_catalog = []
    for s in slugs:
        entry = dict(catalog[s])
        am = audio_meta[s]
        base_path = entry.get("path") or f"./data/{s}/performance.json"
        h = perf_hashes.get(s)
        if h and "path" in entry:
            entry["path"] = f"{base_path.split('?')[0]}?v={h}"
        entry["bundled"] = True
        entry["audio_sources"] = am["urls"]
        entry["audio_bytes"] = am["bytes"]
        if am["headUrl"]:
            entry["head_url"] = am["headUrl"]
            entry["audio_head_bytes"] = am["headBytes"]
            entry["audio_frame_bytes"] = am["frameBytes"]
            entry["audio_frame_dur"] = am["frameDur"]
            entry["duration"] = am["duration"]
        pub_catalog.append(entry)
    (dest / "catalog.json").write_text(
        json.dumps(pub_catalog, indent=2, ensure_ascii=False) + "\n")

    # Inline tiny site bootstrap into published index.html and start fetching the initial track
    # from <head> before the browser even finishes parsing the body/styles/script.
    idx_path = dest / "index.html"
    idx_html = idx_path.read_text()
    if "</head>" in idx_html.lower():
        ragas_obj = json.loads((player / "ragas.json").read_text()) if (player / "ragas.json").is_file() else {}
        boot_json = _safe_inline_json({"readonly": True, "catalog": pub_catalog, "ragas": ragas_obj})
        first_origin = ""
        if pub_catalog and pub_catalog[0].get("audio_sources"):
            sp = urlsplit(pub_catalog[0]["audio_sources"][0])
            if sp.scheme and sp.netloc:
                first_origin = f"{sp.scheme}://{sp.netloc}"
        preconnect_tag = f'<link rel="preconnect" href="{first_origin}" crossorigin/>' if first_origin else ""
        prefetch_js = (
            "(function(){try{"
            "var b=JSON.parse(document.getElementById('hn-boot').textContent);"
            "window.__hnBoot=b;"
            "var c=b.catalog||[];"
            "if(!c.length)return;"
            "var ls=null,pos=0;try{ls=localStorage.getItem('hn.lastSlug');}catch(e){}"
            "var init=c.find(function(x){return x.id===ls;})||c[0];"
            "try{pos=parseFloat(localStorage.getItem('hn.pos.'+init.id)||'0')||0;}catch(e){}"
            "if(init&&init.audio_sources&&init.audio_sources.length){"
            "try{var u=new URL(init.audio_sources[0]);"
            f"if(u.origin&&u.origin!=={json.dumps(first_origin)}){{"
            "var l=document.createElement('link');l.rel='preconnect';l.href=u.origin;l.crossOrigin='anonymous';document.head.appendChild(l);"
            "}}catch(e){}"
            "}"
            "if(init&&init.head_url&&pos<10&&typeof MediaSource!=='undefined'&&MediaSource.isTypeSupported&&MediaSource.isTypeSupported('audio/mpeg')){"
            "window.__hnHeadPrefetch={url:init.head_url,p:fetch(init.head_url).catch(function(){return null;})};"
            "}"
            "if(init&&init.path){"
            "window.__hnPrefetch={url:init.path,p:fetch(init.path).then(function(r){return r.ok?r.json():null;}).catch(function(){return null;})};"
            "}"
            "}catch(e){}})();"
        )
        snippet = f'{preconnect_tag}<script id="hn-boot" type="application/json">{boot_json}</script><script>{prefetch_js}</script>'
        idx_html = _inject_early_head(minify_html(idx_html), snippet)
        idx_path.write_text(idx_html)

    # Inline thekas.json into published basics.html and minify it as well.
    basics_path = dest / "basics.html"
    basics_html = basics_path.read_text()
    if "</head>" in basics_html.lower():
        thekas_file = player / "thekas" / "thekas.json"
        if thekas_file.is_file():
            thekas_json = _safe_inline_json(json.loads(thekas_file.read_text()))
            basics_html = _inject_early_head(
                minify_html(basics_html),
                f'<script id="hn-thekas" type="application/json">{thekas_json}</script>',
            )
        else:
            basics_html = minify_html(basics_html)
        basics_path.write_text(basics_html)


def _files(base: Path) -> set[str]:
    return {str(p.relative_to(base)) for p in base.rglob("*")
            if p.is_file() and not (p.relative_to(base).parts[0] in KEEP or p.name == ".DS_Store")}


def changes(built: Path, out: Path) -> tuple[list[str], list[str], list[str]]:
    new, old = _files(built), _files(out) if out.is_dir() else set()
    added = sorted(new - old)
    removed = sorted(old - new)
    changed = sorted(f for f in new & old if not filecmp.cmp(built / f, out / f, shallow=False))
    return added, changed, removed


def check_linked(out: Path) -> None:
    link = out / ".vercel" / "project.json"
    try:
        name = json.loads(link.read_text()).get("projectName")
    except (OSError, ValueError):
        name = None
    if name != PROJECT:
        raise SystemExit(f"{out} is not linked to the Vercel project '{PROJECT}' "
                         f"(expected {link}); run `vercel link` there first.")


def dirty_publish_files(root: Path, slugs: list[str]) -> list[str]:
    """Return uncommitted git paths that affect the published site."""
    paths = [
        *(f"player/{name}" for name in PLAYER_FILES),
        "player/catalog.json",
        "player/thekas",
        "deploy",
    ]
    for slug in slugs:
        for name in TRACK_FILES:
            p = root / "data" / slug / name
            if p.is_file():
                paths.append(f"data/{slug}/{name}")
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain", "--", *paths],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if res.returncode != 0:
        return []
    return [line[3:].strip() for line in res.stdout.splitlines() if line.strip()]


def stale_upstream(root: Path, *, fetch: bool = True) -> tuple[int, str | None]:
    """Return (commits_behind, upstream_ref) for HEAD vs its tracking branch.
    Returns (0, None) when not in a git repo or HEAD has no upstream branch."""
    try:
        up = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return 0, None
    if up.returncode != 0:
        return 0, None
    upstream = up.stdout.strip()
    if not upstream:
        return 0, None
    if fetch and "/" in upstream:
        remote = upstream.split("/", 1)[0]
        res = subprocess.run(
            ["git", "fetch", "--quiet", remote],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            err = res.stderr.strip() or f"git fetch {remote} exited {res.returncode}"
            raise SystemExit(
                f"Cannot verify whether HEAD is up to date with {upstream} ({err}).\n"
                "Check your connection or pass --allow-stale."
            )
    cnt = subprocess.run(
        ["git", "rev-list", "--count", f"HEAD..{upstream}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if cnt.returncode != 0:
        return 0, upstream
    try:
        return int(cnt.stdout.strip()), upstream
    except ValueError:
        return 0, upstream


def sync(built: Path, out: Path) -> None:
    for p in out.iterdir():
        if p.name in KEEP:
            continue
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    for p in built.iterdir():
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, out / p.name)


NON_STATIC_BUILD_FILES = {"vercel.json", ".gitignore"}


def live_verify_paths(extra_paths: list[str] | None = None) -> list[str]:
    """Return static relative paths to fetch and byte-compare after deploy."""
    base = ["catalog.json", "config.json", "basics.html", "index.html", "thekas/thekas.json"]
    seen = set(base)
    out = list(base)
    for rel in extra_paths or []:
        if rel in seen or rel in NON_STATIC_BUILD_FILES or rel.startswith("api/"):
            continue
        seen.add(rel)
        out.append(rel)
    return out


def verify_live(built: Path, extra_paths: list[str] | None = None) -> list[str]:
    """Fetch published files back from the site and compare them, and ask the Wah!
    endpoint for the first recording's Wah!s."""
    bad = []
    slug = json.loads((built / "api" / "_tracks.json").read_text())[0]
    try:
        with urllib.request.urlopen(f"{SITE}/api/wah/{slug}", timeout=30) as r:
            if not isinstance(json.loads(r.read()).get("wahs"), list):
                bad.append("api/wah: unexpected reply")
    except (OSError, ValueError) as exc:
        bad.append(f"api/wah/{slug}: {exc}")
    if (built / "api" / "_audio.json").is_file():
        try:
            with urllib.request.urlopen(f"{SITE}/api/head/{slug}", timeout=30) as r:
                if r.status != 200 or not r.read(16):
                    bad.append(f"api/head/{slug}: empty reply")
        except OSError as exc:
            bad.append(f"api/head/{slug}: {exc}")
    for rel in live_verify_paths(extra_paths):
        url = f"{SITE}/{rel}"
        try:
            req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
        except OSError as exc:
            bad.append(f"{rel}: {exc}")
            continue
        if body != (built / rel).read_bytes():
            bad.append(f"{rel}: live copy differs")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Vercel-linked deploy folder")
    ap.add_argument("--dry-run", action="store_true", help="show what would change; touch nothing")
    ap.add_argument("--no-deploy", action="store_true", help="update the deploy folder but do not deploy")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="deploy even if published player/deploy/data files have uncommitted edits")
    ap.add_argument("--allow-stale", action="store_true",
                    help="deploy even if HEAD is behind its upstream branch (or git fetch fails)")
    args = ap.parse_args(argv)

    slugs = published_slugs(ROOT)
    if not args.dry_run and not args.no_deploy:
        if not args.allow_dirty:
            dirty = dirty_publish_files(ROOT, slugs)
            if dirty:
                raise SystemExit(
                    "Refusing to deploy with uncommitted changes in published files:\n  "
                    + "\n  ".join(dirty)
                    + "\nCommit these first (so production matches a git commit), or pass --allow-dirty."
                )
        if not args.allow_stale:
            behind, upstream = stale_upstream(ROOT)
            if behind > 0:
                raise SystemExit(
                    f"Refusing to deploy: HEAD is {behind} commit(s) behind {upstream}.\n"
                    "Pull/merge first (so production does not roll back merged changes), or pass --allow-stale."
                )
    with tempfile.TemporaryDirectory() as tmp:
        built = Path(tmp)
        build(ROOT, built, slugs)
        added, changed, removed = changes(built, args.out)
        print(f"Recordings: {', '.join(slugs)}")
        for label, items in (("added", added), ("changed", changed), ("removed", removed)):
            for f in items:
                print(f"  {label:8} {f}")
        if not (added or changed or removed):
            print("  deploy folder is already up to date")
        if args.dry_run:
            return 0

        check_linked(args.out)
        sync(built, args.out)
        print(f"Updated {args.out}")
        if args.no_deploy:
            return 0

        res = subprocess.run(["vercel", "--prod", "--yes"], cwd=args.out)
        if res.returncode:
            print("vercel deploy failed", file=sys.stderr)
            return res.returncode
        # The new version can take a few seconds to reach every edge after aliasing.
        verify_extra = added + changed
        for _ in range(12):
            bad = verify_live(built, extra_paths=verify_extra)
            if not bad:
                break
            time.sleep(5)
        if bad:
            print("Deployed, but the live site does not match yet:\n  " + "\n  ".join(bad),
                  file=sys.stderr)
            return 1
        print(f"Live at {SITE} and matches the build.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
