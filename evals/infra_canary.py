"""Live infra canary: Internet Archive Range-206 streams + Vercel/Upstash site health."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from pipeline.fetch_audio import SOURCES
from pipeline.publish import SITE, published_slugs

from .config import ROOT

UA = "hindustani-notations-canary/1"


def _check_archive_stream(slug: str, timeout: float = 20.0) -> dict:
    if slug not in SOURCES:
        return {"slug": slug, "pass": False, "error": "missing from SOURCES"}
    ident, filename, _local_name, expected_size = SOURCES[slug]
    url = f"https://archive.org/download/{ident}/{filename}"
    req = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-1023", "User-Agent": UA},
        method="GET",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body = resp.read(2048)
            cr = resp.headers.get("Content-Range", "")
            ttfb_ms = round((time.monotonic() - t0) * 1000, 1)
    except Exception as exc:
        return {
            "slug": slug,
            "url": url,
            "pass": False,
            "ttfb_ms": round((time.monotonic() - t0) * 1000, 1),
            "error": str(exc),
        }

    m = re.match(r"bytes\s+0-1023/(\d+)", cr)
    total_bytes = int(m.group(1)) if m else None
    size_ok = (expected_size is None) or (total_bytes == expected_size)
    ok = status == 206 and len(body) == 1024 and total_bytes is not None and size_ok
    out = {
        "slug": slug,
        "url": url,
        "pass": ok,
        "status": status,
        "bytes_read": len(body),
        "total_bytes": total_bytes,
        "expected_bytes": expected_size,
        "ttfb_ms": ttfb_ms,
    }
    if not ok:
        out["error"] = f"status={status} len={len(body)} content_range={cr!r} expected={expected_size}"
    return out


def _check_live_site(site: str, slugs: list[str], write_probe: bool = False, timeout: float = 20.0) -> dict:
    checks: list[dict] = []

    def fetch(path: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict, bytes, float]:
        url = site.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"User-Agent": UA, "Cache-Control": "no-cache"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read(), round((time.monotonic() - t0) * 1000, 1)

    for path in ("/", "/basics", "/config.json", "/catalog.json"):
        try:
            st, hdrs, body, ms = fetch(path)
            ok = st == 200 and len(body) > 0
            detail: dict = {"name": f"GET {path}", "pass": ok, "status": st, "ms": ms}
            if path == "/config.json" and ok:
                cfg = json.loads(body)
                if cfg != {"readonly": True}:
                    detail["pass"] = False
                    detail["error"] = f"unexpected config.json: {cfg}"
            elif path == "/catalog.json" and ok:
                cat = json.loads(body)
                ids = [c.get("id") for c in cat]
                if not ids:
                    detail["pass"] = False
                    detail["error"] = "empty catalog.json"
                detail["tracks"] = len(ids)
            checks.append(detail)
        except Exception as exc:
            checks.append({"name": f"GET {path}", "pass": False, "error": str(exc)})

    if slugs:
        slug = slugs[0]
        try:
            st, _, body, ms = fetch(f"/api/wah/{slug}")
            parsed = json.loads(body)
            ok = st == 200 and isinstance(parsed.get("wahs"), list)
            checks.append({
                "name": f"GET /api/wah/{slug}",
                "pass": ok,
                "status": st,
                "ms": ms,
                "count": len(parsed.get("wahs") or []) if ok else None,
            })
        except Exception as exc:
            checks.append({"name": f"GET /api/wah/{slug}", "pass": False, "error": str(exc)})

        if write_probe:
            try:
                st_p, _, body_p, ms_p = fetch(f"/api/wah/{slug}", method="POST", payload={"t": 1.23})
                p = json.loads(body_p)
                tok = p.get("token")
                ok_p = st_p == 201 and isinstance(tok, str)
                checks.append({"name": f"POST /api/wah/{slug}", "pass": ok_p, "status": st_p, "ms": ms_p})
                if ok_p:
                    st_d, _, body_d, ms_d = fetch(f"/api/wah/{slug}", method="DELETE", payload={"token": tok})
                    d = json.loads(body_d)
                    checks.append({
                        "name": f"DELETE /api/wah/{slug}",
                        "pass": st_d == 200 and d.get("removed") is True,
                        "status": st_d,
                        "ms": ms_d,
                    })
            except Exception as exc:
                checks.append({"name": f"WRITE_PROBE /api/wah/{slug}", "pass": False, "error": str(exc)})

    return {"site": site, "pass": all(c["pass"] for c in checks), "checks": checks}


def run_infra_canary(
    root: Path = ROOT,
    *,
    site: str = SITE,
    write_probe: bool = False,
) -> dict:
    slugs = published_slugs(root)
    streams = [_check_archive_stream(s) for s in slugs]
    live = _check_live_site(site, slugs, write_probe=write_probe)
    passed = all(s["pass"] for s in streams) and live["pass"]
    return {
        "suite": "infra",
        "gate": True,
        "pass": passed,
        "archive_streams": streams,
        "live_site": live,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Run live Internet Archive + Vercel/Upstash infra canary.")
    p.add_argument("--site", default=SITE)
    p.add_argument("--write-probe", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)
    res = run_infra_canary(site=args.site, write_probe=args.write_probe)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n")
    ok_streams = sum(1 for s in res["archive_streams"] if s["pass"])
    ok_live = sum(1 for c in res["live_site"]["checks"] if c["pass"])
    print(
        f"[GATE] infra: {'PASS' if res['pass'] else 'FAIL'} | "
        f"archive={ok_streams}/{len(res['archive_streams'])} · "
        f"live={ok_live}/{len(res['live_site']['checks'])}"
    )
    if not res["pass"]:
        for s in res["archive_streams"]:
            if not s["pass"]:
                print(f"  FAIL stream {s['slug']}: {s.get('error') or s}")
        for c in res["live_site"]["checks"]:
            if not c["pass"]:
                print(f"  FAIL live {c['name']}: {c.get('error') or c}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
