#!/usr/bin/env python3
"""Serve the player with HTTP Range so Chrome can scrub/rewind MP3s.

python3 -m http.server ignores Range and returns the whole file as 200.
Chrome then refuses currentTime changes and the playhead snaps to 0:00.

Also handles live qualitative feedback & Wah!s:
- POST /api/feedback/<slug> writes data/<slug>/feedback.json and (when new
  status="new" items arrive) fires a debounced webhook to T3 Code so an agent
  can process the feedback automatically (including qualitative "check again"
  inputs on automated Sams).
- POST /api/wah/<slug> writes data/<slug>/wah.json: the local app's Wah!s
  ({t, mode, created}), each an appreciation of what the singer is doing at t,
  replayed whenever the recording plays here. Not feedback: nothing is
  triggered. Never published, and low stakes: fine to reset or lose.
- GET /api/status/<slug> reports file mtimes so the open browser tab silently
  hot-reloads updated sam.json, feedback.json, and performance.json in place.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import mimetypes
import os
import re
import threading
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
WEBHOOK_CFG = REPO_ROOT / ".local" / "webhook.json"

_state_lock = threading.Lock()
_webhook_timers: dict[tuple[str, str], threading.Timer] = {}

AUTO_ENABLED = True
WEBHOOK_DEBOUNCE_S = 8.0
CLI_WEBHOOK_URL: str | None = None


def load_webhook_url() -> str | None:
    if CLI_WEBHOOK_URL:
        return CLI_WEBHOOK_URL.strip() or None
    env_url = os.environ.get("T3_FEEDBACK_WEBHOOK", "").strip()
    if env_url:
        return env_url
    if WEBHOOK_CFG.is_file():
        try:
            data = json.loads(WEBHOOK_CFG.read_text())
            url = (data.get("url") or "").strip() if isinstance(data, dict) else ""
            if url:
                return url
        except (OSError, ValueError):
            pass
    return None


def has_new_feedback(old_items: list, new_items: list) -> bool:
    """Return True when new_items introduces any status=='new' entry not already in old_items."""
    def key_of(it: dict) -> tuple:
        return (it.get("id") or "", round(float(it.get("start", 0)), 2),
                round(float(it.get("end", 0)), 2), str(it.get("text", "")))

    old_new = {key_of(it) for it in old_items if isinstance(it, dict) and it.get("status") == "new"}
    cur_new = {key_of(it) for it in new_items if isinstance(it, dict) and it.get("status") == "new"}
    return bool(cur_new - old_new)


def _file_mtime(path: Path) -> float:
    try:
        return round(path.stat().st_mtime, 3)
    except OSError:
        return 0.0


def status_payload(perf_dir: Path, slug: str) -> dict:
    return {
        "perf_mtime": _file_mtime(perf_dir / "performance.json"),
        "sam_mtime": _file_mtime(perf_dir / "sam.json"),
        "bandish_mtime": _file_mtime(perf_dir / "bandish.json"),
        "expr_mtime": _file_mtime(perf_dir / "expression.json"),
        "fb_mtime": _file_mtime(perf_dir / "feedback.json"),
        "webhook_configured": bool(load_webhook_url()),
    }


def _post_webhook(slug: str, kind: str, count: int) -> None:
    url = load_webhook_url()
    if not url:
        print(f"[webhook] New {kind} on {slug} saved, but no webhook URL configured "
              f"(set T3_FEEDBACK_WEBHOOK or {WEBHOOK_CFG.relative_to(REPO_ROOT)}).", flush=True)
        return
    body = json.dumps({"slug": slug, "kind": kind, "count": count}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "hindustani-notations-local/1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"[webhook] Triggered T3 task for {slug} ({kind}) -> HTTP {resp.status}", flush=True)
    except urllib.error.HTTPError as exc:
        print(f"[webhook] HTTP {exc.code} triggering T3 task for {slug} ({kind})", flush=True)
    except Exception as exc:
        print(f"[webhook] Could not reach webhook for {slug}: {exc}", flush=True)


def schedule_webhook(slug: str, kind: str, count: int) -> None:
    if not AUTO_ENABLED:
        return
    key = (slug, kind)
    with _state_lock:
        prev = _webhook_timers.get(key)
        if prev is not None:
            prev.cancel()
        timer = threading.Timer(WEBHOOK_DEBOUNCE_S, _post_webhook, args=(slug, kind, count))
        timer.daemon = True
        _webhook_timers[key] = timer
        timer.start()


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        rel = unquote(urlparse(path).path).lstrip("/")
        if not rel or rel.endswith("/"):
            rel = (rel or "") + "index.html"
        if any(part == ".." for part in Path(rel).parts):
            return str(ROOT / "__denied__")
        candidate = ROOT / rel
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            pass
        return str(ROOT / "__missing__")

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        out = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self) -> None:
        parsed = urlparse(self.path).path
        if parsed in ("/basics", "/basics/"):
            basics = ROOT / "basics.html"
            if basics.is_file():
                self._send_file(basics)
                return
        m = re.fullmatch(r"/api/status/([a-z0-9-]+)", parsed)
        if m:
            slug = m.group(1)
            perf_dir = ROOT / "data" / slug
            if not (perf_dir / "performance.json").is_file():
                self.send_error(404, "Unknown performance")
                return
            self._send_json(status_payload(perf_dir, slug))
            return
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "File not found")
            return
        self._send_file(path)

    def do_POST(self) -> None:
        m = re.fullmatch(r"/api/(feedback|wah)/([a-z0-9-]+)", urlparse(self.path).path)
        slug = m.group(2) if m else None
        perf_dir = ROOT / "data" / slug if slug else None
        if not perf_dir or not (perf_dir / "performance.json").is_file():
            self.send_error(404, "Unknown performance")
            return
        kind = m.group(1)
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            items = json.loads(body)
            if not isinstance(items, list):
                raise ValueError("expected a list")
            if kind == "feedback":
                for it in items:
                    if not (isinstance(it, dict) and isinstance(it.get("text"), str)
                            and float(it["start"]) <= float(it["end"])):
                        raise ValueError("each item needs start <= end and text")
                items.sort(key=lambda it: float(it["start"]))
            else:
                clean = []
                for it in items:
                    if not isinstance(it, dict):
                        raise ValueError("each Wah! needs t")
                    t = float(it["t"])
                    if not (math.isfinite(t) and t >= 0):
                        raise ValueError("t must be a time >= 0")
                    clean.append({**it, "t": round(t, 2)})
                items = sorted(clean, key=lambda it: it["t"])
        except (ValueError, KeyError, TypeError) as exc:
            self.send_error(400, f"Bad {kind}: {exc}")
            return

        dest = perf_dir / f"{kind}.json"
        old_items: list = []
        if dest.is_file():
            try:
                old_items = json.loads(dest.read_text())
            except (OSError, ValueError):
                old_items = []
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(dest)

        queued: str | None = None
        if AUTO_ENABLED and slug:
            if kind == "feedback" and has_new_feedback(old_items, items):
                schedule_webhook(slug, "feedback", len(items))
                queued = "webhook"

        self._send_json({"saved": len(items), "queued": queued})

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path).path
        if parsed in ("/basics", "/basics/"):
            basics = ROOT / "basics.html"
            if basics.is_file():
                self._send_file(basics, head_only=True)
                return
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404, "File not found")
            return
        self._send_file(path, head_only=True)

    def _send_file(self, path: Path, head_only: bool = False) -> None:
        length = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        range_h = self.headers.get("Range")
        accept_enc = self.headers.get("Accept-Encoding", "")
        compressible = path.suffix.lower() in {".html", ".json", ".js", ".css", ".svg", ".txt"}
        if not range_h and compressible and length >= 512 and "gzip" in accept_enc:
            gz = gzip.compress(path.read_bytes(), compresslevel=5)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(gz)))
            self.end_headers()
            if not head_only:
                self.wfile.write(gz)
            return

        start, end = 0, length - 1
        status = 200
        if range_h and range_h.startswith("bytes=") and length:
            spec = range_h.split("=", 1)[1].strip()
            if "," not in spec:
                a, _, b = spec.partition("-")
                try:
                    if a == "" and b:
                        suffix = int(b)
                        start = max(length - suffix, 0)
                    else:
                        start = int(a) if a else 0
                        end = int(b) if b else length - 1
                    start = max(0, min(start, length - 1))
                    end = max(start, min(end, length - 1))
                    status = 206
                except ValueError:
                    status = 200
                    start, end = 0, length - 1

        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
            self.send_header("Content-Length", str(end - start + 1))
        else:
            self.send_header("Content-Length", str(length))
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    global AUTO_ENABLED, CLI_WEBHOOK_URL
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--webhook-url", default=None, help="T3 Code webhook URL for automatic feedback processing")
    p.add_argument("--no-auto", action="store_true", help="Disable automatic feedback webhook triggers")
    args = p.parse_args()
    AUTO_ENABLED = not args.no_auto
    CLI_WEBHOOK_URL = args.webhook_url

    httpd = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Player: http://{args.bind}:{args.port}/")
    print("Chrome needs this server (not python -m http.server) to scrub/rewind.")
    if AUTO_ENABLED:
        wh = "configured" if load_webhook_url() else f"not configured (put {{\"url\":\"...\"}} in {WEBHOOK_CFG.relative_to(REPO_ROOT)} or set T3_FEEDBACK_WEBHOOK)"
        print(f"Auto-loop: Feedback webhook: {wh}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
