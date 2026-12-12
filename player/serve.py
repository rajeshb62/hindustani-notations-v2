#!/usr/bin/env python3
"""Serve the player with HTTP Range so Chrome can scrub/rewind MP3s.

python3 -m http.server ignores Range and returns the whole file as 200.
Chrome then refuses currentTime changes and the playhead snaps to 0:00.

Also handles live feedback & Sam loop:
- POST /api/feedback/<slug> writes data/<slug>/feedback.json and (when new
  status="new" items arrive) fires a debounced webhook to T3 Code so an agent
  can process the feedback automatically.
- POST /api/sam_taps/<slug> writes data/<slug>/sam_taps.json and automatically
  (debounced 15s) applies the taps when taal.json + no_vocals.wav exist: with
  an existing sam.json, pipeline.propagate_taps puts each tap on its Dha,
  verifies it against the tabla, and re-solves the Sams between it and the
  neighbouring taps when it exposes a phase or cycle-length error (a
  timing-only difference leaves them be); without one, pipeline.audit_sam --apply
  solves zero-tap 3-modality Sams (rhythm + pitch + phonetic rolls). Fires the
  webhook if taal.json does not exist yet, or when propagate_taps reports
  something needing review (a tap the tabla puts elsewhere, or another taal
  fitting better).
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
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
WEBHOOK_CFG = REPO_ROOT / ".local" / "webhook.json"

_state_lock = threading.Lock()
_sam_timers: dict[str, threading.Timer] = {}
_sam_locks: dict[str, threading.Lock] = {}
_sam_running: set[str] = set()
_webhook_timers: dict[tuple[str, str], threading.Timer] = {}

AUTO_ENABLED = True
SAM_DEBOUNCE_S = 15.0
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
    with _state_lock:
        tracking = slug in _sam_running
    return {
        "perf_mtime": _file_mtime(perf_dir / "performance.json"),
        "sam_mtime": _file_mtime(perf_dir / "sam.json"),
        "taps_mtime": _file_mtime(perf_dir / "sam_taps.json"),
        "bandish_mtime": _file_mtime(perf_dir / "bandish.json"),
        "expr_mtime": _file_mtime(perf_dir / "expression.json"),
        "fb_mtime": _file_mtime(perf_dir / "feedback.json"),
        "sam_tracking": tracking,
        "webhook_configured": bool(load_webhook_url()),
    }


def _sam_retrack_cmd(py: str, slug: str, perf_dir: Path) -> tuple[list[str], bool]:
    """Choose the Sam command for `slug`: zero-tap 3-modality audit_sam when no sam.json exists."""
    has_sams = (perf_dir / "sam.json").is_file()
    if has_sams:
        return [py, "-m", "pipeline.propagate_taps", slug], True
    return [py, "-m", "pipeline.audit_sam", slug, "--apply"], False


def _run_sam_retrack(slug: str) -> None:
    with _state_lock:
        lock = _sam_locks.setdefault(slug, threading.Lock())
    with lock:
        perf_dir = REPO_ROOT / "data" / slug
        taps_path = perf_dir / "sam_taps.json"
        if not taps_path.is_file():
            return
        try:
            if not json.loads(taps_path.read_text()):
                return
        except (OSError, ValueError):
            return
        with _state_lock:
            _sam_running.add(slug)
        py = str(VENV_PY if VENV_PY.is_file() else sys.executable)
        cmd, has_sams = _sam_retrack_cmd(py, slug, perf_dir)
        print(f"[auto-sam] {'Applying taps to' if has_sams else 'Zero-tap 3-modality tracking'} {slug}...", flush=True)
        try:
            res = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=180 if has_sams else 600,
            )
            if res.returncode == 0:
                first_line = (res.stdout.strip().splitlines() or ["done"])[0]
                print(f"[auto-sam] {first_line}", flush=True)
                review = re.search(r"^needs_review: (\d+)", res.stdout, re.M)
                if review and int(review.group(1)) > 0:
                    print(f"[auto-sam] {review.group(1)} stretch(es) need a wider look", flush=True)
                    schedule_webhook(slug, "sam_taps", int(review.group(1)))
            else:
                err = (res.stderr or res.stdout or "").strip().splitlines()[-1:]
                print(f"[auto-sam] Failed for {slug} (exit {res.returncode}): {err}", flush=True)
        except Exception as exc:
            print(f"[auto-sam] Error for {slug}: {exc}", flush=True)
        finally:
            with _state_lock:
                _sam_running.discard(slug)


def schedule_sam_retrack(slug: str) -> None:
    if not AUTO_ENABLED:
        return
    with _state_lock:
        prev = _sam_timers.get(slug)
        if prev is not None:
            prev.cancel()
        timer = threading.Timer(SAM_DEBOUNCE_S, _run_sam_retrack, args=(slug,))
        timer.daemon = True
        _sam_timers[slug] = timer
        timer.start()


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
        m = re.fullmatch(r"/api/(feedback|sam_taps|wah)/([a-z0-9-]+)", urlparse(self.path).path)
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
            elif kind == "wah":
                clean = []
                for it in items:
                    if not isinstance(it, dict):
                        raise ValueError("each Wah! needs t")
                    t = float(it["t"])
                    if not (math.isfinite(t) and t >= 0):
                        raise ValueError("t must be a time >= 0")
                    clean.append({**it, "t": round(t, 2)})
                items = sorted(clean, key=lambda it: it["t"])
            else:
                items = sorted(round(float(t), 3) for t in items)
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
            if kind == "sam_taps" and items and items != old_items:
                has_taal = (perf_dir / "taal.json").is_file()
                has_stem = (perf_dir / "work" / "no_vocals.wav").is_file()
                if has_taal and has_stem:
                    schedule_sam_retrack(slug)
                    queued = "sam_retrack"
                else:
                    schedule_webhook(slug, "sam_taps", len(items))
                    queued = "webhook"
            elif kind == "feedback" and has_new_feedback(old_items, items):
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
    global AUTO_ENABLED, SAM_DEBOUNCE_S, CLI_WEBHOOK_URL
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--webhook-url", default=None, help="T3 Code webhook URL for automatic feedback processing")
    p.add_argument("--sam-debounce", type=float, default=15.0, help="Seconds after last Sam tap before auto re-tracking")
    p.add_argument("--no-auto", action="store_true", help="Disable automatic Sam re-tracking and webhook triggers")
    args = p.parse_args()
    AUTO_ENABLED = not args.no_auto
    SAM_DEBOUNCE_S = max(1.0, args.sam_debounce)
    CLI_WEBHOOK_URL = args.webhook_url

    httpd = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Player: http://{args.bind}:{args.port}/")
    print("Chrome needs this server (not python -m http.server) to scrub/rewind.")
    if AUTO_ENABLED:
        wh = "configured" if load_webhook_url() else f"not configured (put {{\"url\":\"...\"}} in {WEBHOOK_CFG.relative_to(REPO_ROOT)} or set T3_FEEDBACK_WEBHOOK)"
        print(f"Auto-loop: Sam re-track ({SAM_DEBOUNCE_S:.0f}s debounce) · Feedback webhook: {wh}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
