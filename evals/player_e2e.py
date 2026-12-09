"""Playwright E2E browser eval for player/index.html and /basics.

Starts a temporary local `player/serve.py --no-auto` on an ephemeral port, runs
`evals/player_e2e_runner.cjs`, and shuts the server down cleanly.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import ROOT

RUNNER_JS = Path(__file__).resolve().parent / "player_e2e_runner.cjs"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


def run_player_e2e(root: Path = ROOT) -> dict:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [sys.executable, str(root / "player" / "serve.py"), "--port", str(port), "--no-auto"],
        cwd=str(root / "player"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not _wait_ready(f"{base_url}/catalog.json"):
            return {
                "suite": "ui",
                "gate": True,
                "pass": False,
                "passed": 0,
                "failed": 1,
                "total": 1,
                "checks": [{"name": "local_server_start", "pass": False, "error": "serve.py did not become ready"}],
            }
        proc = subprocess.run(
            ["node", str(RUNNER_JS), base_url],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        try:
            parsed = json.loads(proc.stdout)
        except ValueError:
            return {
                "suite": "ui",
                "gate": True,
                "pass": False,
                "passed": 0,
                "failed": 1,
                "total": 1,
                "checks": [
                    {
                        "name": "playwright_runner",
                        "pass": False,
                        "error": (proc.stderr or proc.stdout).strip()[:400],
                    }
                ],
            }
        return {
            "suite": "ui",
            "gate": True,
            "pass": proc.returncode == 0 and parsed.get("failed", 1) == 0,
            **parsed,
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
