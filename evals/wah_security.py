"""Security evals for the public Wah! API, local dev server, and deploy config."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

from .config import ROOT

RUNNER_JS = Path(__file__).resolve().parent / "wah_security_runner.cjs"


def _run_wah_node_suite() -> dict:
    proc = subprocess.run(
        ["node", str(RUNNER_JS)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        parsed = json.loads(proc.stdout)
    except ValueError:
        return {
            "pass": False,
            "passed": 0,
            "failed": 1,
            "total": 1,
            "checks": [{"name": "wah_node_runner", "pass": False, "error": proc.stderr.strip() or proc.stdout.strip()}],
        }
    return {"pass": proc.returncode == 0 and parsed.get("failed", 1) == 0, **parsed}


def _check_local_serve_traversal() -> dict:
    """Verify player/serve.py blocks '..' path traversal in translate_path."""
    spec = importlib.util.spec_from_file_location("eval_player_serve", ROOT / "player" / "serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    handler = mod.Handler.__new__(mod.Handler)
    checks = []
    for probe in ("/../README.md", "/%2e%2e/README.md", "/data/../../.local/webhook.json"):
        translated = handler.translate_path(probe)
        blocked = translated.endswith("__denied__") or translated.endswith("__missing__")
        checks.append({"name": f"serve_blocks:{probe}", "pass": blocked, "got": Path(translated).name})
    return {
        "pass": all(c["pass"] for c in checks),
        "checks": checks,
    }


def _check_vercel_headers() -> dict:
    """Verify deploy/vercel.json configures required consumer security headers."""
    vpath = ROOT / "deploy" / "vercel.json"
    if not vpath.is_file():
        return {"pass": False, "present": [], "missing": ["vercel.json missing"]}
    cfg = json.loads(vpath.read_text())
    present: set[str] = set()
    for rule in cfg.get("headers") or []:
        for h in rule.get("headers") or []:
            present.add(str(h.get("key", "")).lower())
    required = [
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "content-security-policy",
    ]
    missing = [h for h in required if h not in present]
    return {"pass": not missing, "present": sorted(present), "missing": missing}


def run_security_eval() -> dict:
    wah = _run_wah_node_suite()
    serve = _check_local_serve_traversal()
    headers = _check_vercel_headers()
    passed = wah["pass"] and serve["pass"] and headers["pass"]
    return {
        "suite": "security",
        "gate": True,
        "pass": passed,
        "wah_api": wah,
        "local_serve": serve,
        "vercel_headers": headers,
    }
