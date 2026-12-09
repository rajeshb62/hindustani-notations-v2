#!/usr/bin/env python3
"""Unified eval runner for Hindustani Notations.

Usage:
    .venv/bin/python -m evals.run                          # gates + accuracy (fast default)
    .venv/bin/python -m evals.run --suite gates            # publish_gate + security (~1s)
    .venv/bin/python -m evals.run --suite all              # gates + accuracy + sam
    .venv/bin/python -m evals.run --suite publish security
    .venv/bin/python -m evals.run --suite sam --slugs todi-ashwini-bhide malkauns-prabha-atre
    .venv/bin/python -m evals.run --json-out .local/eval_results.json

Exit code is non-zero if any hard gate (`publish_gate`, `security`) fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .accuracy import run_accuracy_eval
from .bleed_eval import run_bleed_eval
from .config import HOLDOUT_SLUGS, ROOT
from .infra_canary import run_infra_canary
from .player_e2e import run_player_e2e
from .publish_gate import run_publish_gate
from .sam_eval import run_sam_eval
from .wah_security import run_security_eval

SUITE_ALIASES = {
    "gates": ["publish", "security", "ui"],
    "default": ["publish", "security", "ui", "accuracy"],
    "all": ["publish", "security", "ui", "infra", "accuracy", "bleed", "sam"],
}


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def _print_summary(report: dict) -> None:
    print(f"\n=== Hindustani Notations Eval Scoreboard ({report['timestamp']}) ===")
    print(f"Holdout recordings ({len(HOLDOUT_SLUGS)}): {', '.join(HOLDOUT_SLUGS)}")

    suites = report["suites"]

    if "publish" in suites:
        pg = suites["publish"]
        bs = pg["build_scan"]
        mark = "PASS" if pg["pass"] else "FAIL"
        print(f"\n[GATE] publish_gate: {mark}")
        print(
            f"  published={len(pg['published_slugs'])} tracks · schema={pg['tracks_passed']}/{pg['tracks_checked']} pass · "
            f"leaks={len(bs.get('leaks', []))} · bundle={bs.get('total_raw_mb')} MB raw / {bs.get('total_gzip_mb')} MB gzip"
        )
        for slug, sz in (bs.get("payloads") or {}).items():
            print(f"    payload {slug:28s} {sz['raw_kb']:7.1f} KB raw · {sz['gzip_kb']:6.1f} KB gzip")
        for err in pg.get("meta_errors", []) + bs.get("errors", []):
            print(f"    ! {err}")
        for leak in bs.get("leaks", [])[:10]:
            print(f"    ! leak [{leak['pattern']}] in {leak['file']}: {leak['match']}")
        for ft in pg.get("failed_tracks", []):
            print(f"    ! track {ft['slug']}: {'; '.join(ft['errors'])}")

    if "security" in suites:
        sec = suites["security"]
        wah = sec["wah_api"]
        srv = sec["local_serve"]
        hdr = sec["vercel_headers"]
        mark = "PASS" if sec["pass"] else "FAIL"
        print(f"\n[GATE] security: {mark}")
        print(
            f"  wah_api={wah['passed']}/{wah['total']} pass · "
            f"local_serve_traversal={'PASS' if srv['pass'] else 'FAIL'} · "
            f"vercel_headers={'PASS' if hdr['pass'] else 'FAIL'}"
        )
        for c in wah.get("checks", []):
            if not c["pass"]:
                print(f"    ! wah_api/{c['name']}: {c.get('error')}")
        for c in srv.get("checks", []):
            if not c["pass"]:
                print(f"    ! {c['name']}: got {c.get('got')}")
        for m in hdr.get("missing", []):
            print(f"    ! deploy/vercel.json missing required header: {m}")

    if "ui" in suites:
        ui = suites["ui"]
        mark = "PASS" if ui["pass"] else "FAIL"
        print(f"\n[GATE] ui (Playwright player + /basics): {mark}")
        print(f"  checks={ui['passed']}/{ui['total']} pass")
        for c in ui.get("checks", []):
            if not c["pass"]:
                print(f"    ! ui/{c['name']}: {c.get('error')}")

    if "infra" in suites:
        inf = suites["infra"]
        mark = "PASS" if inf["pass"] else "FAIL"
        streams = inf.get("archive_streams") or []
        live = inf.get("live_site") or {}
        st_ok = sum(1 for s in streams if s["pass"])
        lv_checks = live.get("checks") or []
        lv_ok = sum(1 for c in lv_checks if c["pass"])
        print(f"\n[GATE] infra (Archive.org Range-206 + live site): {mark}")
        print(f"  archive_streams={st_ok}/{len(streams)} pass · live_site={lv_ok}/{len(lv_checks)} pass")
        for s in streams:
            tag = "✓" if s["pass"] else "✗"
            print(f"    {tag} archive/{s['slug']:28s} status={s.get('status')} ttfb={s.get('ttfb_ms')}ms")
            if not s["pass"]:
                print(f"      ! {s.get('error')}")
        for c in lv_checks:
            if not c["pass"]:
                print(f"    ! live/{c['name']}: {c.get('error')}")

    if "accuracy" in suites:
        acc = suites["accuracy"]
        print("\n[SCORE] accuracy (current vs zero-corrections ablation)")
        for split in ("dev", "holdout", "all"):
            cur = acc["splits"][split]["current"]
            zc = acc["splits"][split]["zero_corrections"]
            line = (
                f"  {split:7s} (n={cur['recordings']:2d}) | "
                f"current: fb={cur['feedback_pass']}/{cur['feedback_judged']} ({_pct(cur['feedback_rate'])}) "
                f"sargam={cur['sargam_agree']}/{cur['sargam_matched']} ({_pct(cur['sargam_rate'])}) "
                f"fid={cur['fidelity_med_cents_mean']}¢ (≤25¢ {_pct(cur['fidelity_within_25c_mean'])}) "
                f"max_drift={cur['sa_drift_residual_max_cents']}¢"
            )
            print(line)
            if zc:
                print(
                    f"          {'':6s} | "
                    f"zero-cr: fb={zc['feedback_pass']}/{zc['feedback_judged']} ({_pct(zc['feedback_rate'])}) "
                    f"sargam={zc['sargam_agree']}/{zc['sargam_matched']} ({_pct(zc['sargam_rate'])}) "
                    f"fid={zc['fidelity_med_cents_mean']}¢ (≤25¢ {_pct(zc['fidelity_within_25c_mean'])}) "
                    f"max_drift={zc['sa_drift_residual_max_cents']}¢"
                )

    if "bleed" in suites:
        bl = suites["bleed"]
        print("\n[SCORE] bleed (no_voice rejection + soft-singing recall guardrails)")
        for split in ("dev", "holdout", "all"):
            s = bl["splits"][split]
            if not s["recordings"]:
                continue
            gmark = "PASS" if s["guardrails_pass"] else "FAIL"
            print(
                f"  {split:7s} (n={s['recordings']:2d}) | "
                f"nv_span_pass={s['nv_spans_pass']}/{s['nv_spans']} ({_pct(s['nv_span_pass_rate'])}) · "
                f"nv_frame_rej={_pct(s['nv_frame_rejection'])} | "
                f"recall: all={_pct(s['overall_recall'])} soft={_pct(s['soft_recall'])} conf={_pct(s['confirmed_recall'])} [{gmark}]"
            )

    if "sam" in suites:
        sam = suites["sam"]
        print(f"\n[SCORE] sam (seeds={sam['seeds_per_section']}/section, refine={sam['refine']})")
        for split in ("dev", "holdout", "all"):
            s = sam["splits"][split]
            if not s["recordings"]:
                continue
            print(
                f"  {split:7s} (n={s['recordings']:2d}, gt={s['eval_gt']:4d}) | "
                f"F1@100ms={_pct(s['f1_100ms'])} (P={_pct(s['precision_100ms'])}, R={_pct(s['recall_100ms'])}) · "
                f"onset@30ms={_pct(s['onset_rate_30ms'])} · "
                f"med={s['median_err_ms']}ms · p95={s['p95_err_ms']}ms"
            )

    overall = "PASS" if report["gates_passed"] else "FAIL"
    print(f"\nOverall hard gates: {overall} ({report['duration_s']}s)\n")


def run_evals(
    suites: list[str],
    *,
    slugs: list[str] | None = None,
    seeds_per_section: int = 2,
    no_refine: bool = False,
    no_zero_corr: bool = False,
    write_probe: bool = False,
) -> dict:
    expanded: list[str] = []
    for s in suites:
        for item in SUITE_ALIASES.get(s, [s]):
            if item not in expanded:
                expanded.append(item)

    t0 = time.monotonic()
    results: dict[str, dict] = {}
    if "publish" in expanded:
        results["publish"] = run_publish_gate(ROOT)
    if "security" in expanded:
        results["security"] = run_security_eval()
    if "ui" in expanded:
        results["ui"] = run_player_e2e(ROOT)
    if "infra" in expanded:
        results["infra"] = run_infra_canary(ROOT, write_probe=write_probe)
    if "accuracy" in expanded:
        results["accuracy"] = run_accuracy_eval(slugs=slugs, include_zero_corr=not no_zero_corr)
    if "bleed" in expanded:
        results["bleed"] = run_bleed_eval(slugs=slugs)
    if "sam" in expanded:
        results["sam"] = run_sam_eval(
            slugs=slugs,
            seeds_per_section=seeds_per_section,
            refine=not no_refine,
        )

    gates_passed = all(r["pass"] for r in results.values() if r.get("gate"))
    return {
        "schema": "hindustani-notations.eval.v1",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": round(time.monotonic() - t0, 2),
        "holdout_slugs": list(HOLDOUT_SLUGS),
        "gates_passed": gates_passed,
        "suites": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Hindustani Notations eval suites.")
    ap.add_argument(
        "--suite",
        nargs="+",
        default=["default"],
        choices=["default", "gates", "all", "publish", "security", "ui", "infra", "accuracy", "bleed", "sam"],
        help="Suites to run (default: publish + security + ui + accuracy)",
    )
    ap.add_argument("--slugs", nargs="*", default=None, help="Limit accuracy/sam evals to specific slugs")
    ap.add_argument("--seeds", type=int, default=2, help="Seed Sams per section for sam eval (default: 2)")
    ap.add_argument("--no-refine", action="store_true", help="Skip refine_sam in sam eval")
    ap.add_argument("--no-zero-corr", action="store_true", help="Skip zero-corrections ablation in accuracy eval")
    ap.add_argument("--write-probe", action="store_true", help="Include POST+DELETE Wah! probe in infra canary")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full JSON scoreboard to this path")
    ap.add_argument("--quiet", action="store_true", help="Suppress human-readable summary")
    args = ap.parse_args(argv)

    report = run_evals(
        args.suite,
        slugs=args.slugs,
        seeds_per_section=args.seeds,
        no_refine=args.no_refine,
        no_zero_corr=args.no_zero_corr,
        write_probe=args.write_probe,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if not args.quiet:
        _print_summary(report)
    return 0 if report["gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
