"""Data-invariant, publish-gate, and player drawBandish tests for curated bandish.json."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from evals.publish_gate import validate_track

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
PLAYER_HTML = REPO_ROOT / "player" / "index.html"
VOCAL_LYRIC_PHASES = {"bandish", "tarana", "bol_alap", "bol_taan", "bol_bant"}


class TestCatalogBandishInvariants(unittest.TestCase):
    def test_all_catalog_bandish_files_have_valid_curated_schema(self):
        files = sorted(DATA_DIR.glob("*/bandish.json"))
        self.assertGreaterEqual(len(files), 12)
        for bp in files:
            slug = bp.parent.name
            obj = json.loads(bp.read_text())
            self.assertIsInstance(obj.get("sections"), list, slug)

            expr = json.loads((bp.parent / "expression.json").read_text())
            phases = expr.get("phases") or []
            bandish_phases = [p for p in phases if p.get("type") in ("bandish", "tarana")]
            lyric_phases = [p for p in phases if p.get("type") in VOCAL_LYRIC_PHASES]

            prev_sec_end = -1.0
            for si, sec in enumerate(obj["sections"]):
                tag = f"{slug}[{si}]"
                start = float(sec["start"])
                end = float(sec["end"])
                self.assertLess(start, end, tag)
                self.assertGreaterEqual(start, prev_sec_end - 1.0, tag)
                prev_sec_end = end

                # MMS_FA alignment artifacts must not be present in curated bandish.json
                self.assertNotIn("line_occurrences", sec, tag)
                self.assertNotIn("occurrences", sec, tag)
                self.assertNotIn("stats", sec, tag)

                # Sam words appear case-insensitively in their lines
                mukhda = (sec.get("mukhda") or "").strip()
                sw = (sec.get("sam_word") or "").strip()
                if sw:
                    self.assertIn(sw.lower(), mukhda.lower(), f"{tag}.sam_word")

                a_lines = sec.get("antara") or []
                asw = (sec.get("antara_sam_word") or "").strip()
                if asw:
                    self.assertTrue(a_lines, f"{tag}.antara_sam_word without antara")
                    self.assertIn(asw.lower(), (a_lines[0].get("text") or "").lower(), f"{tag}.antara_sam_word")

                for grp in ("sthayi", "antara"):
                    for li, line in enumerate(sec.get(grp) or []):
                        lsw = (line.get("sam_word") or "").strip()
                        if lsw:
                            self.assertIn(lsw.lower(), (line.get("text") or "").lower(), f"{tag}.{grp}[{li}].sam_word")

                # Antara bounds and ranges invariants
                ant_start = sec.get("antara_start")
                ant_end = sec.get("antara_end")
                if ant_start is not None:
                    self.assertTrue(a_lines, f"{tag} antara_start without antara")
                    self.assertGreaterEqual(float(ant_start), start - 1.5, tag)
                    self.assertLessEqual(float(ant_start), end + 1.5, tag)
                    if ant_end is not None:
                        self.assertLess(float(ant_start), float(ant_end), tag)
                        self.assertLessEqual(float(ant_end), end + 1.5, tag)

                ranges = sec.get("antara_ranges") or []
                prev_r1 = None
                for ri, ar in enumerate(ranges):
                    rtag = f"{tag}.antara_ranges[{ri}]"
                    self.assertIsInstance(ar, list, rtag)
                    self.assertGreaterEqual(len(ar), 2, rtag)
                    r0, r1 = float(ar[0]), float(ar[1])
                    self.assertLess(r0, r1, rtag)
                    self.assertGreaterEqual(r0, start - 1.5, rtag)
                    self.assertLessEqual(r1, end + 1.5, rtag)
                    if prev_r1 is not None:
                        self.assertGreaterEqual(r0, prev_r1 - 1e-3, f"{rtag} overlaps previous range")
                    prev_r1 = r1
                    if len(ar) >= 3:
                        self.assertIsInstance(ar[2], int, rtag)
                        self.assertNotIsInstance(ar[2], bool, rtag)
                        self.assertGreaterEqual(ar[2], 0, rtag)
                        self.assertLess(ar[2], len(a_lines), rtag)

                if ranges:
                    if ant_start is not None:
                        self.assertAlmostEqual(float(ant_start), float(ranges[0][0]), delta=1.0, msg=tag)
                    if ant_end is not None:
                        self.assertAlmostEqual(float(ant_end), float(ranges[-1][1]), delta=1.0, msg=tag)

                # Every antara window must overlap a lyrical vocal phase, and every section
                # with antara must overlap at least one bandish/tarana phase.
                wins = (
                    [(float(r[0]), float(r[1])) for r in ranges]
                    if ranges
                    else (
                        [(float(ant_start), float(ant_end) if ant_end is not None else end)]
                        if ant_start is not None
                        else []
                    )
                )
                if wins:
                    self.assertTrue(
                        any(
                            p["start"] <= w1 and p["end"] >= w0
                            for (w0, w1) in wins
                            for p in bandish_phases
                        ),
                        f"{tag} antara windows overlap no bandish/tarana phase",
                    )
                    for wi, (w0, w1) in enumerate(wins):
                        self.assertTrue(
                            any(p["start"] <= w1 and p["end"] >= w0 for p in lyric_phases),
                            f"{tag} antara window[{wi}] ({w0}-{w1}) overlaps no lyrical phase",
                        )

    def test_all_catalog_tracks_pass_publish_gate_cleanly(self):
        for bp in sorted(DATA_DIR.glob("*/bandish.json")):
            slug = bp.parent.name
            res = validate_track(slug)
            self.assertTrue(res["pass"], f"{slug}: {res['errors']}")
            self.assertEqual(res["warnings"], [], f"{slug}: {res['warnings']}")

    def test_structural_review_fixes_present(self):
        # Abhogi splits vilambit (109-1795) and madhya (1830-2280) to match taal.json
        abhogi = json.loads((DATA_DIR / "abhogi-ajoy-chakraborty" / "bandish.json").read_text())
        self.assertEqual(len(abhogi["sections"]), 3)
        self.assertEqual(abhogi["sections"][0]["laya"], "vilambit")
        self.assertEqual(abhogi["sections"][1]["laya"], "madhya")
        self.assertEqual(abhogi["sections"][2]["mukhda"], "Pinaakdhar Shankar")

        # Paluskar drut bandish has curated antara_ranges matching its 5 antara phases
        paluskar = json.loads((DATA_DIR / "todi-paluskar-side-a" / "bandish.json").read_text())
        self.assertEqual(len(paluskar["sections"][1]["antara_ranges"]), 5)
        self.assertIn("sapta suran", paluskar["sections"][1]["antara"][0]["text"].lower())


class TestPublishGateBandishValidation(unittest.TestCase):
    def _write_min_track(self, root: Path, slug: str, bandish: dict, expr: dict | None = None) -> None:
        d = root / slug
        d.mkdir()
        (d / "performance.json").write_text(
            json.dumps(
                {
                    "title": "T",
                    "audio": "a.mp3",
                    "sa_hz": 200.0,
                    "stats": {},
                    "notes": [{"t": 1.0, "dur": 0.5, "hz": 200.0, "swara": "S"}],
                }
            )
        )
        (d / "bandish.json").write_text(json.dumps(bandish))
        if expr is not None:
            (d / "expression.json").write_text(json.dumps(expr))

    def test_publish_gate_catches_malformed_and_null_ranges_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_min_track(
                root,
                "bad-ranges",
                {
                    "sections": [
                        {
                            "start": 10,
                            "end": 100,
                            "mukhda": "Alpha Beta",
                            "sam_word": "MissingWord",
                            "antara_sam_word": "NoSuchWord",
                            "sthayi": [{"text": "Alpha Beta", "sam_word": "Nope"}],
                            "antara": [{"text": "Gamma Delta", "sam_word": "Nada"}],
                            "antara_start": "20",
                            "antara_end": 150,
                            "antara_ranges": [
                                [None, 40, 0],
                                [50.0, 50.0, 0],
                                [60.0, 55.0, 0],
                                [20.0, 35.0, 0],
                                [30.0, 45.0, 0],
                                [95.0, 110.0, 3],
                            ],
                        }
                    ]
                },
            )
            res = validate_track("bad-ranges", data_dir=root)
            self.assertFalse(res["pass"])
            joined = "\n".join(res["errors"])
            self.assertIn("antara_ranges[0] invalid range", joined)
            self.assertIn("antara_ranges[1] invalid range", joined)
            self.assertIn("antara_ranges[2] invalid range", joined)
            self.assertIn("antara_ranges[4] overlaps or out of order", joined)
            self.assertIn("antara_ranges[5] outside section", joined)
            self.assertIn("antara_ranges[5] invalid line_idx", joined)
            self.assertIn("antara_start non-numeric", joined)
            self.assertIn("antara_end outside section", joined)
            self.assertIn("sam_word 'MissingWord' not in mukhda", joined)
            self.assertIn("antara_sam_word 'NoSuchWord' not in antara[0]", joined)
            self.assertIn("sthayi[0].sam_word 'Nope' not in text", joined)
            self.assertIn("antara[0].sam_word 'Nada' not in text", joined)

    def test_publish_gate_catches_reversed_antara_bounds_and_empty_antara(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_min_track(
                root,
                "bad-bounds",
                {
                    "sections": [
                        {
                            "start": 0,
                            "end": 100,
                            "mukhda": "A",
                            "sthayi": [{"text": "A"}],
                            "antara": [],
                            "antara_start": 80,
                            "antara_end": 50,
                            "antara_ranges": [[50, 80, 0]],
                            "occurrences": [{"start": 10, "end": 12}],
                            "line_occurrences": [],
                            "stats": {},
                        }
                    ]
                },
            )
            res = validate_track("bad-bounds", data_dir=root)
            self.assertFalse(res["pass"])
            joined = "\n".join(res["errors"])
            self.assertIn("antara bounds without antara lines", joined)
            self.assertIn("antara_start >= antara_end", joined)
            self.assertIn("antara_ranges without antara lines", joined)
            self.assertIn("contains deprecated key 'occurrences'", joined)
            self.assertIn("contains deprecated key 'line_occurrences'", joined)
            self.assertIn("contains deprecated key 'stats'", joined)

    def test_publish_gate_warns_when_bandish_has_no_expression_bandish_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_min_track(
                root,
                "no-bandish-phases",
                {
                    "sections": [
                        {
                            "start": 0,
                            "end": 100,
                            "mukhda": "A",
                            "sthayi": [{"text": "A"}],
                            "antara": [],
                        }
                    ]
                },
                expr={"phases": [{"start": 0, "end": 100, "type": "alap"}]},
            )
            res = validate_track("no-bandish-phases", data_dir=root)
            self.assertTrue(res["pass"], res["errors"])
            self.assertTrue(any("no bandish/tarana phases" in w for w in res["warnings"]))


@unittest.skipUnless(shutil.which("node"), "node is required to test player drawBandish logic")
class TestPlayerDrawBandish(unittest.TestCase):
    def test_draw_bandish_behavior_against_real_catalog_data(self):
        html = PLAYER_HTML.read_text(encoding="utf-8")
        # Extract the exact JS functions from player/index.html so tests verify production code.
        start_marker = "function findActiveSamNear(t){"
        end_marker = "function drawExpressionPhase(t){"
        i0 = html.index(start_marker)
        i1 = html.index(end_marker)
        bandish_js = html[i0:i1]

        harness = f"""
const fs = require('fs');
const path = require('path');
const assert = require('assert');

class FakeClassList {{
  constructor() {{ this.set = new Set(); }}
  add(...cs) {{ cs.forEach(c => this.set.add(c)); }}
  remove(...cs) {{ cs.forEach(c => this.set.delete(c)); }}
  toggle(c, force) {{
    if (force === undefined) {{ if (this.set.has(c)) this.set.delete(c); else this.set.add(c); }}
    else if (force) this.set.add(c); else this.set.delete(c);
  }}
  contains(c) {{ return this.set.has(c); }}
}}

class FakeNode {{
  constructor(tag, text) {{
    this.tag = tag;
    this.className = '';
    this.classList = new FakeClassList();
    this.children = [];
    this._text = text || '';
  }}
  set textContent(v) {{ this._text = v; this.children = []; }}
  get textContent() {{ return this.children.length ? this.children.map(c => c.textContent).join('') : this._text; }}
  appendChild(c) {{ this.children.push(c); return c; }}
}}

const document = {{
  createElement: (tag) => new FakeNode(tag, ''),
  createTextNode: (t) => new FakeNode('#text', t),
}};

let el = new FakeNode('div', '');
let lastSahitya = null;
let bandishSections = [];
let bandishRenderedKey = '';
let exprData = null;
let samList = [];

function $(id) {{ return id === 'bandish-line' ? el : null; }}
function samTimes() {{ return samList; }}
function renderSahitya(sec, part) {{ lastSahitya = {{ sec, part }}; }}

{bandish_js}

const DATA = {json.dumps(str(DATA_DIR))};
function loadTrack(slug) {{
  const d = path.join(DATA, slug);
  bandishSections = JSON.parse(fs.readFileSync(path.join(d, 'bandish.json'), 'utf8')).sections;
  exprData = JSON.parse(fs.readFileSync(path.join(d, 'expression.json'), 'utf8'));
  const samObj = JSON.parse(fs.readFileSync(path.join(d, 'sam.json'), 'utf8'));
  samList = (samObj.sams || samObj).map(s => s.t);
  bandishRenderedKey = '';
  el = new FakeNode('div', '');
}}

function snap(t) {{
  drawBandish(t);
  const samSpan = el.children.find(c => c.className === 'sam-w');
  return {{
    text: el.textContent,
    present: el.classList.contains('present'),
    active: el.classList.contains('active'),
    samHit: el.classList.contains('sam-hit'),
    noSamW: el.classList.contains('no-sam-w'),
    samWord: samSpan ? samSpan.textContent : null,
    part: lastSahitya ? lastSahitya.part : null,
    secLaya: lastSahitya && lastSahitya.sec ? lastSahitya.sec.laya : null,
  }};
}}

// B1: Sthayi sung inside old antara span must show Sthayi, not Antara
loadTrack('pt-jasraj-side-b');
assert.ok(snap(700.0).text.includes('Baras ughar gayo'), 'jasraj-b 700 should be Sthayi');
assert.strictEqual(snap(705.0).part, 'sthayi');

loadTrack('iccr-1854-side-b');
assert.ok(snap(135.0).text.includes('Nind na aave'), 'iccr 135 should be Sthayi');

// B1 + N1 + N2: Jasraj A multi-line antara switching, no 373.2 flicker, exact switch at 2103.5
loadTrack('pt-jasraj-side-a');
assert.ok(snap(360.0).text.includes('Brij banwaari'), 'jasraj-a 360 Sthayi return');
assert.ok(snap(373.2).text.includes('Brij banwaari'), 'jasraj-a 373.2 continuous Sthayi');
assert.ok(snap(465.0).text.includes('Huyi baawan'), 'jasraj-a 465 line 3');
assert.ok(snap(815.0).text.includes('Aiso dheeth anaari'), 'jasraj-a 815 line 1');
assert.ok(snap(835.0).text.includes('Brij banwaari'), 'jasraj-a 835 Sthayi tail');
assert.ok(snap(995.0).text.includes('Huyi baawan'), 'jasraj-a 995 line 3');
assert.ok(snap(2103.5).text.includes('Aanat dharat maani'), 'N2: jasraj-a 2103.5 switches immediately to Sec 3');
assert.ok(snap(2600.0).text.includes('Dheeraj priya'), 'jasraj-a 2600 line 2');

// B1: Other tracks with multi-line antara switches
loadTrack('marwa-maya-motagaonkar');
assert.strictEqual(snap(1700.0).samWord, 'kripaa');
assert.ok(snap(2060.0).text.includes('Karataa naiyyaa'));
assert.strictEqual(snap(2060.0).noSamW, true);

loadTrack('todi-ashwini-bhide');
assert.ok(snap(335.0).text.includes('Tu kareem raheem'));

loadTrack('abhogi-ajoy-chakraborty');
assert.strictEqual(snap(1500.0).samWord, 'sudhe');
assert.ok(snap(1765.0).text.includes('Ab kaun upaaye'));
assert.strictEqual(snap(1900.0).secLaya, 'madhya');

loadTrack('malkauns-prabha-atre');
assert.ok(snap(1502.0).text.includes('dhyaan lagyo hai tero naam'));

// B2: Sam glow persists for full 1.05s past phase end (Ghulam Ali Sam 937.68, phase ends ~937.82)
loadTrack('todi-ghulam-ali');
const gAtSam = snap(937.70);
assert.strictEqual(gAtSam.samHit, true, 'Ghulam Ali 937.70 sam-hit');
assert.strictEqual(gAtSam.active, true, 'Ghulam Ali 937.70 active');
const gAfterEnd = snap(938.50);
assert.strictEqual(gAfterEnd.samHit, true, 'B2: Ghulam Ali 938.50 still glowing past phase end');
assert.strictEqual(gAfterEnd.active, true, 'B2: Ghulam Ali 938.50 stays active during Sam glow');
const gDone = snap(938.80);
assert.strictEqual(gDone.samHit, false, 'Ghulam Ali 938.80 glow finished after 1.05s');

// B2: Sam within +0.15s past phase end fires (Malkauns 989.47 and 1120.69)
loadTrack('malkauns-prabha-atre');
assert.strictEqual(snap(989.50).samHit, true, 'B2: Malkauns 989.47 glows via 0.15s tolerance');
assert.strictEqual(snap(1120.75).samHit, true, 'B2: Malkauns 1120.69 glows via 0.15s tolerance');

// B3: Missing expression.json / sam.json degrades gracefully (dim, no error)
exprData = null;
samList = [];
const dimSnap = snap(200.0);
assert.strictEqual(dimSnap.present, true);
assert.strictEqual(dimSnap.active, false);
assert.strictEqual(dimSnap.samHit, false);

console.log('ALL_DRAW_BANDISH_ASSERTIONS_PASSED');
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"node drawBandish test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("ALL_DRAW_BANDISH_ASSERTIONS_PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
