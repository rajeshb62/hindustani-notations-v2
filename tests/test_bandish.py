"""Data-invariant and publish-gate tests for curated data/*/bandish.json files."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evals.publish_gate import validate_track

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class TestCatalogBandishInvariants(unittest.TestCase):
    def test_all_catalog_bandish_files_have_valid_curated_schema(self):
        files = sorted(DATA_DIR.glob("*/bandish.json"))
        self.assertGreaterEqual(len(files), 12)
        for bp in files:
            obj = json.loads(bp.read_text())
            self.assertIsInstance(obj.get("sections"), list, str(bp))
            prev_sec_end = -1.0
            for si, sec in enumerate(obj["sections"]):
                start = float(sec["start"])
                end = float(sec["end"])
                self.assertLess(start, end, f"{bp.parent.name}[{si}]")
                self.assertGreaterEqual(start, prev_sec_end - 1.0, f"{bp.parent.name}[{si}]")
                prev_sec_end = end

                # MMS_FA alignment artifacts should not be present in curated bandish.json
                self.assertNotIn("line_occurrences", sec, f"{bp.parent.name}[{si}]")
                self.assertNotIn("occurrences", sec, f"{bp.parent.name}[{si}]")
                self.assertNotIn("stats", sec, f"{bp.parent.name}[{si}]")

                ant_start = sec.get("antara_start")
                ant_end = sec.get("antara_end")
                if ant_start is not None:
                    self.assertTrue(sec.get("antara"), f"{bp.parent.name}[{si}] antara_start without antara")
                    if ant_end is not None:
                        self.assertLess(float(ant_start), float(ant_end), f"{bp.parent.name}[{si}]")

                a_lines = sec.get("antara") or []
                for ri, ar in enumerate(sec.get("antara_ranges") or []):
                    self.assertIsInstance(ar, list, f"{bp.parent.name}[{si}].antara_ranges[{ri}]")
                    self.assertGreaterEqual(len(ar), 2)
                    self.assertLess(float(ar[0]), float(ar[1]), f"{bp.parent.name}[{si}].antara_ranges[{ri}]")
                    if len(ar) >= 3:
                        self.assertIsInstance(ar[2], int)
                        self.assertGreaterEqual(ar[2], 0)
                        self.assertLess(ar[2], len(a_lines))

    def test_ear_verified_bandish_upgrades_present(self):
        abhogi = json.loads((DATA_DIR / "abhogi-ajoy-chakraborty" / "bandish.json").read_text())
        self.assertEqual(abhogi["sections"][0]["start"], 109)
        self.assertEqual(abhogi["sections"][0]["end"], 2280)
        self.assertEqual(abhogi["sections"][0]["antara_start"], 1435.0)
        self.assertEqual(abhogi["sections"][0]["antara_end"], 1780.0)
        self.assertEqual(abhogi["sections"][0]["antara_sam_word"], "sudhe")
        self.assertEqual(abhogi["sections"][1]["mukhda"], "Pinaakdhar Shankar")
        self.assertGreaterEqual(len(abhogi["sections"][1]["antara"]), 2)

        marwa = json.loads((DATA_DIR / "marwa-maya-motagaonkar" / "bandish.json").read_text())
        self.assertEqual(len(marwa["sections"][0]["sthayi"]), 2)
        self.assertEqual(len(marwa["sections"][0]["antara"]), 2)
        self.assertEqual(marwa["sections"][0]["antara_start"], 1667.0)
        self.assertEqual(marwa["sections"][0]["antara_end"], 2099.0)
        self.assertEqual(marwa["sections"][0]["antara_sam_word"], "kripaa")
        self.assertEqual(marwa["sections"][1]["mukhda"], "Ghar naahe aaye balmaa")
        self.assertEqual(marwa["sections"][1]["sam_word"], "aaye")

        malkauns = json.loads((DATA_DIR / "malkauns-prabha-atre" / "bandish.json").read_text())
        self.assertEqual(malkauns["sections"][0]["antara_start"], 205.0)
        self.assertEqual(malkauns["sections"][0]["antara_end"], 229.0)
        self.assertEqual(malkauns["sections"][1]["antara_start"], 1137.0)
        self.assertEqual(malkauns["sections"][1]["antara_end"], 1506.0)
        self.assertEqual(len(malkauns["sections"][1]["antara"]), 4)
        self.assertEqual(len(malkauns["sections"][1]["antara_ranges"]), 2)

        todi_ab = json.loads((DATA_DIR / "todi-ashwini-bhide" / "bandish.json").read_text())
        self.assertEqual(todi_ab["sections"][0]["antara_start"], 285.0)
        self.assertEqual(todi_ab["sections"][0]["antara_end"], 353.0)
        self.assertEqual(todi_ab["sections"][1]["antara_start"], 1558.0)
        self.assertEqual(todi_ab["sections"][1]["antara_end"], 1600.0)
        self.assertIn("mabood", todi_ab["sections"][1]["antara"][0]["text"].lower())

        yaman = json.loads((DATA_DIR / "yaman-madhav-umdekar" / "bandish.json").read_text())
        self.assertEqual(yaman["sections"][0]["antara_end"], 1048.0)
        self.assertEqual(yaman["sections"][0]["antara_sam_word"], "sakhi")
        self.assertEqual(len(yaman["sections"][1]["sthayi"]), 2)
        self.assertEqual(yaman["sections"][1]["antara_end"], 1702.0)

        desh = json.loads((DATA_DIR / "desh-kalyan-chattopadhyay" / "bandish.json").read_text())
        self.assertEqual(len(desh["sections"][0]["sthayi"]), 2)
        self.assertEqual(len(desh["sections"][0]["antara"]), 2)
        self.assertEqual(desh["sections"][0]["antara_end"], 1028.0)
        self.assertIn("nanhi", desh["sections"][1]["sthayi"][1]["text"].lower())
        self.assertIn("pavan chalat", desh["sections"][1]["antara"][0]["text"].lower())
        self.assertEqual(desh["sections"][1]["antara_start"], 2009.0)
        self.assertEqual(desh["sections"][1]["antara_end"], 2111.0)

        sk = json.loads((DATA_DIR / "shuddh-kalyan-amit-mukherjee" / "bandish.json").read_text())
        self.assertEqual(sk["sections"][0]["start"], 40)
        self.assertEqual(sk["sections"][1]["antara_end"], 2410.0)
        self.assertEqual(sk["sections"][2]["start"], 2772)

        jasraj_a = json.loads((DATA_DIR / "pt-jasraj-side-a" / "bandish.json").read_text())
        self.assertEqual(len(jasraj_a["sections"]), 4)
        self.assertEqual(len(jasraj_a["sections"][0]["antara"]), 4)
        self.assertEqual(jasraj_a["sections"][1]["mukhda"], "Suhaani rut gamaayi")
        self.assertEqual(jasraj_a["sections"][1]["antara_start"], 1518.0)
        self.assertEqual(jasraj_a["sections"][1]["antara_end"], 1832.0)
        self.assertEqual(jasraj_a["sections"][2]["mukhda"], "E ri naina lage ri")
        self.assertEqual(jasraj_a["sections"][3]["mukhda"], "Aanat dharat maani")

        jasraj_b = json.loads((DATA_DIR / "pt-jasraj-side-b" / "bandish.json").read_text())
        self.assertEqual(jasraj_b["sections"][0]["antara_start"], 145.0)
        self.assertEqual(jasraj_b["sections"][1]["spot_bol"], "baras ughar gayo")
        self.assertIn("laal manaavat", jasraj_b["sections"][1]["antara"][0]["text"].lower())
        self.assertEqual(jasraj_b["sections"][2]["antara_start"], 1883.0)
        self.assertEqual(jasraj_b["sections"][2]["antara_end"], 2491.0)
        self.assertGreaterEqual(len(jasraj_b["sections"][2]["antara"]), 2)

        iccr = json.loads((DATA_DIR / "iccr-1854-side-b" / "bandish.json").read_text())
        self.assertEqual(iccr["sections"][0]["antara_start"], 111.0)
        self.assertEqual(iccr["sections"][0]["antara_end"], 302.0)
        self.assertIn("phoolan ke harwaa", iccr["sections"][1]["sthayi"][1]["text"].lower())
        self.assertIn("yaason mohe", iccr["sections"][2]["sthayi"][1]["text"].lower())

        ghulam = json.loads((DATA_DIR / "todi-ghulam-ali" / "bandish.json").read_text())
        self.assertIn("dilband nabi", ghulam["sections"][0]["antara"][0]["text"].lower())
        self.assertEqual(ghulam["sections"][0]["antara_end"], 297.0)
        self.assertEqual(ghulam["sections"][1]["antara_start"], 1507.0)
        self.assertEqual(ghulam["sections"][1]["antara_end"], 1528.0)

        paluskar = json.loads((DATA_DIR / "todi-paluskar-side-a" / "bandish.json").read_text())
        self.assertIsNone(paluskar["sections"][0]["antara_start"])
        self.assertIsNone(paluskar["sections"][1]["antara_start"])
        self.assertIn("sapta suran", paluskar["sections"][1]["antara"][0]["text"].lower())

    def test_publish_gate_catches_invalid_antara_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "bad-bandish"
            d.mkdir()
            (d / "performance.json").write_text(
                json.dumps({"title": "T", "audio": "a.mp3", "sa_hz": 200.0, "stats": {}, "notes": []})
            )
            (d / "bandish.json").write_text(
                json.dumps(
                    {
                        "sections": [
                            {
                                "start": 0,
                                "end": 100,
                                "mukhda": "A",
                                "sthayi": [{"text": "A"}],
                                "antara": [{"text": "B"}],
                                "antara_ranges": [
                                    [50.0, 40.0, 0],
                                    [60.0, 70.0, 3],
                                ],
                            }
                        ]
                    }
                )
            )
            res = validate_track("bad-bandish", data_dir=root)
            self.assertFalse(res["pass"])
            self.assertTrue(any("antara_ranges[0] invalid range" in e for e in res["errors"]))
            self.assertTrue(any("antara_ranges[1] invalid line_idx" in e for e in res["errors"]))


if __name__ == "__main__":
    unittest.main()
