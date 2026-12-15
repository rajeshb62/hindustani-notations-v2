"""Unit and data-invariant tests for pipeline/align_bandish.py and data/*/bandish.json."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from evals.publish_gate import validate_track
from pipeline.align_bandish import (
    _discover_antara_start,
    _line_variants,
    _mukhda_line_idx,
    _utterance_windows,
    align_bandish,
    phonetic_words,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class TestBandishHelpers(unittest.TestCase):
    def test_phonetic_words_normalizes_hindustani_digraphs_and_vowels(self):
        self.assertEqual(
            phonetic_words("Pinaakdhar Shankar, Chhedo naa!"),
            ["pinakdar", "sankar", "cedo", "na"],
        )
        self.assertEqual(
            phonetic_words("Ghar naahe aaye balmaa"),
            ["gar", "nahe", "aye", "balma"],
        )
        self.assertEqual(
            phonetic_words("Jataajoot sheesh sohe"),
            ["jatajut", "sis", "sohe"],
        )

    def test_line_variants_and_mukhda_line_idx(self):
        vs = _line_variants("Chahun disi se daamini chamak janaayi, koyal kuhu")
        self.assertIn(["cahun", "disi", "se", "damini", "camak", "janayi", "koyal", "kuhu"], vs)
        self.assertIn(["cahun", "disi", "se", "damini", "camak", "janayi"], vs)
        self.assertIn(["koyal", "kuhu"], vs)
        # 4-word breath sub-phrase from the 6-word first clause
        self.assertIn(["cahun", "disi", "se", "damini"], vs)

        sec = {
            "mukhda": "Maan ghate to kaa ghat jaaye",
            "sthayi": [
                {"text": "Chalo sakhi sautan ke ghar jaiye"},
                {"text": "Maan ghate to kaa ghat jaaye, pi ke darshan paaiye"},
            ],
        }
        self.assertEqual(_mukhda_line_idx(sec), 1)

    def test_utterance_windows_splits_long_utterances_and_clips(self):
        utts = np.array([[2.0, 5.0], [10.0, 30.0], [35.0, 35.4]], dtype=np.float32)
        wins = _utterance_windows(utts, 3.0, 28.0)
        self.assertEqual(wins[0], (3.0, 5.0))
        # Long utterance [10, 28] gets overlapping 7 s windows
        long_wins = [w for w in wins if w[0] >= 10.0]
        self.assertGreaterEqual(len(long_wins), 4)
        self.assertTrue(all(w[1] - w[0] <= 7.01 for w in long_wins))
        # Sub-0.8 s utterance [35.0, 35.4] is outside s_end and too short
        self.assertTrue(all(w[1] <= 28.0 for w in wins))

    def test_discover_antara_start_requires_strong_or_independent_corroboration(self):
        sec = {"antara": [{"text": "Hari ke charan chit laao re"}]}
        # Single weak uncorroborated hit -> None (no weak fallback)
        weak_only = [
            {"start": 60.0, "end": 63.0, "part": "antara", "line_idx": 0, "score": 0.39},
            {"start": 64.5, "end": 67.0, "part": "antara", "line_idx": 0, "score": 0.40},  # <10 s apart, same passage
        ]
        self.assertIsNone(_discover_antara_start(sec, weak_only, 0.0, 600.0))

        # Independent repeat >= 10 s later corroborates weak hit
        corroborated = [
            {"start": 60.0, "end": 63.0, "part": "antara", "line_idx": 0, "score": 0.39},
            {"start": 75.0, "end": 78.0, "part": "antara", "line_idx": 0, "score": 0.39},
        ]
        self.assertEqual(_discover_antara_start(sec, corroborated, 0.0, 600.0), 60.0)

        # Strong standalone hit (>= 0.44) after opening 10%
        line_occs = [
            {"start": 10.0, "end": 12.0, "part": "antara", "line_idx": 0, "score": 0.45},  # too early
            {"start": 60.0, "end": 63.0, "part": "antara", "line_idx": 0, "score": 0.39},  # uncorroborated
            {"start": 205.2, "end": 209.0, "part": "antara", "line_idx": 0, "score": 0.62},
        ]
        self.assertEqual(_discover_antara_start(sec, line_occs, 0.0, 600.0), 205.2)


class TestAlignBandishSynthetic(unittest.TestCase):
    def _build_fixture(self, root: Path, slug: str = "demo") -> Path:
        d = root / slug
        (d / "work").mkdir(parents=True)

        fps = 50.0
        dur = 120.0
        n_frames = int(dur * fps)
        # Base phonetic roll: quiet blank everywhere, distinctive phoneme peak around each true Sam
        lp = np.full((n_frames, 28), -12.0, dtype=np.float16)
        lp[:, 0] = -0.05
        # True mukhda sams at 10, 20, 30, 40 (anchors), 50 (slurred -> rescued), 60 (off-template collision -> rejected),
        # 70 (no_voice -> skipped), 85 (antara utterance)
        mukhda_sams = [10.0, 20.0, 30.0, 40.0, 50.0]
        for t in mukhda_sams:
            i0, i1 = int((t - 2.0) * fps), int((t + 0.5) * fps)
            lp[i0:i1, 5] = -0.2  # consistent character channel for mukhda template
        # Off-template collision at t=60 uses completely different character channel
        lp[int(58.0 * fps) : int(60.5 * fps), 18] = -0.2
        # Antara utterance at [84, 88]
        lp[int(84.0 * fps) : int(88.0 * fps), 12] = -0.2

        utts = np.array(
            [
                [7.5, 11.0],
                [17.5, 21.0],
                [27.5, 31.0],
                [37.5, 41.0],
                [47.5, 51.0],
                [57.5, 61.0],
                [75.0, 79.0],  # inside sargam correction
                [83.5, 88.5],  # antara line
            ],
            dtype=np.float32,
        )
        np.savez_compressed(
            d / "work" / "phonetic_roll.npz",
            wav_mtime=np.float64(0.0),
            wav_size=np.int64(0),
            dur=np.float64(dur),
            fps=np.float64(fps),
            labels=np.array(["-"] + [chr(ord("a") + k) for k in range(26)] + ["'"], dtype="<U4"),
            log_probs=lp,
            vocal_rms=np.full(n_frames, 0.08, dtype=np.float32),
            speech_act=np.full(n_frames, 0.5, dtype=np.float32),
            utterances=utts,
        )

        # Pitch contour (100 Hz runs): identical 0->200->0 cents tune on mukhda sams, +700 cents on collision @ 60
        runs = []
        for t in mukhda_sams:
            arr = np.linspace(0.0, 200.0, 300, dtype=np.float32)
            runs.append([round(t - 2.5, 2), arr.tolist()])
        runs.append([57.5, np.full(300, 700.0, dtype=np.float32).tolist()])
        (d / "performance.json").write_text(json.dumps({"contour": {"step": 0.01, "runs": runs}}))

        sams = [{"t": t} for t in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]]
        (d / "sam.json").write_text(json.dumps({"sams": sams}))
        (d / "corrections.json").write_text(
            json.dumps(
                {
                    "no_voice": [{"start": 69.0, "end": 71.0}],
                    "sargam": [{"start": 74.5, "end": 79.5}],
                }
            )
        )
        (d / "bandish.json").write_text(
            json.dumps(
                {
                    "sections": [
                        {
                            "laya": "madhya",
                            "taal": "teentaal",
                            "start": 0.0,
                            "end": 120.0,
                            "mukhda": "Man samajh baavare",
                            "sam_word": "baavare",
                            "spot_bol": "man samajh bavare",
                            "pre_sam_s": 2.5,
                            "post_sam_s": 1.0,
                            "min_score": 0.28,
                            "sthayi": [{"text": "Man samajh baavare"}],
                            "antara": [{"text": "Hari ke charan chit laao re"}],
                            "antara_start": None,
                        }
                    ]
                }
            )
        )
        return d

    def test_align_bandish_template_reject_rescue_lines_and_auto_antara(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_fixture(root)

            def fake_spot(_roll, t0, t1, words, **_kw):
                mid = 0.5 * (t0 + t1)
                if words == ["man", "samaj", "bavare"]:
                    for anchor_t, sc in [
                        (10.0, 0.55),
                        (20.0, 0.52),
                        (30.0, 0.50),
                        (40.0, 0.48),
                        (50.0, 0.20),  # below min_score (0.25) -> rescued by 2-modality template!
                        (60.0, 0.28),  # passes raw score, but off-template pitch+phon -> rejected!
                    ]:
                        if t0 <= anchor_t <= t1:
                            return {
                                "mean_score": sc,
                                "start": anchor_t - 2.0,
                                "end": anchor_t + 0.3,
                                "words": [{"word": w, "score": sc} for w in words],
                            }
                if words[:3] == ["hari", "ke", "caran"]:
                    # Even if sargam window [75,79] would score high, it must be masked!
                    if 74.0 <= mid <= 80.0:
                        return {
                            "mean_score": 0.60,
                            "start": 75.5,
                            "end": 78.5,
                            "words": [{"word": w, "score": 0.60} for w in words],
                        }
                    if 83.0 <= mid <= 89.0:
                        return {
                            "mean_score": 0.65,
                            "start": 84.0,
                            "end": 88.0,
                            "words": [{"word": w, "score": 0.65} for w in words],
                        }
                return None

            with mock.patch("pipeline.align_bandish.spot_phrase_on_roll", side_effect=fake_spot):
                # Dry-run does not modify disk
                out_dry = align_bandish("demo", data_dir=root, write=False)
                disk_before = json.loads((root / "demo" / "bandish.json").read_text())
                self.assertNotIn("occurrences", disk_before["sections"][0])

                out = align_bandish("demo", data_dir=root, write=True)

            sec = out["sections"][0]
            occ_sams = [o["sam"] for o in sec["occurrences"]]
            # Anchors 10..40 kept, slurred 50 rescued (marked rescued=True), collision 60 rejected, no_voice 70 skipped
            self.assertEqual(occ_sams, [10.0, 20.0, 30.0, 40.0, 50.0])
            self.assertEqual(sec["stats"]["rejected_template"], 1)
            self.assertEqual(sec["stats"]["rescued_template"], 1)
            self.assertTrue(sec["occurrences"][-1].get("rescued"))
            self.assertTrue(all(not o.get("rescued") for o in sec["occurrences"][:-1]))
            self.assertTrue(all(o["start"] <= o["sam"] for o in sec["occurrences"]))

            # Line occurrences include all 5 mukhdas + antara at [83.85, 88.25], NOT sargam [75, 79]
            ant_lines = [x for x in sec["line_occurrences"] if x["part"] == "antara"]
            self.assertEqual(len(ant_lines), 1)
            self.assertAlmostEqual(ant_lines[0]["start"], 83.85, places=1)
            self.assertTrue(all(not (74.5 <= x["start"] <= 79.5) for x in sec["line_occurrences"]))

            # Advisory antara_start stays in stats without mutating curated antara_start
            self.assertIsNone(sec["antara_start"])
            self.assertAlmostEqual(sec["stats"]["antara_start_auto"], 83.8, places=1)
            self.assertEqual(out_dry["sections"][0]["occurrences"], sec["occurrences"])


class TestCatalogBandishInvariants(unittest.TestCase):
    def test_all_catalog_bandish_files_have_valid_sorted_disjoint_alignments(self):
        files = sorted(DATA_DIR.glob("*/bandish.json"))
        self.assertGreaterEqual(len(files), 12)
        for bp in files:
            obj = json.loads(bp.read_text())
            self.assertIsInstance(obj.get("sections"), list, str(bp))
            for si, sec in enumerate(obj["sections"]):
                s_start = float(sec.get("start", 0.0))
                s_end = float(sec.get("end", 1e9))
                pre_s = float(sec.get("pre_sam_s", 3.5))
                post_s = float(sec.get("post_sam_s", 1.2))
                occs = sec.get("occurrences") or []
                prev_sam = -1.0
                for o in occs:
                    self.assertLessEqual(o["start"], o["end"], f"{bp.parent.name}[{si}]")
                    self.assertGreaterEqual(o["sam"], s_start, f"{bp.parent.name}[{si}] sam < start")
                    self.assertLessEqual(o["sam"], s_end, f"{bp.parent.name}[{si}] sam > end")
                    if pre_s >= post_s:
                        self.assertLessEqual(o["start"], o["sam"], f"{bp.parent.name}[{si}] start > sam")
                    self.assertGreater(o["sam"], prev_sam, f"{bp.parent.name}[{si}]")
                    prev_sam = o["sam"]

                loccs = sec.get("line_occurrences") or []
                prev_end = -1.0
                for lo in loccs:
                    self.assertLess(lo["start"], lo["end"], f"{bp.parent.name}[{si}]")
                    self.assertGreaterEqual(lo["start"], prev_end - 1e-3, f"{bp.parent.name}[{si}] overlap")
                    self.assertIn(lo["part"], ("sthayi", "antara"))
                    self.assertIsInstance(lo["line_idx"], int)
                    self.assertGreaterEqual(lo["line_idx"], 0)
                    prev_end = lo["end"]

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
        marwa_ant_occs = [o for o in marwa["sections"][0]["occurrences"] if o.get("part") == "antara"]
        self.assertEqual(len(marwa_ant_occs), 6)
        self.assertTrue(all(1667.0 <= o["sam"] <= 2099.0 for o in marwa_ant_occs))
        self.assertEqual(marwa["sections"][1]["mukhda"], "Ghar naahe aaye balmaa")
        self.assertEqual(marwa["sections"][1]["sam_word"], "aaye")
        self.assertGreaterEqual(len(marwa["sections"][1]["occurrences"]), 5)

        malkauns = json.loads((DATA_DIR / "malkauns-prabha-atre" / "bandish.json").read_text())
        self.assertEqual(malkauns["sections"][0]["antara_start"], 205.0)
        self.assertEqual(malkauns["sections"][0]["antara_end"], 229.0)
        self.assertEqual(malkauns["sections"][1]["antara_start"], 1137.0)
        self.assertEqual(malkauns["sections"][1]["antara_end"], 1506.0)
        self.assertGreaterEqual(len(malkauns["sections"][0]["antara"]), 2)
        self.assertEqual(len(malkauns["sections"][1]["antara"]), 4)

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

    def test_publish_gate_catches_invalid_line_occurrences(self):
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
                                "sthayi": [{"text": "Line 1"}],
                                "line_occurrences": [
                                    {"start": 20.0, "end": 10.0, "part": "bogus", "line_idx": -1},
                                    {"start": 10.0, "end": 12.0, "part": "sthayi", "line_idx": True},
                                    {"start": 15.0, "end": 17.0, "part": "sthayi", "line_idx": 5},
                                ],
                            }
                        ]
                    }
                )
            )
            res = validate_track("bad-bandish", data_dir=root)
            self.assertFalse(res["pass"])
            self.assertTrue(any("line_occurrences[0] start > end" in e for e in res["errors"]))
            self.assertTrue(any("line_occurrences[0] invalid part" in e for e in res["errors"]))
            self.assertTrue(any("line_occurrences[1] invalid line_idx" in e for e in res["errors"]))
            self.assertTrue(any("line_occurrences[2] invalid line_idx" in e for e in res["errors"]))


if __name__ == "__main__":
    unittest.main()
