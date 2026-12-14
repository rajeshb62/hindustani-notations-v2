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

    def test_align_bandish_applies_verified_and_rejected_corrections(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._build_fixture(root)
            # Add missed Sams at 90.0, 92.0 (close to 90.0), 100.0 (antara); reject detected Sam 20.0 & 60.0
            sams = [{"t": t} for t in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 90.0, 92.0, 100.0]]
            (d / "sam.json").write_text(json.dumps({"sams": sams}))
            corr = json.loads((d / "corrections.json").read_text())
            corr["mukhda_verified"] = [
                {"sam": 10.0, "part": "sthayi", "note": "already detected -> marks verified without duplicating"},
                {"sam": 20.0, "part": "sthayi", "note": "conflicts with rejected -> rejected wins"},
                {"sam": 70.0, "part": "sthayi", "note": "inside no_voice -> skipped"},
                {"sam": 90.0, "part": "sthayi", "note": "ear-verified missed mukhda"},
                {"sam": 92.0, "part": "sthayi", "note": "close adjacent verified mukhda -> both survive in line_occurrences"},
                {"sam": 100.0, "part": "antara", "note": "ear-verified antara on sam"},
            ]
            corr["mukhda_rejected"] = [
                {"sam": 20.0, "note": "false positive override"},
                {"sam": 60.0, "note": "rejected sam must also block standalone mukhda line match"},
            ]
            (d / "corrections.json").write_text(json.dumps(corr))

            def fake_spot(_roll, t0, t1, words, **_kw):
                if words == ["man", "samaj", "bavare"]:
                    for anchor_t, sc in [
                        (10.0, 0.55),
                        (20.0, 0.52),
                        (30.0, 0.50),
                        (40.0, 0.48),
                        (60.0, 0.60),  # strong standalone score at rejected Sam -> must be suppressed
                    ]:
                        if t0 <= anchor_t <= t1:
                            return {
                                "mean_score": sc,
                                "start": anchor_t - 2.0,
                                "end": anchor_t + 0.3,
                                "words": [{"word": w, "score": sc} for w in words],
                            }
                return None

            with mock.patch("pipeline.align_bandish.spot_phrase_on_roll", side_effect=fake_spot):
                out = align_bandish("demo", data_dir=root, write=True)

            sec = out["sections"][0]
            occs = sec["occurrences"]
            occ_sams = [o["sam"] for o in occs]
            # 20.0 & 60.0 rejected; 70.0 in no_voice; 10.0 marked verified without dup; 90, 92, 100 injected
            self.assertEqual(occ_sams, [10.0, 30.0, 40.0, 90.0, 92.0, 100.0])
            self.assertEqual(sec["stats"]["verified_added"], 3)
            o10 = next(o for o in occs if o["sam"] == 10.0)
            o90 = next(o for o in occs if o["sam"] == 90.0)
            o100 = next(o for o in occs if o["sam"] == 100.0)
            self.assertTrue(o10.get("verified"))
            self.assertTrue(o90.get("verified"))
            self.assertNotIn("part", o90)
            self.assertTrue(o100.get("verified"))
            self.assertEqual(o100.get("part"), "antara")
            # Rejected Sam 60.0 must not spawn a standalone sthayi mukhda line_occurrence
            self.assertFalse(any(lo["start"] <= 60.0 <= lo["end"] for lo in sec["line_occurrences"]))
            # Every occurrence Sam (including close pair 90.0 & 92.0) survives in line_occurrences
            lo_sams = {lo.get("sam") for lo in sec["line_occurrences"] if "sam" in lo}
            self.assertEqual(lo_sams, set(occ_sams))
            # Line occurrences reflect verified antara Sam cleanly
            ant_lines = [lo for lo in sec["line_occurrences"] if lo.get("sam") == 100.0]
            self.assertEqual(len(ant_lines), 1)
            self.assertEqual(ant_lines[0]["part"], "antara")
            self.assertEqual(ant_lines[0]["line_idx"], 0)

            # Section without antara lines must NOT emit an antara-tagged occurrence
            bobj = json.loads((d / "bandish.json").read_text())
            bobj["sections"][0]["antara"] = []
            (d / "bandish.json").write_text(json.dumps(bobj))
            with mock.patch("pipeline.align_bandish.spot_phrase_on_roll", side_effect=fake_spot):
                out_no_ant = align_bandish("demo", data_dir=root, write=False)
            occ_sams_no_ant = [o["sam"] for o in out_no_ant["sections"][0]["occurrences"]]
            self.assertNotIn(100.0, occ_sams_no_ant)
            self.assertTrue(all(o.get("part") != "antara" for o in out_no_ant["sections"][0]["occurrences"]))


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
                    if o.get("part") == "antara":
                        self.assertTrue(sec.get("antara"), f"{bp.parent.name}[{si}] antara occ without antara lines")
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
                if sec.get("kind") != "tarana":
                    lo_sams = {round(float(lo["sam"]), 2) for lo in loccs if "sam" in lo}
                    for o in occs:
                        self.assertIn(
                            round(float(o["sam"]), 2),
                            lo_sams,
                            f"{bp.parent.name}[{si}] occurrence sam={o['sam']} missing from line_occurrences",
                        )

    def test_mukhda_corrections_match_tracked_sams_and_disjoint(self):
        for cp in sorted(DATA_DIR.glob("*/corrections.json")):
            corr = json.loads(cp.read_text())
            ver = corr.get("mukhda_verified") or []
            rej = corr.get("mukhda_rejected") or []
            if not ver and not rej:
                continue
            sp = cp.parent / "sam.json"
            self.assertTrue(sp.is_file(), f"missing sam.json for {cp.parent.name}")
            sams = [float(s["t"]) for s in json.loads(sp.read_text()).get("sams", [])]
            no_voice = [(float(r["start"]), float(r["end"])) for r in corr.get("no_voice", [])]
            ver_sams = [float(v["sam"]) for v in ver]
            rej_sams = [float(r["sam"]) for r in rej]
            for t in ver_sams + rej_sams:
                self.assertTrue(
                    any(abs(t - s) <= 0.35 for s in sams),
                    f"{cp.parent.name}: mukhda correction sam={t} has no tracked Sam within 0.35s",
                )
                self.assertFalse(
                    any(a <= t <= b for a, b in no_voice),
                    f"{cp.parent.name}: mukhda correction sam={t} falls inside no_voice",
                )
            for vt in ver_sams:
                self.assertFalse(
                    any(abs(vt - rt) <= 0.35 for rt in rej_sams),
                    f"{cp.parent.name}: sam={vt} appears in both mukhda_verified and mukhda_rejected",
                )

    def test_ear_verified_bandish_upgrades_present(self):
        abhogi = json.loads((DATA_DIR / "abhogi-ajoy-chakraborty" / "bandish.json").read_text())
        self.assertEqual(abhogi["sections"][1]["mukhda"], "Pinaakdhar Shankar")
        self.assertGreaterEqual(len(abhogi["sections"][1]["antara"]), 2)

        marwa = json.loads((DATA_DIR / "marwa-maya-motagaonkar" / "bandish.json").read_text())
        self.assertEqual(marwa["sections"][1]["mukhda"], "Ghar naahe aaye balmaa")
        self.assertGreaterEqual(len(marwa["sections"][1]["occurrences"]), 5)

        malkauns = json.loads((DATA_DIR / "malkauns-prabha-atre" / "bandish.json").read_text())
        self.assertEqual(malkauns["sections"][0]["antara_start"], 205.0)
        self.assertEqual(malkauns["sections"][1]["antara_start"], 1132.0)
        self.assertGreaterEqual(len(malkauns["sections"][0]["antara"]), 2)
        self.assertGreaterEqual(len(malkauns["sections"][1]["antara"]), 2)

        jasraj_b = json.loads((DATA_DIR / "pt-jasraj-side-b" / "bandish.json").read_text())
        self.assertEqual(jasraj_b["sections"][1]["spot_bol"], "baras ughar gayo")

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
