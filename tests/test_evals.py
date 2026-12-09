import json
import tempfile
import unittest
from pathlib import Path

from evals.publish_gate import scan_built_site, validate_track
from evals.sam_eval import score_sam_predictions
from evals.wah_security import run_security_eval


class PublishGateTests(unittest.TestCase):
    def test_scan_detects_local_path_leak_and_forbidden_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            built = Path(tmp)
            (built / "config.json").write_text(json.dumps({"readonly": True}))
            (built / "api").mkdir()
            (built / "api" / "_tracks.json").write_text(json.dumps(["todi-ashwini-bhide"]))
            d = built / "data" / "todi-ashwini-bhide"
            d.mkdir(parents=True)
            (d / "performance.json").write_text(
                json.dumps({
                    "title": "Todi",
                    "audio": "https://archive.org/download/x/y.mp3",
                    "sa_estimate": {"audio_used": "/Users/alice/private/no_vocals.wav"},
                })
            )
            (d / "feedback.json").write_text("[]")
            res = scan_built_site(built, ["todi-ashwini-bhide"])
            self.assertFalse(res["pass"])
            self.assertTrue(any("feedback.json" in e for e in res["errors"]))
            self.assertTrue(any(l["pattern"] == "macos_user_path" for l in res["leaks"]))

    def test_validate_track_catches_unsorted_notes_and_bad_sam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "bad-track"
            d.mkdir()
            (d / "performance.json").write_text(
                json.dumps({
                    "title": "Bad",
                    "audio": "a.mp3",
                    "sa_hz": 200.0,
                    "stats": {},
                    "notes": [
                        {"t": 2.0, "dur": 0.5, "hz": 200.0, "swara": "S"},
                        {"t": 1.0, "dur": 0.5, "hz": 200.0, "swara": "S"},
                    ],
                })
            )
            (d / "sam.json").write_text(json.dumps({"sams": [{"t": 5.0}, {"t": 5.0}]}))
            res = validate_track("bad-track", data_dir=root)
            self.assertFalse(res["pass"])
            self.assertTrue(any("not sorted" in e for e in res["errors"]))
            self.assertTrue(any("strictly increasing" in e for e in res["errors"]))


class SamScoringTests(unittest.TestCase):
    def test_excludes_seeds_and_scores_lock_and_onset(self):
        gt = [10.0, 18.0, 26.0, 34.0, 42.0]
        seeds = [10.0, 18.0]
        # 26.01 (10ms -> onset+lock), 34.06 (60ms -> lock only), 42.50 (missed), 50.0 (extra)
        pred = [10.01, 17.99, 26.01, 34.06, 42.50, 50.0]
        sc = score_sam_predictions(gt, pred, seeds)
        self.assertEqual(sc["eval_gt"], 3)
        self.assertEqual(sc["eval_pred"], 4)
        self.assertEqual(sc["matched_100ms"], 2)
        self.assertEqual(sc["matched_30ms"], 1)
        self.assertAlmostEqual(sc["recall_100ms"], 2 / 3, places=3)
        self.assertAlmostEqual(sc["precision_100ms"], 0.5, places=3)


class SecurityEvalTests(unittest.TestCase):
    def test_wah_api_and_serve_security_suite_passes(self):
        res = run_security_eval()
        self.assertTrue(res["pass"], res)
        self.assertGreaterEqual(res["wah_api"]["total"], 10)
        self.assertEqual(res["wah_api"]["failed"], 0)
        self.assertTrue(res["local_serve"]["pass"])


class AccuracyAblationTests(unittest.TestCase):
    def test_build_zero_corrections_perf_synthetic(self):
        import csv
        from evals.accuracy import build_zero_corrections_perf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "synth"
            (d / "work").mkdir(parents=True)
            (d / "performance.json").write_text(
                json.dumps({"title": "Synth", "audio": "a.mp3", "sa_hz": 200.0, "raga": "yaman", "notes": []})
            )
            with (d / "work" / "f0.vad.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time", "frequency", "confidence"])
                for k in range(80):
                    hz = 200.0 if k < 40 else 300.0
                    w.writerow([f"{k * 0.01:.2f}", f"{hz:.2f}", "0.92"])
            perf = build_zero_corrections_perf("synth", data_dir=root)
            self.assertIsNotNone(perf)
            self.assertEqual([n["swara"] for n in perf["notes"]], ["S", "P"])
            self.assertIn("snap_quality", perf["notes"][0])


class BleedFilterTests(unittest.TestCase):
    def _base_feats(self, n: int = 2000) -> dict:
        import numpy as np

        ts = np.arange(n, dtype=np.float64) * 0.01  # 20.0 seconds at 100 Hz
        return {
            "ts": ts,
            "hz": np.full(n, 200.0, dtype=np.float64),
            "rel_sm": np.full(n, -6.0, dtype=np.float64),
            "var_sm": np.full(n, 6.0, dtype=np.float64),
            "f0_leak_sm": np.full(n, -15.0, dtype=np.float64),
            "mk3_08": np.full(n, 3.2, dtype=np.float64),
            "mk3_15": np.full(n, 3.2, dtype=np.float64),
            "mk3_08_z": np.full(n, 0.2, dtype=np.float64),
            "mk3_15_z": np.full(n, 0.2, dtype=np.float64),
            "pitch_std": np.full(n, 30.0, dtype=np.float64),
            "pstd_1s": np.full(n, 35.0, dtype=np.float64),
            "gaps_4s": np.zeros(n, dtype=np.float64),
            "steady_frac_3s": np.full(n, 0.45, dtype=np.float64),
        }

    def test_rejects_bleed_classes_while_preserving_soft_and_staccato_singing(self):
        from pipeline.suspect_bleed import bleed_drop_mask_from_features

        feats = self._base_feats(2400)
        # 2.0-4.0s: soft singing (quiet -20 dB, in-timbre) -> MUST BE KEPT
        feats["rel_sm"][200:400] = -20.0
        feats["var_sm"][200:400] = -8.0
        feats["f0_leak_sm"][200:400] = 2.0
        feats["mk3_08_z"][200:400] = 0.4
        feats["mk3_15_z"][200:400] = 0.4

        # 6.0-8.0s: Cue A harmonium harmonic bleed -> MUST BE DROPPED
        feats["f0_leak_sm"][600:800] = 18.0
        feats["var_sm"][600:800] = -23.0
        feats["rel_sm"][600:800] = -25.0
        feats["mk3_08_z"][600:800] = 2.2

        # 10.0-12.0s: Cue B sarangi / timbre outlier -> MUST BE DROPPED
        feats["mk3_15"][1000:1200] = 7.6
        feats["mk3_15_z"][1000:1200] = 4.2
        feats["mk3_08_z"][1000:1200] = 3.5
        feats["rel_sm"][1000:1200] = -14.0

        # 14.0-16.5s: Cue C spoken announcer (off-timbre + fragmented + erratic pitch) -> MUST BE DROPPED
        feats["gaps_4s"][1400:1650] = 8.0
        feats["pitch_std"][1400:1650] = 180.0
        feats["steady_frac_3s"][1400:1650] = 0.10
        feats["mk3_15"][1400:1650] = 6.0
        feats["mk3_15_z"][1400:1650] = 2.2

        # 19.0-21.5s: fast staccato sargam / bol-baant (fragmented + high pitch_std, IN-TIMBRE) -> MUST BE KEPT
        feats["gaps_4s"][1900:2150] = 8.0
        feats["pitch_std"][1900:2150] = 170.0
        feats["steady_frac_3s"][1900:2150] = 0.12
        feats["mk3_15"][1900:2150] = 3.6
        feats["mk3_15_z"][1900:2150] = 0.3

        drop, meta = bleed_drop_mask_from_features(feats)
        self.assertEqual(int(drop[200:400].sum()), 0, "Soft singing must not be dropped")
        self.assertEqual(int(drop[1900:2150].sum()), 0, "In-timbre staccato sargam must not be dropped as speech")
        self.assertGreater(int(drop[600:800].sum()), 180)
        self.assertGreater(int(drop[1000:1200].sum()), 180)
        self.assertGreater(int(drop[1400:1650].sum()), 220)
        self.assertGreater(meta["cues"]["accompaniment_leak"], 0)
        self.assertGreater(meta["cues"]["timbre_outlier"], 0)
        self.assertGreater(meta["cues"]["speech"], 0)

    def test_phrase_attachment_guard_protects_short_soft_tail(self):
        from pipeline.suspect_bleed import bleed_drop_mask_from_features

        feats = self._base_feats(600)
        # 0.0-3.0s: loud in-timbre singing; 3.0-3.5s: short 0.5s soft decay tail hitting Cue A
        feats["f0_leak_sm"][300:350] = 18.0
        feats["var_sm"][300:350] = -22.0
        feats["rel_sm"][300:350] = -24.0
        feats["mk3_08_z"][300:350] = 2.0
        drop, _ = bleed_drop_mask_from_features(feats)
        self.assertEqual(int(drop[300:350].sum()), 0, "Short tail attached to loud singing must be protected")

    def test_neural_probe_cue_and_dev_only_weights(self):
        import numpy as np
        from evals.config import HOLDOUT_SLUGS
        from pipeline.suspect_bleed import NEURAL_PROBE_PATH, bleed_drop_mask_from_features

        self.assertTrue(NEURAL_PROBE_PATH.is_file(), "Trained neural probe weights missing")
        z = np.load(NEURAL_PROBE_PATH)
        self.assertEqual(z["w"].shape, (2048,))
        self.assertTrue(np.all(np.isfinite(z["w"])))
        trained = set(str(s) for s in z["train_slugs"].tolist())
        self.assertTrue(trained.isdisjoint(HOLDOUT_SLUGS), "Holdout recording leaked into neural probe training!")

        feats = self._base_feats(1200)
        feats["nn_lg5"] = np.full(1200, -2.0, dtype=np.float64)
        feats["nn_lg3"] = np.full(1200, -2.0, dtype=np.float64)
        feats["nn_c5"] = np.zeros(1200, dtype=np.float64)
        feats["nn_c3"] = np.zeros(1200, dtype=np.float64)
        # 2.0-4.0s: soft singing (low logit) -> MUST BE KEPT
        feats["rel_sm"][200:400] = -18.0
        # 7.0-9.0s: mid-loudness sarangi/harmonium caught by neural probe -> MUST BE DROPPED
        feats["rel_sm"][700:900] = -14.0
        feats["nn_lg5"][700:900] = 2.0
        feats["nn_lg3"][700:900] = 1.8
        feats["nn_c5"][700:900] = 4.0
        feats["nn_c3"][700:900] = 3.8

        drop, meta = bleed_drop_mask_from_features(feats)
        self.assertEqual(int(drop[200:400].sum()), 0)
        self.assertGreater(int(drop[700:900].sum()), 180)
        self.assertGreater(meta["cues"]["neural_probe"], 0)


if __name__ == "__main__":
    unittest.main()
