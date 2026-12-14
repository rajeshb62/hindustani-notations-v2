"""Unit tests for persistent rhythm/phonetic rolls and zero-tap 3-modality Sam audit."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from pipeline.audit_sam import (
    _find_sam_word_obj,
    _phonetic_norm,
    _run_free_viterbi,
    _snap_to_rhythm_stroke,
    _words_match,
    compare_against_existing,
)
from pipeline.phonetic_roll import (
    _extract_utterances,
    clean_words,
    phonetic_roll_path,
    scan_section_for_phrase,
    spot_phrase_on_roll,
)
from pipeline.rhythm_roll import (
    KIND_DAYAN_DRY,
    KIND_DHA_DHIN,
    build_rhythm_roll,
)


def _synth_tabla_track(
    dur_s: float = 20.0,
    sr: int = 44100,
    dha_times: tuple[float, ...] = (2.0, 6.0, 10.0, 14.0, 18.0),
    dry_times: tuple[float, ...] = (4.0, 8.0, 12.0, 16.0),
) -> np.ndarray:
    """Synthesize a clean 44.1 kHz tabla track with booming Dhas and dry dayan strokes."""
    n = int(round(dur_s * sr))
    rng = np.random.default_rng(42)
    y = rng.normal(0.0, 1e-4, size=n).astype(np.float64)
    for t in dha_times:
        i0 = int(round(t * sr))
        L = min(n - i0, int(0.45 * sr))
        tt = np.arange(L) / sr
        # Crisp dayan knock (2.8 kHz, fast decay) + resonant bayan (105 Hz, slow decay)
        dayan = 0.8 * np.exp(-tt / 0.015) * np.sin(2.0 * np.pi * 2800.0 * tt)
        bayan = 1.0 * np.exp(-tt / 0.16) * np.sin(2.0 * np.pi * 105.0 * tt)
        y[i0 : i0 + L] += dayan + bayan
    for t in dry_times:
        i0 = int(round(t * sr))
        L = min(n - i0, int(0.12 * sr))
        tt = np.arange(L) / sr
        dayan = 0.75 * np.exp(-tt / 0.012) * np.sin(2.0 * np.pi * 3200.0 * tt)
        y[i0 : i0 + L] += dayan
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.85).astype(np.float32)


class TestRhythmRoll(unittest.TestCase):
    def test_44100_sample_accurate_onsets_and_classification(self):
        dha_ts = (2.0, 6.0, 10.0, 14.0, 18.0)
        dry_ts = (4.0, 8.0, 12.0, 16.0)
        y = _synth_tabla_track(20.0, sr=44100, dha_times=dha_ts, dry_times=dry_ts)
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "no_vocals.wav"
            out = Path(td) / "rhythm_roll.npz"
            sf.write(str(wav), y, 44100)

            roll = build_rhythm_roll(wav, out, force=True)
            self.assertTrue(out.is_file())
            self.assertAlmostEqual(roll["fps"], 100.0, places=3)
            self.assertGreaterEqual(len(roll["bayan_env"]), 1995)

            st_t = roll["stroke_t"]
            st_k = roll["stroke_kind"]
            st_d = roll["stroke_dha"]
            # Every synthetic Dha must be detected within +-12 ms with zero cumulative 44.1kHz drift
            for expected in dha_ts:
                idx = int(np.argmin(np.abs(st_t - expected)))
                self.assertLessEqual(abs(float(st_t[idx]) - expected), 0.012)
                self.assertEqual(int(st_k[idx]), KIND_DHA_DHIN)
                self.assertGreater(float(st_d[idx]), 1.5)

            # Dry dayan strokes must score much lower Dha and classify as dayan_dry
            for expected in dry_ts:
                idx = int(np.argmin(np.abs(st_t - expected)))
                self.assertLessEqual(abs(float(st_t[idx]) - expected), 0.012)
                self.assertEqual(int(st_k[idx]), KIND_DAYAN_DRY)

            # Cache hit reloads identically
            cached = build_rhythm_roll(wav, out, force=False)
            np.testing.assert_allclose(cached["stroke_t"], roll["stroke_t"])


class TestPhoneticRollHelpers(unittest.TestCase):
    def test_clean_words_and_utterances(self):
        self.assertEqual(clean_words("E karam karo, kripal!"), ["e", "karam", "karo", "kripal"])
        fps = 50.0
        rms = np.zeros(500, dtype=np.float32)  # 10 s
        act = np.zeros(500, dtype=np.float32)
        rms[50:150] = 0.5   # 1.0 - 3.0 s
        rms[160:220] = 0.5  # 3.2 - 4.4 s (0.2s gap < 0.35s -> merges with first)
        rms[350:420] = 0.5  # 7.0 - 8.4 s (separate utterance)
        utts = _extract_utterances(rms, act, fps)
        self.assertEqual(len(utts), 2)
        self.assertAlmostEqual(float(utts[0, 0]), 1.0, delta=0.05)
        self.assertAlmostEqual(float(utts[0, 1]), 4.4, delta=0.05)
        self.assertAlmostEqual(float(utts[1, 0]), 7.0, delta=0.05)
        self.assertAlmostEqual(float(utts[1, 1]), 8.4, delta=0.05)

    def test_scan_empty_words_returns_empty(self):
        dummy = {"fps": 50.0, "log_probs": np.zeros((100, 28), dtype=np.float16), "vocal_rms": np.zeros(100, dtype=np.float32)}
        self.assertEqual(scan_section_for_phrase(dummy, 0.0, 2.0, []), [])

    def test_phonetic_roll_path_shares_symlink_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shared_work = root / "shared" / "work"
            shared_work.mkdir(parents=True)
            real_wav = shared_work / "vocals.wav"
            real_wav.write_bytes(b"RIFF")

            # Worktree with symlinked vocals.wav resolves cache beside real vocals.wav
            wt_rec = root / "wt" / "rec"
            (wt_rec / "work").mkdir(parents=True)
            (wt_rec / "work" / "vocals.wav").symlink_to(real_wav)
            self.assertEqual(phonetic_roll_path(wt_rec), real_wav.resolve().parent / "phonetic_roll.npz")

            # Existing real local phonetic_roll.npz takes precedence over symlink target
            local_roll = wt_rec / "work" / "phonetic_roll.npz"
            local_roll.write_bytes(b"local")
            self.assertEqual(phonetic_roll_path(wt_rec), local_roll)

            # Non-symlinked recording uses its own local work directory
            plain_rec = root / "plain" / "rec"
            (plain_rec / "work").mkdir(parents=True)
            (plain_rec / "work" / "vocals.wav").write_bytes(b"RIFF")
            self.assertEqual(phonetic_roll_path(plain_rec), plain_rec / "work" / "phonetic_roll.npz")

    def test_spot_phrase_on_roll_guards(self):
        roll = {
            "fps": 50.0,
            "log_probs": np.zeros((100, 28), dtype=np.float16),
            "vocal_rms": np.full(100, 0.1, dtype=np.float32),
        }
        # Early NumPy guards (run without importing torch)
        self.assertIsNone(spot_phrase_on_roll(roll, 0.0, 2.0, []))
        self.assertIsNone(spot_phrase_on_roll(roll, 0.0, 0.1, ["karam"]))
        self.assertIsNone(spot_phrase_on_roll(roll, 0.0, 0.5, ["karam"], min_dur_s=1.0))
        silent = {**roll, "vocal_rms": np.zeros(100, dtype=np.float32)}
        self.assertIsNone(spot_phrase_on_roll(silent, 0.0, 2.0, ["karam"]))

        # Post-tokenizer & aligner exception guards (works even without torch installed)
        fake_torch = types.SimpleNamespace(from_numpy=lambda arr: arr)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            # Empty tokenized result -> None
            with mock.patch("pipeline.phonetic_roll._get_tokenizer_aligner", return_value=(lambda ws: [[] for _ in ws], lambda em, t: [])):
                self.assertIsNone(spot_phrase_on_roll(roll, 0.0, 2.0, ["---"]))
            # Missing vocal_rms + aligner exception -> None (no crash)
            no_rms = {"fps": 50.0, "log_probs": np.zeros((100, 29), dtype=np.float16)}
            def _boom(_em, _toks):
                raise RuntimeError("alignment failed")
            with mock.patch("pipeline.phonetic_roll._get_tokenizer_aligner", return_value=(lambda ws: [[1, 2] for _ in ws], _boom)):
                self.assertIsNone(spot_phrase_on_roll(no_rms, 0.0, 2.0, ["karam"]))


class TestAuditSam(unittest.TestCase):
    def test_free_viterbi_recovers_periodic_peaks(self):
        grid_t = np.arange(0.0, 50.0, 0.05)
        p_grid = np.full_like(grid_t, 5.0)
        node = np.zeros_like(grid_t)
        truth = [2.0, 7.0, 12.0, 17.0, 22.0, 27.0, 32.0, 37.0, 42.0, 47.0]
        for t in truth:
            node += np.exp(-0.5 * ((grid_t - t) / 0.12) ** 2)
        solved = _run_free_viterbi(grid_t, p_grid, node, lam_ac=10.0, lam_sm=60.0, max_drift=0.10)
        self.assertEqual(len(solved), len(truth))
        for s, g in zip(solved, truth):
            self.assertLessEqual(abs(s - g), 0.06)

    def test_soft_tabla_guard_preserves_dp_position(self):
        # Only a weak stray stroke 0.35 s away -> must NOT jump to it in vilambit
        rhythm = {
            "stroke_t": np.array([10.0, 14.65], dtype=np.float64),
            "stroke_dha": np.array([6.0, 0.7], dtype=np.float32),
        }
        t_out, tag, _ = _snap_to_rhythm_stroke(rhythm, 15.0, 10.0, 20.0, matra_s=4.5, is_slow=True)
        self.assertEqual(tag, "3mod-pitch+sah")
        self.assertAlmostEqual(t_out, 15.0, places=3)

        # Strong Dha 0.05 s away -> snaps to exact stroke
        t_out2, tag2, dha2 = _snap_to_rhythm_stroke(rhythm, 10.04, 5.0, 15.0, matra_s=4.5, is_slow=True)
        self.assertEqual(tag2, "3mod-onset")
        self.assertAlmostEqual(t_out2, 10.0, places=3)
        self.assertAlmostEqual(dha2, 6.0, places=1)

    def test_compare_against_existing_detects_systemic_offset(self):
        existing = [{"t": 10.0 + 60.0 * k, "source": "tap"} for k in range(10)]
        # All shifted +2.35s except #5 shifted +3.5s
        pred = [{"t": 12.35 + 60.0 * k + (1.15 if k == 5 else 0.0), "refine": "3mod-onset", "dha": 6.0} for k in range(10)]
        res = compare_against_existing(pred, existing, matra_s=4.3)
        self.assertTrue(res["systemic_phase_offset"])
        self.assertAlmostEqual(res["median_shift_s"], 2.35, places=2)
        self.assertEqual(len(res["discrepancies"]), 1)
        self.assertAlmostEqual(res["discrepancies"][0]["old_t"], 310.0, places=1)

    def test_phonetic_word_matching(self):
        # Spelling variants must match without false duplication
        for a, b in (
            ("ai", "aayi"),
            ("ram", "Raam"),
            ("jani", "jaani"),
            ("jaye", "jaaye"),
            ("darsan", "darshan"),
            ("gamayi", "gavaayi"),
            ("nahi", "naahi"),
        ):
            self.assertTrue(_words_match(a, b), f"Expected {a!r} == {b!r}")
        # Distinct words sharing prefix must NOT collide
        self.assertFalse(_words_match("rajan", "raaja"))
        self.assertFalse(_words_match("kahu", "dukhwa"))
        self.assertEqual(_phonetic_norm("Aayi"), "ai")
        # Right-to-left lookup picks the final Sam word on repeated words
        words = [{"word": "jaane", "start": 1.0}, {"word": "maula", "start": 2.0}, {"word": "jane", "start": 3.0}]
        picked = _find_sam_word_obj(words, "jaane")
        self.assertIsNotNone(picked)
        self.assertEqual(picked["start"], 3.0)

    def test_run_maybe_track_sams_guards_and_dispatches(self):
        from unittest.mock import patch
        from pipeline.run import _maybe_track_sams

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Without taal.json -> skips cleanly
            self.assertIsNone(_maybe_track_sams("demo-slug", d))
            (d / "taal.json").write_text("{}")
            # Without stems -> skips cleanly
            self.assertIsNone(_maybe_track_sams("demo-slug", d))
            work = d / "work"
            work.mkdir()
            (work / "vocals.wav").write_bytes(b"")
            (work / "no_vocals.wav").write_bytes(b"")
            with (
                patch("pipeline.audit_sam.audit_recording", return_value={"sections": []}) as m_aud,
                patch("pipeline.audit_sam.apply_audit_to_sam_json", return_value=d / "sam.json") as m_app,
            ):
                out = _maybe_track_sams("demo-slug", d)
                self.assertEqual(out, d / "sam.json")
                m_aud.assert_called_once_with("demo-slug")
                m_app.assert_called_once_with("demo-slug", {"sections": []})

    def test_manual_sams_archived_and_retired_from_ui_and_server(self):
        import importlib.util
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        html = (root / "player" / "index.html").read_text()
        for forbidden in ("samKey", "saveSams", "/api/sam_taps/", "sam_taps.json", "Tap / remove nearest Sam"):
            self.assertNotIn(forbidden, html, f"Retired manual Sam UI token still in player/index.html: {forbidden}")

        serve_src = (root / "player" / "serve.py").read_text()
        self.assertNotIn("sam_taps", serve_src)
        spec = importlib.util.spec_from_file_location("player_serve_check", root / "player" / "serve.py")
        serve_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(serve_mod)
        st = serve_mod.status_payload(root / "data" / "todi-ashwini-bhide", "todi-ashwini-bhide")
        self.assertNotIn("taps_mtime", st)
        self.assertNotIn("sam_tracking", st)

        sam_files = sorted((root / "data").glob("*/sam.json"))
        self.assertGreaterEqual(len(sam_files), 12)
        for sam_path in sam_files:
            d = sam_path.parent
            self.assertFalse((d / "sam_taps.json").exists(), f"Active sam_taps.json should be removed: {d.name}")
            arch_path = d / "manual_sams_archive.json"
            self.assertTrue(arch_path.is_file(), f"Missing historical archive: {arch_path}")
            arch = json.loads(arch_path.read_text())
            self.assertEqual(arch.get("status"), "archived")
            self.assertIs(arch.get("used_for_estimation"), False)
            self.assertGreater(len(arch.get("manual_sams", [])), 0, f"Empty archive for {d.name}")
            sam_data = json.loads(sam_path.read_text())
            tap_sams = [s for s in sam_data.get("sams", []) if isinstance(s, dict) and s.get("source") == "tap"]
            self.assertEqual(tap_sams, [], f"Active sam.json still has manual tap sams in {d.name}")


if __name__ == "__main__":
    unittest.main()
