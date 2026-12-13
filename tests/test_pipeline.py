import math
import unittest

from pipeline.transcribe import Frame, build_contour, frames_to_notes

SA = 96.97


def hz(cents: float) -> float:
    return SA * 2 ** (cents / 1200.0)


def run(cents_list, t0=0.0, step=0.01):
    return [Frame(t0 + i * step, hz(c), 0.9) for i, c in enumerate(cents_list)]


class VoiceGate(unittest.TestCase):
    def test_keeps_sung_frames_and_drops_silent_residue(self):
        import csv, tempfile
        import numpy as np, soundfile as sf
        from pathlib import Path
        from pipeline.vad_filter import filter_f0
        sr = 16000
        t = np.arange(0, 3.0, 1 / sr)
        # 1 s near-silent residue, 1 s "singing", 1 s near-silent residue.
        y = np.where((t >= 1) & (t < 2), 0.3, 0.3 * 10 ** (-70 / 20)) * np.sin(2 * np.pi * 220 * t)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sf.write(d / "vocals.wav", y, sr)
            with (d / "f0.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["time", "frequency", "confidence"])
                for k in range(300):
                    w.writerow([f"{k * 0.01:.2f}", "220.0", "0.9"])
            meta = filter_f0(d / "f0.csv", d / "vocals.wav", d / "out.csv")
            with (d / "out.csv").open() as f:
                kept = [float(r["time"]) for r in csv.DictReader(f)]
        self.assertTrue(all(0.85 <= k <= 2.15 for k in kept), (min(kept), max(kept)))
        self.assertGreater(meta["kept"], 95)

    def test_steady_pitch_rescue_keeps_loud_sargam_and_skips_bleed_or_scatter(self):
        import numpy as np
        from pipeline.vad_filter import _rescued

        # 350 ms span on D (233 Hz) with low-conf middle frames (rapid "da-da-da")
        rows = [(0.00, 233.0, 0.70)]
        for k in range(1, 35):
            # Half of middle frames match pitch (234 Hz), one is consonant scatter (180 Hz)
            hz_k = 180.0 if k == 17 else 234.0
            rows.append((k * 0.01, hz_k, 0.33))
        rows.append((0.35, 233.5, 0.65))

        # Loud active singing (-3 dB): steady frames rescued, consonant scatter dropped
        loud = np.full(40, -3.0)
        got_loud = _rescued(rows, loud)
        self.assertIn(10, got_loud)
        self.assertIn(25, got_loud)
        self.assertNotIn(17, got_loud)

        # Quiet harmonium bleed (-12 dB): pass 2 must not rescue wide steady gaps
        quiet = np.full(40, -12.0)
        got_quiet = _rescued(rows, quiet)
        self.assertNotIn(15, got_quiet)
        self.assertNotIn(20, got_quiet)

    def test_fallback_csv_fills_loud_low_conf_gaps_only(self):
        import csv, tempfile
        import numpy as np, soundfile as sf
        from pathlib import Path
        from pipeline.vad_filter import filter_f0

        sr = 16000
        t = np.arange(0, 2.0, 1.0 / sr)
        # 0.0-1.0s loud singing (0 dB), 1.0-2.0s quiet bleed (-14 dB)
        amp = np.where(t < 1.0, 0.4, 0.4 * 10 ** (-14 / 20))
        y = amp * np.sin(2 * np.pi * 220 * t)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "vocals.wav", y, sr)
            with (td / "primary.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["time", "frequency", "confidence"])
                for k in range(200):
                    # Drop primary confidence in [0.40..0.60] (loud) and [1.40..1.60] (quiet)
                    c = 0.20 if (40 <= k < 60 or 140 <= k < 160) else 0.85
                    w.writerow([f"{k * 0.01:.2f}", "220.0", f"{c:.2f}"])
            with (td / "fallback.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["time", "frequency", "confidence"])
                for k in range(200):
                    w.writerow([f"{k * 0.01:.2f}", "220.0", "0.90"])
            meta = filter_f0(td / "primary.csv", td / "vocals.wav", td / "out.csv", fallback_csv=td / "fallback.csv")
            with (td / "out.csv").open() as f:
                kept_t = {round(float(r["time"]), 2) for r in csv.DictReader(f)}
        self.assertGreaterEqual(meta["filled_fallback"], 18)
        self.assertIn(0.50, kept_t)      # loud gap filled by fallback
        self.assertNotIn(1.50, kept_t)   # quiet bleed gap NOT filled by fallback

    def test_fallback_csv_fills_deep_mandra_unvoiced_dropout(self):
        import csv, tempfile
        from pathlib import Path
        import numpy as np, soundfile as sf
        from pipeline.vad_filter import filter_f0

        sr = 16000
        t = np.arange(0, 2.0, 1.0 / sr)
        # 0.0-1.0s loud singing (0 dB), 1.0-2.0s soft Mandra S. (-20 dB)
        amp = np.where(t < 1.0, 0.4, 0.4 * 10 ** (-20 / 20))
        y = amp * np.sin(2 * np.pi * np.where(t < 1.0, 200.0, 70.0) * t)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sf.write(td / "vocals.wav", y, sr)
            with (td / "primary.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["time", "frequency", "confidence"])
                for k in range(200):
                    if 120 <= k < 160:
                        w.writerow([f"{k * 0.01:.2f}", "0.0", "0.00"])
                    else:
                        w.writerow([f"{k * 0.01:.2f}", "200.0", "0.90"])
            with (td / "fallback.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["time", "frequency", "confidence"])
                for k in range(200):
                    hz = 70.0 if 120 <= k < 160 else 200.0
                    w.writerow([f"{k * 0.01:.2f}", f"{hz:.1f}", "0.80"])
            meta = filter_f0(
                td / "primary.csv",
                td / "vocals.wav",
                td / "out.csv",
                sa_hz=137.4,
                fallback_csv=td / "fallback.csv",
            )
            with (td / "out.csv").open() as f:
                kept = {round(float(r["time"]), 2): float(r["frequency"]) for r in csv.DictReader(f)}
        self.assertGreaterEqual(meta["filled_fallback"], 35)
        self.assertAlmostEqual(kept[1.40], 70.0, delta=1.0)

    def test_octave_doubling_fix_halves_2x_harmonic_and_preserves_true_high_note(self):
        import numpy as np
        from pipeline.vad_filter import _fix_octave_doubling

        sr = 16000
        t = np.arange(0, 0.5, 1 / sr)
        rows = [(0.10 + k * 0.01, 312.0, 0.85) for k in range(30)]

        # True fundamental is 156 Hz (strong 2nd harmonic 312 Hz + clear 1st 156 & 3rd 468 Hz),
        # mis-tracked by CREPE as 312 Hz.
        y_doubled = (
            0.08 * np.sin(2 * np.pi * 156 * t)
            + 0.45 * np.sin(2 * np.pi * 312 * t)
            + 0.25 * np.sin(2 * np.pi * 468 * t)
            + 0.12 * np.sin(2 * np.pi * 624 * t)
        ).astype(np.float32)
        fixed, n_halved = _fix_octave_doubling(rows, y_doubled, sr, sa_hz=138.4)
        self.assertEqual(n_halved, len(rows))
        self.assertAlmostEqual(fixed[15][1], 156.0, places=1)

        # True high note at 312 Hz (only harmonics 312, 624, 936 Hz): must NOT be halved.
        y_true_high = (
            0.40 * np.sin(2 * np.pi * 312 * t)
            + 0.30 * np.sin(2 * np.pi * 624 * t)
            + 0.15 * np.sin(2 * np.pi * 936 * t)
        ).astype(np.float32)
        kept, n_halved_high = _fix_octave_doubling(rows, y_true_high, sr, sa_hz=138.4)
        self.assertEqual(n_halved_high, 0)
        self.assertAlmostEqual(kept[15][1], 312.0, places=1)

        # Female singer on Sa (236 Hz) with tanpura Pa bleed at 1.5*f (354 Hz) and no 0.5*f:
        # must NOT be halved.
        f_rows = [(0.10 + k * 0.01, 236.0, 0.90) for k in range(30)]
        y_female = (
            0.40 * np.sin(2 * np.pi * 236 * t)
            + 0.08 * np.sin(2 * np.pi * 354 * t)
            + 0.25 * np.sin(2 * np.pi * 472 * t)
        ).astype(np.float32)
        f_kept, n_halved_f = _fix_octave_doubling(f_rows, y_female, sr, sa_hz=236.0)
        self.assertEqual(n_halved_f, 0)
        self.assertAlmostEqual(f_kept[15][1], 236.0, places=1)

    def test_rescue_held_note_from_accompaniment_and_skip_quiet_drone(self):
        import tempfile
        from pathlib import Path
        import numpy as np, soundfile as sf
        from pipeline.vad_filter import _rescue_held_from_accompaniment

        sr = 8000
        dur = 30.0
        t = np.arange(0, dur, 1 / sr)
        # Background accompaniment: quiet tanpura baseline at 276 Hz everywhere,
        # plus a strong RoFormer-dropped held vocal S' (276 Hz) across [1.6..4.0]
        # (starting before vocal dropout at t=2.0 and fading back out at t=4.0).
        rng = np.random.default_rng(0)
        y_acc = (
            0.002 * np.sin(2 * np.pi * 276.0 * t)
            + 0.0005 * rng.standard_normal(len(t))
        )
        held_mask = (t >= 1.6) & (t <= 4.0)
        y_acc = np.where(held_mask, y_acc + 0.08 * np.sin(2 * np.pi * 276.0 * t), y_acc).astype(np.float32)

        # Voiced frames: steady 276 Hz on [1.0..2.0], muted gap [2.0..4.5], then
        # steady 276 Hz on [4.5..5.5], then true pause [5.5..8.0] (drone only), then resume at 8.0.
        rows = (
            [(round(1.0 + k * 0.01, 4), 276.0, 0.90) for k in range(101)]
            + [(round(4.5 + k * 0.01, 4), 276.0, 0.90) for k in range(101)]
            + [(round(8.0 + k * 0.01, 4), 200.0, 0.90) for k in range(50)]
        )
        rel_db = np.full(int(dur * 100) + 1, -60.0)
        rel_db[100:201] = -3.0
        rel_db[450:551] = -3.0
        rel_db[800:850] = -3.0
        ref_db = -24.0

        with tempfile.TemporaryDirectory() as td:
            acc_path = Path(td) / "no_vocals.wav"
            sf.write(acc_path, y_acc, sr)
            merged, n_added = _rescue_held_from_accompaniment(rows, rel_db, ref_db, acc_path, sa_hz=137.4)

        self.assertGreaterEqual(n_added, 180)
        rescued_ts = {round(r[0], 2) for r in merged}
        # Rescued across the RoFormer-dropped held note [2.0..4.0]
        self.assertIn(2.50, rescued_ts)
        self.assertIn(3.50, rescued_ts)
        # Not rescued during the quiet drone-only pause [5.5..8.0]
        self.assertNotIn(6.50, rescued_ts)
        self.assertNotIn(7.00, rescued_ts)



class Grouping(unittest.TestCase):
    def test_short_ornament_survives(self):
        # 300 ms Sa, 20 ms kan on Re, 300 ms Sa
        frames = run([0] * 30 + [204] * 2 + [0] * 30)
        notes = frames_to_notes(frames, SA)
        self.assertEqual([n.label for n in notes], ["S", "R", "S"])

    def test_single_frame_flicker_inside_held_note_is_bridged(self):
        # Unsmoothed: a 10 ms Re between two Sa groups merges into one Sa.
        frames = run([0] * 30 + [204] + [0] * 30)
        notes = frames_to_notes(frames, SA, prepared=True)
        self.assertEqual([n.label for n in notes], ["S"])
        self.assertAlmostEqual(notes[0].dur, 0.61, places=2)

    def test_octave_jump_is_not_merged(self):
        frames = run([0] * 30 + [1200] * 30)
        notes = frames_to_notes(frames, SA)
        self.assertEqual([n.label for n in notes], ["S", "S'"])

    def test_single_frame_spike_is_removed(self):
        frames = run([0] * 20 + [386] + [0] * 20)
        notes = frames_to_notes(frames, SA)
        self.assertEqual([n.label for n in notes], ["S"])


class Range(unittest.TestCase):
    def test_octave_jump_above_singers_range_is_flagged(self):
        # Minutes in madhya/taar; then held S' jumps to S'' (2x) as bleed does.
        body = []
        for k in range(60):  # ~54 s, so the 0.3 s S'' is a rare excursion (<1%)
            body += [0] * 30 + [702] * 30 + [1200] * 30
        frames = run(body + [1200] * 30 + [2400] * 30 + [1200] * 30)
        # prepared=True: skip the octave deglitcher, which already folds short
        # synthetic jumps; the real 25:33 excursions were long enough to survive it.
        notes = frames_to_notes(frames, SA, prepared=True)
        self.assertEqual([n.flag for n in notes if n.label == "S''"], ["range"])
        self.assertTrue(all(n.flag is None for n in notes if n.label != "S''"))

    def test_contour_drops_out_of_range_frames(self):
        c = build_contour(run([1200, 1200, 2400, 1200]), SA, cents_range=(-500, 2000))
        self.assertEqual(c["runs"], [[0.0, [1200, 1200]], [0.03, [1200]]])

    def test_melodic_high_climb_above_percentile_is_kept(self):
        # Long body in S..S' so pct(0.99)+500 is ~1700c; a stepwise climb up to
        # d'/N' (2000-2200c) and back must stay unflagged (unlike an octave jump).
        body = []
        for _ in range(60):
            body += [0] * 30 + [702] * 30 + [1200] * 30
        climb = [1200] * 10 + [1500] * 10 + [1800] * 10 + [2000] * 10 + [2200] * 10 + [1900] * 10 + [1500] * 10
        notes = frames_to_notes(run(body + climb), SA, prepared=True)
        high = [n for n in notes if n.label in ("d'", "N'", "n'")]
        self.assertTrue(high)
        self.assertTrue(all(n.flag is None for n in high), [(n.label, n.flag) for n in high])


class OctaveFlips(unittest.TestCase):
    def test_flicker_keeps_the_octave_that_fits_the_phrase(self):
        # P, then M / M' alternating every 20-30 ms, then P (Jasraj 21:46).
        frames = run([702] * 10 + [498] * 2 + [1698] * 2 + [498] * 3 + [1698] * 3 + [702] * 10)
        notes = frames_to_notes(frames, SA, prepared=True)
        self.assertEqual([(n.label, n.flag) for n in notes if n.swara == "M"],
                         [("M", None), ("M'", "octave"), ("M", None), ("M'", "octave")])

    def test_curve_drops_flip_fragments_but_keeps_the_real_line(self):
        from pipeline.transcribe import error_spans
        frames = run([702] * 10 + [498] * 2 + [1698] * 2 + [498] * 3 + [1698] * 3 + [702] * 10)
        notes = frames_to_notes(frames, SA, prepared=True)
        c = build_contour(frames, SA, drop=error_spans(notes, SA))
        kept = [x for _, run_ in c["runs"] for x in run_]
        self.assertNotIn(1698, kept)
        self.assertEqual(kept.count(498), 5)

    def test_held_octave_leap_is_not_a_flip(self):
        frames = run([0] * 30 + [1200] * 30 + [0] * 30)
        notes = frames_to_notes(frames, SA, prepared=True)
        self.assertTrue(all(n.flag is None for n in notes))


class Calibration(unittest.TestCase):
    def singer(self, sa_err=8, g=316, extra=()):
        # Held phrases where Sa/Pa are sung sa_err cents sharp of the pin and
        # komal Ga sits at g (table 294).
        body = []
        for _ in range(12):
            body += [sa_err] * 30 + [g + sa_err] * 30 + [702 + sa_err] * 30 + list(extra)
        return run(body)

    def test_sa_shift_is_corrected_and_komal_ga_measured(self):
        from pipeline.calibrate import calibrated_notes
        notes, sa, cal = calibrated_notes(self.singer(), SA)
        self.assertAlmostEqual(cal["sa_refine"]["shift_cents"], 8, delta=1)
        self.assertAlmostEqual(1200 * math.log2(sa / SA), 8, delta=1)
        self.assertAlmostEqual(cal["positions"]["g"], 316, delta=2)
        self.assertEqual(cal["positions"]["S"], 0)
        self.assertAlmostEqual(cal["positions"]["P"], 702, delta=0.1)
        ga = [n for n in notes if n.swara == "g"]
        self.assertTrue(ga and all(abs(n.cents_off) < 3 for n in ga))

    def test_shift_is_clamped_and_rare_swaras_keep_the_table(self):
        from pipeline.calibrate import calibrated_notes
        _, _, cal = calibrated_notes(self.singer(sa_err=0, g=334), SA)
        from pipeline.swara import SWARA_CENTS
        self.assertAlmostEqual(cal["positions"]["g"], SWARA_CENTS["g"] + 30, delta=0.1)
        self.assertEqual(cal["swaras"]["N"]["source"], "table")


class SaDetection(unittest.TestCase):
    def test_vocal_tonic_histogram_runs(self):
        import numpy as np
        from pipeline.detect_sa import _vocal_tonic_histogram
        f0 = np.array([SA * 2 ** (c / 1200) for c in [0] * 200 + [702] * 100 + [1200] * 100])
        cands = _vocal_tonic_histogram(f0)
        self.assertTrue(cands)

    def test_resting_notes_read_a_ma_tuned_tanpura(self):
        import numpy as np
        from pipeline.detect_sa import _sa_by_resting_notes
        # Jasraj side B: the tanpura's strongest usable peak is mandra Ma
        # (91.5 Hz); the singing rests on Sa=137.3 and Pa.
        sa = 137.3
        cents = [0] * 40 + [702] * 15 + [133] * 10 + [300] * 10 + [608] * 10 + [812] * 10 + [1120] * 5
        voiced = np.array([sa * 2 ** (c / 1200) for c in cents * 10])
        r = _sa_by_resting_notes([{"hz": 88.8}, {"hz": 86.1}, {"hz": 91.5}], voiced)
        self.assertEqual(r["peak_as"], "ma")
        self.assertAlmostEqual(r["sa_hz"], sa, delta=1.0)

    def test_voice_grid_finds_sa_the_tanpura_misses(self):
        import numpy as np
        from pipeline.detect_sa import _sa_by_voice_grid
        from pipeline.raga import RAGAS
        # Bihag-like singing around Sa=139.5: S, G, M, P, N prominent, tivra Ma accent.
        sa = 139.5
        cents = [0] * 30 + [386] * 18 + [498] * 6 + [702] * 13 + [1088] * 22 + [590] * 5 + [204] * 4
        voiced = np.array([sa * 2 ** (c / 1200) for c in cents * 20])
        r = _sa_by_voice_grid(voiced, RAGAS["bihag"])
        off = (1200 * np.log2(r["sa_hz"] / sa) + 600) % 1200 - 600   # circular, any octave
        self.assertAlmostEqual(off, 0, delta=10)

    def test_raga_fit_picks_sa_over_the_tanpura_pa(self):
        import numpy as np
        from pipeline.raga import RAGAS, choose_sa
        # Todi phrase around Sa=161.5; the tanpura's strongest peak is Pa (242).
        sa = 161.5
        cents = [0] * 40 + [90] * 20 + [294] * 10 + [590] * 5 + [792] * 10 + [1088] * 15
        hz = np.array([sa * 2 ** (c / 1200) for c in cents])
        r = choose_sa([242.2, 121.1], hz, RAGAS["todi"])
        self.assertAlmostEqual(r["sa_hz"], sa, delta=1.0)
        self.assertGreater(r["fit"], 0.95)


class Output(unittest.TestCase):
    def test_error_notes_are_removed_but_audited(self):
        import json, tempfile
        from pathlib import Path
        from pipeline.transcribe import write_performance
        body = []
        for _ in range(60):
            body += [0] * 30 + [702] * 30 + [1200] * 30
        notes = frames_to_notes(run(body + [1200] * 30 + [2400] * 30 + [1200] * 30), SA, prepared=True)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "performance.json"
            write_performance(notes, out, title="t", audio_rel="a.mp3", sa_hz=SA, sa_meta={})
            perf = json.loads(out.read_text())
        self.assertNotIn("S''", [n["label"] for n in perf["notes"]])
        self.assertTrue(all("flag" not in n for n in perf["notes"]))
        self.assertEqual([r[2:] for r in perf["removed_notes"]], [["S''", "range"]])
        self.assertEqual(perf["stats"]["removed"], {"range": 1, "octave": 0, "listener": 0, "passing": 0, "waver": 0})


class Rescue(unittest.TestCase):
    def test_low_confidence_kept_only_when_continuous(self):
        from pipeline.vad_filter import _rescued
        rows = [(k * 0.01, 200.0 * 2 ** (k * 5 / 1200), 0.9) for k in range(20)]   # a smooth rising glide
        rows[10] = (0.10, 200.0 * 2 ** (50 / 1200), 0.35)                          # unsure but on the line
        rows[12] = (0.12, 330.0, 0.35)                                               # unsure and off the line
        self.assertEqual(_rescued(rows), {10})


class Report(unittest.TestCase):
    def test_feedback_becomes_checks(self):
        from pipeline.report import feedback_checks
        notes = [{"t": 10.0, "dur": 5.0, "label": "S", "swara": "S", "octave": 0},
                 {"t": 30.0, "dur": 0.3, "label": "S''", "swara": "S", "octave": 2}]
        fb = [{"start": 10, "end": 15, "text": "singer is continuously singing here"},
              {"start": 20, "end": 25, "text": "no artist voice here only background instruments"},
              {"start": 29, "end": 31, "text": "the sa** here is not in the singer's voice"},
              {"start": 40, "end": 45, "text": "sounds odd"}]
        corr = {"no_voice": [{"start": 20, "end": 25}], "drop_notes": []}
        got = [(c["check"], c["pass"]) for c in feedback_checks({"notes": notes}, fb, corr)]
        self.assertEqual(got, [("singing → covered", True), ("no voice → few notes", True),
                               ("no notes two octaves up", False), ("unclassified", None)])


class Corrections(unittest.TestCase):
    def test_no_voice_and_drop_notes(self):
        from pipeline import corrections
        corr = {"no_voice": [{"start": 0.3, "end": 0.6}],
                "drop_notes": [{"start": 0.0, "end": 1.0, "labels": ["S'"]}]}
        frames = run([0] * 100)
        kept = corrections.drop_no_voice(frames, corr)
        self.assertTrue(all(not (0.3 <= f.t < 0.6) for f in kept))
        self.assertEqual(len(kept), 70)
        notes = frames_to_notes(run([0] * 30 + [1200] * 30 + [0] * 30), SA, prepared=True)
        notes = corrections.flag_listener_notes(notes, corr)
        self.assertEqual([(n.label, n.flag) for n in notes], [("S", None), ("S'", "listener"), ("S", None)])


class Passing(unittest.TestCase):
    def test_brief_out_of_raga_note_between_neighbours_is_absorbed(self):
        from pipeline.transcribe import absorb_passing
        N, n, D = 1088, 996, 884
        notes = frames_to_notes(run([N] * 30 + [n] * 5 + [D] * 30), SA, prepared=True)
        notes = absorb_passing(notes, "yaman")
        self.assertEqual([(x.swara, x.flag) for x in notes], [("N", None), ("n", "passing"), ("D", None)])
        self.assertAlmostEqual(notes[0].t + notes[0].dur, notes[2].t)
        # Held, or not between two different neighbours, or raga unknown: kept.
        for cents, raga in (([N] * 30 + [n] * 30 + [D] * 30, "yaman"),
                            ([N] * 30 + [n] * 5 + [N] * 30, "yaman"),
                            ([N] * 30 + [n] * 5 + [D] * 30, "desh"),
                            ([N] * 30 + [n] * 5 + [D] * 30, None)):
            kept = absorb_passing(frames_to_notes(run(cents), SA, prepared=True), raga)
            self.assertTrue(all(x.flag is None for x in kept), (cents[30], raga))


class Wavers(unittest.TestCase):
    def test_brief_out_of_raga_dip_inside_a_note_merges_it(self):
        from pipeline.transcribe import absorb_wavers
        N, n, P, d = 1088, 1006, 702, 782  # dips 10 cents toward the held note
        notes = absorb_wavers(frames_to_notes(run([N] * 30 + [n] * 4 + [N] * 30), SA, prepared=True), "yaman")
        self.assertEqual([(x.swara, x.flag) for x in notes], [("N", None), ("n", "waver")])
        self.assertAlmostEqual(notes[0].dur, 0.64, places=2)
        # Above the note too: P d P in Yaman.
        notes = absorb_wavers(frames_to_notes(run([P] * 30 + [d] * 4 + [P] * 30), SA, prepared=True), "yaman")
        self.assertEqual([(x.swara, x.flag) for x in notes], [("P", None), ("d", "waver")])
        # Held dip, a dip past the dip note's centre (flat n), or a dip in the raga (Desh has n): kept.
        for cents, raga in (([N] * 30 + [n] * 30 + [N] * 30, "yaman"), ([N] * 30 + [n - 20] * 4 + [N] * 30, "yaman"),
                            ([N] * 30 + [n] * 4 + [N] * 30, "desh")):
            kept = absorb_wavers(frames_to_notes(run(cents), SA, prepared=True), raga)
            self.assertEqual(len(kept), 3)
            self.assertTrue(all(x.flag is None for x in kept))


class OctaveSlips(unittest.TestCase):
    def test_short_octave_slip_inside_a_phrase_is_moved_back(self):
        from pipeline.transcribe import _fix_octave_slips
        # N held, 50 ms read an octave low (the singer turned on S'), back to N.
        cents = [1100] * 10 + [1240 - 1200] * 5 + [1100] * 10
        fixed = [round(1200 * math.log2(f.hz / SA)) for f in _fix_octave_slips(run(cents))]
        self.assertEqual(fixed[10:15], [1240] * 5)
        # A lone stray frame is a slip itself, not the jump back for the run before it.
        cents = [0] * 10 + [1200] * 5 + [10] + [1200] * 10
        got = [round(1200 * math.log2(f.hz / SA)) for f in _fix_octave_slips(run(cents))]
        self.assertEqual(got, [0] * 10 + [1200] * 5 + [1210] + [1200] * 10)
        # A real leap that stays there, or a slip longer than the steady pitch around it: unchanged.
        for cents in ([0] * 10 + [1200] * 20, [0] * 3 + [1200] * 6 + [0] * 3):
            got = [round(1200 * math.log2(f.hz / SA)) for f in _fix_octave_slips(run(cents))]
            self.assertEqual(got, cents)

    def test_held_note_exact_octave_flip_is_restored(self):
        from pipeline.transcribe import _fix_octave_slips
        # Held S' (1200c) drops an exact octave to S (0c) for 1.2s and jumps straight back.
        cents = [1200] * 40 + [10] * 120 + [1205] * 40
        got = [round(1200 * math.log2(f.hz / SA)) for f in _fix_octave_slips(run(cents))]
        self.assertEqual(got[40:160], [1210] * 120)
        # Melodic phrase in the lower octave (not flat) must NOT be shifted back up.
        melody = [1200] * 40 + [0] * 30 + [400] * 30 + [0] * 30 + [1200] * 40
        got_m = [round(1200 * math.log2(f.hz / SA)) for f in _fix_octave_slips(run(melody))]
        self.assertEqual(got_m, melody)

    def test_deglitch_preserves_smooth_wide_descent_and_fixes_abrupt_jump(self):
        from pipeline.transcribe import _deglitch
        # Smooth sargam descent from S' (1200c) down to N. (-100c) and back to S (0c):
        # local 1.4s median sits high (~700c), yet _deglitch must NOT double N. up to +1100c.
        descent = (
            [1200] * 40
            + [1200 - k * 50 for k in range(1, 27)]  # smooth 50c/frame descent to -100c
            + [-100] * 20
            + [0] * 25
        )
        got = [round(1200 * math.log2(f.hz / SA)) for f in _deglitch(run(descent), SA)]
        self.assertEqual(got, descent)

        # Genuine abrupt octave jump (1200c jump in & out) inside a steady phrase IS fixed.
        glitched = [0] * 40 + [1200] * 25 + [0] * 40
        fixed = [round(1200 * math.log2(f.hz / SA)) for f in _deglitch(run(glitched), SA)]
        self.assertEqual(fixed, [0] * 105)


class Contour(unittest.TestCase):
    def test_gap_splits_runs(self):
        frames = run([0, 10, 20]) + run([702, 702], t0=1.0)
        c = build_contour(frames, SA)
        self.assertAlmostEqual(c["step"], 0.01)
        self.assertEqual(c["runs"], [[0.0, [0, 10, 20]], [1.0, [702, 702]]])


class DynamicsAndGlide(unittest.TestCase):
    def test_envelope_captures_loud_and_quiet_sections(self):
        import base64, tempfile
        import numpy as np, soundfile as sf
        from pathlib import Path
        from pipeline.transcribe import build_envelope
        sr = 16000
        t = np.arange(0, 1.0, 1 / sr)
        # First 0.5 s loud, next 0.5 s -24 dB quieter.
        amp = np.where(t < 0.5, 0.4, 0.4 * 10 ** (-24 / 20))
        y = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "vocals.wav"
            sf.write(wav, y, sr)
            env = build_envelope(wav, step=0.02)
        self.assertIsNotNone(env)
        arr = list(base64.b64decode(env["b64"]))
        self.assertEqual(len(arr), 50)
        self.assertGreater(sum(arr[5:20]) / 15, 200)
        self.assertLess(sum(arr[30:45]) / 15, 100)

    def test_passing_run_sets_measured_glide_duration(self):
        from pipeline.transcribe import absorb_passing
        N, n, D = 1088, 996, 884
        notes = absorb_passing(frames_to_notes(run([N] * 30 + [n] * 8 + [D] * 30), SA, prepared=True), "yaman")
        kept = [x for x in notes if x.flag is None]
        self.assertEqual([x.swara for x in kept], ["N", "D"])
        self.assertIsNotNone(kept[1].glide)
        self.assertGreaterEqual(kept[1].glide, 0.075)

    def test_sa_drift_curve_flattens_slow_tape_drift(self):
        from pipeline.calibrate import calibrated_notes
        # 12 minutes of held S/P drifting linearly from +12c to -12c (24c span).
        frames = []
        for k in range(36):
            t0 = k * 20.0
            drift = 12.0 - 24.0 * (k / 35.0)
            frames += run([drift] * 30, t0=t0)
            frames += run([702 + drift] * 30, t0=t0 + 1.0)
        notes, sa, cal = calibrated_notes(frames, SA)
        self.assertTrue(cal["sa_drift"]["applied"])
        self.assertGreater(cal["sa_drift"]["span_cents"], 12.0)
        self.assertIn("sa_curve", cal)
        # Residual S/P cents error after drift tracking should be tiny (down from 12c).
        sp_errs = [abs(n.cents_off) for n in notes if n.flag is None and n.swara in ("S", "P")]
        self.assertLess(sorted(sp_errs)[len(sp_errs) // 2], 1.5)
        self.assertLess(max(sp_errs), 4.0)

    def test_fidelity_metric_runs_on_synthetic_perf(self):
        from pipeline.report import fidelity
        perf = {
            "notes": [{"t": 0.0, "dur": 0.5, "swara": "S", "octave": 0},
                      {"t": 0.5, "dur": 0.5, "swara": "P", "octave": 0, "glide": 0.05}],
            "contour": {"step": 0.01, "runs": [[0.0, [0] * 50 + [702] * 50]]},
        }
        fid = fidelity(perf)
        self.assertIsNotNone(fid)
        self.assertLess(fid["med_abs_cents"], 5.0)
        self.assertGreater(fid["within_25c"], 0.9)

    def test_sam_tracker_propagates_accelerating_cycles(self):
        import numpy as np
        from pipeline.track_sam import track_section
        fps = 50.0
        dur = 80.0
        n = int(dur * fps)
        bayan_f = np.zeros(n)
        dayan_f = np.zeros(n)
        bayan_z = np.full(n, -0.5)
        # Synthetic 16-matra teentaal accelerating from 8.0s -> 6.8s per cycle
        true_sams = []
        t = 4.0
        period = 8.0
        while t + period < dur - 1.0:
            true_sams.append(t)
            for m in range(16):
                tm = t + (m / 16.0) * period
                idx = int(round(tm * fps))
                if idx < n:
                    dayan_f[idx] = 2.0
                    if m not in (9, 10, 11):  # khali has no bayan
                        bayan_f[idx] = 4.0 if m == 0 else 2.2
                        bayan_z[idx] = 2.5 if m == 0 else 1.0
            t += period
            period -= 0.12
        feats = {"fps": fps, "dur": dur, "bayan_f": bayan_f, "dayan_f": dayan_f,
                 "bayan_z": bayan_z, "comb": bayan_f + 0.7 * dayan_f}
        sec = {"start": 2.0, "end": 78.0, "taal": "teentaal", "matras": 16, "cycle_s_approx": [8.0, 6.5]}
        # Seeded with just the first 2 taps: should track all remaining accelerating Sams accurately.
        sams = track_section(feats, sec, taps=true_sams[:2])
        got = [s["t"] for s in sams]
        self.assertEqual(len(got), len(true_sams))
        max_err = max(abs(a - b) for a, b in zip(got, true_sams))
        self.assertLess(max_err, 0.12)

    def test_refine_sam_moves_off_pickup_onto_dha_onset(self):
        import tempfile
        from pathlib import Path

        import numpy as np
        import soundfile as sf

        from pipeline.refine_sam import _Tabla, refine_section
        sr = 22050
        dur = 20.0
        rng = np.random.default_rng(0)
        y = 0.002 * rng.standard_normal(int(dur * sr))

        def click(t, amp):  # dry dayan knock (bright, ~15 ms)
            i = int(t * sr)
            n = int(0.015 * sr)
            y[i : i + n] += amp * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.003 * sr))

        def dha(t):  # dayan knock + booming bayan
            click(t, 0.5)
            i = int(t * sr)
            n = int(0.6 * sr)
            y[i : i + n] += 0.6 * np.sin(2 * np.pi * 110 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.25 * sr))

        # Vilambit-like cycles of 4 s (matra 0.25 s scaled so the search window is ~0.65 s).
        dhas = [4.0, 8.0, 12.0, 16.0]
        for t in dhas:
            dha(t)
        click(7.83, 0.12)  # soft pickup 170 ms before the Dha at 8.0
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "no_vocals.wav"
            sf.write(str(wav), y.astype(np.float32), sr)
            tabla = _Tabla(wav)
            sams = [
                {"t": 3.988, "cycle_s": 40.0, "source": "seeded"},  # 12 ms early on the right stroke
                {"t": 7.83, "cycle_s": 40.0, "source": "seeded"},   # on the pickup
                {"t": 12.0, "cycle_s": 40.0, "source": "tap"},
                {"t": 16.4, "cycle_s": 40.0, "source": "seeded"},   # nothing within reach but the Dha
            ]
            out = refine_section(tabla, sams)
        got = [s["t"] for s in out]
        self.assertAlmostEqual(got[0], 4.0, delta=0.006)
        self.assertAlmostEqual(got[1], 8.0, delta=0.006)
        self.assertEqual(out[1]["refine"], "stroke")
        self.assertAlmostEqual(out[1]["t_tracked"], 7.83)
        self.assertAlmostEqual(got[2], 12.0, delta=0.006)
        self.assertAlmostEqual(got[3], 16.0, delta=0.006)

    def test_recover_voice_fills_gaps_only_inside_marked_ranges(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        from pathlib import Path
        from pipeline import corrections
        from pipeline.transcribe import Frame
        sr = 16000
        t = np.arange(int(5.0 * sr)) / sr
        tone = sum(np.sin(2 * np.pi * 68.0 * k * t) / k for k in (1, 2, 3)).astype("float32") * 0.2
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "no_vocals.wav"
            sf.write(wav, tone, sr)
            # Voice frames at 68 Hz except two holes: 2.0-3.0 (marked) and 3.8-4.2 (not marked).
            frames = [Frame(round(x, 2), 68.0, 0.9) for x in np.arange(1.0, 4.6, 0.01)
                      if not (2.0 <= x < 3.0 or 3.8 <= x < 4.2)]
            corr = {"voice_in_accompaniment": [{"start": 1.5, "end": 3.5}]}
            out = corrections.recover_voice(frames, corr, wav)
            new = [f for f in out if f not in frames]
            self.assertGreater(len(new), 60)
            self.assertTrue(all(2.0 <= f.t < 3.0 for f in new))  # the unmarked hole stays empty
            self.assertTrue(all(abs(1200 * np.log2(f.hz / 68.0)) < 30 for f in new))
            self.assertEqual(corrections.recover_voice(frames, {}, wav), frames)
            # Nothing in the accompaniment either: a short hole inside a marked range with the
            # same note on both sides is held across; a different note on one side is not.
            sf.write(wav, np.zeros(int(5.0 * sr), dtype="float32"), sr)
            held = [Frame(round(x, 2), 68.0, 0.9) for x in np.arange(1.0, 4.0, 0.01) if not 2.0 <= x < 2.6]
            out = corrections.recover_voice(held, corr, wav)
            new = [f for f in out if f not in held]
            self.assertTrue(new and all(1.99 < f.t < 2.6 and abs(f.hz - 68.0) < 0.5 for f in new))
            jump = [Frame(f.t, 68.0 if f.t < 2.0 else 102.0, 0.9) for f in held]
            self.assertEqual(corrections.recover_voice(jump, corr, wav), jump)

    def test_tap_replaces_or_adds_one_sam_and_moves_nothing_else(self):
        from pipeline.refine_sam import apply_taps_to
        sams = [{"t": float(t), "cycle_s": 4.0, "corr": 0.5, "taal": "teentaal", "source": "seeded"}
                for t in (10, 14, 18, 26, 30)]
        # 17.8: a tap near the Sam at 18 replaces it; 22.05: fills the gap between 18 and 26.
        out, replaced = apply_taps_to(sams, [(18.0, 17.8), (22.2, 22.05)])
        self.assertEqual([s["t"] for s in out], [10.0, 14.0, 17.8, 22.05, 26.0, 30.0])
        self.assertEqual(replaced, {18.0: 17.8})
        tapped = {s["t"]: s for s in out if s.get("refine") == "listener"}
        self.assertEqual(set(tapped), {17.8, 22.05})
        self.assertEqual(tapped[17.8]["t_tracked"], 18.0)
        self.assertAlmostEqual(out[3]["cycle_s"], 4.25)  # 22.05 - 17.8
        self.assertAlmostEqual(out[4]["cycle_s"], 3.95)  # 26 - 22.05
        self.assertEqual(out[0], sams[0])  # untouched Sams are unchanged

    def test_taps_never_chain_cross_sections_or_reapply(self):
        from pipeline.refine_sam import apply_taps_to
        # Slow ektaal (50 s cycles) up to 100 s, then fast teentaal (6 s cycles) from 104 s.
        secs = [{"start": 0, "end": 100, "taal": "ektaal", "cycle_s_approx": [50, 50]},
                {"start": 104, "end": 140, "taal": "teentaal", "cycle_s_approx": [6, 6]}]
        sams = [{"t": t, "cycle_s": 50.0, "corr": 0.5, "taal": "ektaal", "source": "tap"}
                for t in (0.0, 50.0, 99.0)]
        # Teentaal taps within half an ektaal cycle of 99 s, plus one Sam tapped twice.
        placed = [(110.1, 110.0), (116.1, 116.0), (122.1, 122.0), (127.9, 127.8), (128.2, 128.1)]
        out, replaced = apply_taps_to(sams, placed, secs)
        self.assertEqual(replaced, {})  # the last ektaal Sam survives
        self.assertEqual([s["t"] for s in out], [0.0, 50.0, 99.0, 110.0, 116.0, 122.0, 128.1])
        self.assertTrue(all(s["taal"] == "teentaal" for s in out[3:]))
        self.assertEqual(out[2], sams[2])
        self.assertAlmostEqual(out[4]["cycle_s"], 6.0)
        # The player re-sends the same taps: nothing changes.
        again, rep2 = apply_taps_to(out, placed, secs)
        self.assertEqual(again, out)
        self.assertEqual(rep2, {})
        # A later tap near one of them replaces it, judged against the earlier list only.
        moved, rep3 = apply_taps_to(out, [(116.6, 116.4)], secs)
        self.assertEqual(rep3, {116.0: 116.4})
        self.assertEqual([s["t"] for s in moved], [0.0, 50.0, 99.0, 110.0, 116.4, 122.0, 128.1])
        # A tap a third of a cycle from a Sam moves it (two Sams are never that close).
        third, rep4 = apply_taps_to(moved, [(120.1, 120.0)], secs)
        self.assertEqual(rep4, {122.0: 120.0})
        self.assertEqual([s["t"] for s in third], [0.0, 50.0, 99.0, 110.0, 116.4, 120.0, 128.1])
        # At a boundary (slow section ends 100, fast starts here at 101) a tap can replace the
        # fast section's first Sam; the slow section's last Sam stays.
        edge = [secs[0], {**secs[1], "start": 101}]
        base = [{"t": 50.0, "corr": 0.5, "taal": "ektaal", "source": "seeded"},
                {"t": 99.0, "corr": 0.5, "taal": "ektaal", "source": "seeded"},
                {"t": 102.4, "corr": 0.5, "taal": "teentaal", "source": "seeded"},
                {"t": 108.4, "corr": 0.5, "taal": "teentaal", "source": "seeded"}]
        fixed, rep5 = apply_taps_to(base, [(101.6, 101.5)], edge)
        self.assertEqual([s["t"] for s in fixed], [50.0, 99.0, 101.5, 108.4])
        self.assertEqual(rep5, {102.4: 101.5})
        # Inside a section (6 s cycles) a tap also drops a computer Sam it crowds (< 3 s away).
        mid = [{"t": t, "corr": 0.5, "taal": "teentaal", "source": "seeded"} for t in (109.0, 112.0, 113.5, 119.5)]
        crowd, rep6 = apply_taps_to(mid, [(112.9, 112.8)], secs)
        self.assertEqual([s["t"] for s in crowd], [109.0, 112.8, 119.5])
        self.assertEqual(rep6, {113.5: 112.8, 112.0: 112.8})
        # A last section with no end (runs to the end of the recording).
        open_end = [secs[0], {**secs[1], "end": None}]
        late, _ = apply_taps_to(out, [(200.1, 200.0)], open_end)
        self.assertEqual(late[-1]["taal"], "teentaal")

    def test_sam_anchor_merge(self):
        from pipeline.track_sam import _merge_anchors
        # New tap at 383.3 overrides old anchor at 383.95 (within 2s); distant anchor kept.
        merged = _merge_anchors([100.0, 383.95], [383.31, 804.0], tol_s=2.0)
        self.assertEqual(merged, [100.0, 383.31, 804.0])

    def test_tap_the_listener_rejected_is_never_applied(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        import pipeline.refine_sam as rs
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "x"
            d.mkdir()
            sams = [{"t": float(t), "cycle_s": 4.0, "corr": 0.5, "taal": "teentaal", "source": "seeded"} for t in (10, 14, 18)]
            # 14.3 was a stray key press the listener rejected; 17.8 is a real tap.
            (d / "sam.json").write_text(json.dumps({"sams": sams, "rejected_taps": [14.3]}))
            (d / "sam_taps.json").write_text(json.dumps([14.3, 17.8]))
            with mock.patch.object(rs, "DATA", Path(tmp)), mock.patch.object(rs, "_Tabla"), \
                 mock.patch.object(rs, "place_tap", lambda tabla, t: t):
                got = rs.apply_taps("x")
            out = json.loads((d / "sam.json").read_text())
        self.assertEqual([s["t"] for s in out["sams"]], [10.0, 14.0, 17.8])
        self.assertEqual(got["replaced"], {18.0: 17.8})

    def test_sam_outlier_filter_drops_off_phase_taps(self):
        import numpy as np
        from pipeline.track_sam import filter_outlier_anchors
        # 6.0s cycles at 10, 16, 22, 28, [32.5, 38.5 = 4-matra early outliers!], 52, 58, 64
        p_ts = np.array([0.0, 80.0])
        p_vals = np.array([6.0, 6.0])
        anchors = [10.0, 16.0, 22.0, 28.0, 32.5, 38.5, 52.0, 58.0, 64.0]
        kept, rejected = filter_outlier_anchors(anchors, p_ts, p_vals)
        self.assertEqual(kept, [10.0, 16.0, 22.0, 28.0, 52.0, 58.0, 64.0])
        self.assertEqual(rejected, [32.5, 38.5])
        # Distant valid tap clusters (~80 cycles apart) must both survive small 0.6% period_curve bias.
        p_ts_long = np.array([0.0, 900.0])
        p_vals_long = np.array([7.95, 7.95])  # true period is 8.0s (~0.6% bias -> 0.5 cycle error over 80 cycles)
        early = [32.0 + i * 8.0 for i in range(5)]
        late = [672.0 + i * 8.0 for i in range(5)]
        kept_long, rej_long = filter_outlier_anchors(early + late, p_ts_long, p_vals_long)
        self.assertEqual(kept_long, early + late)
        self.assertEqual(rej_long, [])

    def test_sam_period_curve_preserves_slow_vilambit_opening(self):
        import numpy as np
        from pipeline.track_sam import estimate_period_curve
        # Synthetic accelerating vilambit (28s -> 20s over 400s): opening period must stay near ~28s,
        # not be dragged down by zero-padded medfilt boundary artifacts.
        fps = 50.0
        dur = 420.0
        comb = np.zeros(int(dur * fps), dtype=np.float64)
        t = 10.0
        period = 28.0
        while t + period < dur - 5.0:
            # Asymmetric 12-matra Ektaal-like theka accents (Sam + Bhari, silent Khali on 3,4,7,8)
            weights = [5.0, 1.0, 0.2, 0.2, 2.2, 1.2, 0.2, 0.2, 1.6, 2.4, 2.8, 1.2]
            for m, w in enumerate(weights):
                idx = int(round((t + (m / 12.0) * period) * fps))
                if idx < len(comb):
                    comb[idx] = w
            t += period
            period = max(20.0, period - 0.55)
        feats = {"fps": fps, "dur": dur, "comb": comb}
        ts, ps = estimate_period_curve(feats, 10.0, 410.0, [29.0, 20.0], matras=12)
        self.assertGreater(float(ps[0]), 26.0)
        self.assertLess(float(ps[-1]), 22.5)

    def test_sam_long_bridge_recovers_true_cycle_count(self):
        import numpy as np
        from pipeline.track_sam import track_section
        # 20 cycles of 3.2s Ektaal bridged between anchor #0 and anchor #20.
        fps = 50.0
        dur = 90.0
        n = int(dur * fps)
        bayan_f = np.zeros(n); dayan_f = np.zeros(n); bayan_z = np.zeros(n)
        true_sams = [4.0 + i * 3.2 for i in range(25)]
        weights = [4.5, 1.0, 0.2, 0.2, 2.0, 1.0, 0.2, 0.2, 1.8, 2.2, 2.5, 1.0]
        for st in true_sams:
            for m, w in enumerate(weights):
                idx = int(round((st + (m / 12.0) * 3.2) * fps))
                if idx < n:
                    bayan_f[idx] = w
                    dayan_f[idx] = 1.5
                    bayan_z[idx] = w - 1.2
        feats = {"fps": fps, "dur": dur, "bayan_f": bayan_f, "dayan_f": dayan_f,
                 "bayan_z": bayan_z, "comb": bayan_f + 0.7 * dayan_f}
        sec = {"start": 2.0, "end": 86.0, "taal": "ektaal", "matras": 12, "cycle_s_approx": [3.5, 2.9]}
        sams = track_section(feats, sec, taps=[true_sams[0], true_sams[1], true_sams[20], true_sams[21]])
        got = [s["t"] for s in sams]
        for ts in true_sams[:22]:
            err = min(abs(g - ts) for g in got)
            self.assertLess(err, 0.12)

    def test_serve_detects_only_genuinely_new_feedback(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location("player_serve", Path("player/serve.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        old = [{"start": 10.0, "end": 12.0, "text": "historical"}]
        added = old + [{"id": "a1", "start": 20.0, "end": 22.0, "text": "extra sa", "status": "new"}]
        self.assertTrue(mod.has_new_feedback(old, added))
        # Re-saving identical list or deleting a historical item should NOT re-trigger.
        self.assertFalse(mod.has_new_feedback(added, added))
        self.assertFalse(mod.has_new_feedback(added, [added[1]]))
        # Marking an item applied should NOT re-trigger.
        applied = [old[0], {**added[1], "status": "applied", "resolution": "fixed"}]
        self.assertFalse(mod.has_new_feedback(added, applied))

    def test_syllable_onset_splitting_and_detection(self):
        import tempfile
        from pathlib import Path
        import numpy as np, soundfile as sf
        from pipeline.transcribe import Note, detect_syllable_onsets, split_on_onsets

        # 1) split_on_onsets splits a held note at interior onsets, marks onset=True, clears glide,
        # ignores onsets too close to edges, and leaves flagged notes untouched.
        n_held = Note(1.0, 0.80, 220.0, 0.8, 0.0, "S", 0, "S", 1.0, glide=0.05)
        n_flag = Note(2.0, 0.80, 440.0, 0.8, 0.0, "S", 1, "S'", 1.0, flag="range")
        got = split_on_onsets([n_held, n_flag], [1.03, 1.35, 1.60, 2.40], min_part=0.07)
        live = [x for x in got if x.flag is None]
        self.assertEqual([(x.t, x.dur, x.onset, x.glide) for x in live], [
            (1.0, 0.35, False, 0.05),
            (1.35, 0.25, True, None),
            (1.6, 0.2, True, None),
        ])
        self.assertEqual(len([x for x in got if x.flag == "range"]), 1)

        # 2) detect_syllable_onsets finds a clear consonant dip + attack and stays silent on a steady vowel.
        sr = 16000
        t = np.arange(0, 1.6, 1.0 / sr)
        tone = 0.4 * (np.sin(2 * np.pi * 300 * t) + 0.5 * np.sin(2 * np.pi * 600 * t) + 0.3 * np.sin(2 * np.pi * 900 * t))
        # Dip around 0.80s (30ms closure) then sharp attack back to full vowel
        env = np.where((t >= 0.77) & (t < 0.81), 0.05, 1.0)
        with tempfile.TemporaryDirectory() as td:
            wav_split = Path(td) / "split.wav"
            wav_steady = Path(td) / "steady.wav"
            sf.write(wav_split, tone * env, sr)
            sf.write(wav_steady, tone, sr)
            on_split = detect_syllable_onsets(wav_split)
            on_steady = detect_syllable_onsets(wav_steady)
        self.assertTrue(any(0.78 <= x <= 0.86 for x in on_split), on_split)
        self.assertEqual(on_steady, [])

    def test_find_mukhda_recovers_cycle_period_and_pins_sam_phase(self):
        import numpy as np
        from pipeline.find_mukhda import estimate_cycle_period, find_mukhda_matches, snap_mukhda_to_sam

        # Synthetic 150 s section with a recurring 4 s melodic mukhda every 20 s (at 10, 30, 50, 70, 90, 110, 130)
        dt = 0.1
        n = 1500
        cents = np.full(n, 0.0)
        voiced = np.ones(n, dtype=bool)
        # Non-repeating background variation + distinct 4 s mukhda contour [0..900c] every 20 s
        rng = np.random.default_rng(42)
        cents = rng.uniform(100, 500, size=n)
        motif = np.concatenate([np.full(10, 100.0), np.full(10, 400.0), np.full(10, 900.0), np.full(10, 0.0)])
        m_starts = [10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0]
        for ms in m_starts:
            idx = int(ms / dt)
            cents[idx : idx + len(motif)] = motif

        found = find_mukhda_matches(cents, voiced, dt, 0.0, 150.0, win_s=4.0, min_sep_s=12.0, search_intro_s=40.0)
        self.assertIsNotNone(found)
        self.assertGreaterEqual(len(found["matches"]), 6)
        T = estimate_cycle_period(found["matches"], 10.0, 35.0)
        self.assertAlmostEqual(T, 20.0, delta=0.3)

        # Synthetic tabla Dha spikes right at mukhda_start + 3.0s (Sam)
        fps = 50.0
        nf = int(150 * fps)
        bayan_z = np.zeros(nf)
        comb = np.zeros(nf)
        for ms in m_starts:
            k = int(round((ms + 3.0) * fps))
            bayan_z[k - 1 : k + 2] = 5.0
            comb[k - 1 : k + 2] = 6.0
        feats = {"fps": fps, "bayan_z": bayan_z, "comb": comb}
        delta, snapped = snap_mukhda_to_sam(found["matches"], feats, 4.0, T)
        # Blind snap should land within 0.2s of true Sam (ms + 3.0)
        self.assertTrue(all(any(abs(s - (ms + 3.0)) < 0.2 for ms in m_starts) for s in snapped), snapped)
        # 1-tap phase pin at 33.0s should lock all mukhda matches to ms + 3.0s
        _, pinned = snap_mukhda_to_sam(found["matches"], feats, 4.0, T, seed_tap=33.0)
        self.assertTrue(all(any(abs(s - (ms + 3.0)) < 0.2 for ms in m_starts) for s in pinned), pinned)
        # Distant seed_tap (not overlapping any mukhda match) must NOT produce a giant multi-cycle delta.
        d_far, far_snapped = snap_mukhda_to_sam(found["matches"], feats, 4.0, T, seed_tap=500.0)
        self.assertTrue(-1.5 <= d_far <= 5.5, d_far)
        self.assertTrue(all(any(abs(s - (ms + 3.0)) < 0.2 for ms in m_starts) for s in far_snapped), far_snapped)

    def test_multi_raga_absorb_wavers_and_passing(self):
        from pipeline.transcribe import Note, absorb_passing, absorb_wavers

        # Section 1 [0..50s]: gujari-todi (P is OUT of raga -> short P between M+ and d is absorbed)
        # Section 2 [50..100s]: abiri-todi (P is IN raga -> short P between M and d is KEPT)
        sections = [
            {"start": 0.0, "end": 50.0, "raga": "gujari-todi"},
            {"start": 50.0, "end": 100.0, "raga": "abiri-todi"},
        ]
        notes = [
            # In gujari-todi: M+ -> short P -> d (passing)
            Note(10.0, 0.30, 195.0, 0.9, 0.0, "M+", 0, "M+", 1.0),
            Note(10.30, 0.05, 206.0, 0.9, 0.0, "P", 0, "P", 1.0),
            Note(10.35, 0.30, 218.0, 0.9, 0.0, "d", 0, "d", 1.0),
            # In gujari-todi: d -> short P (sharp, cents_off > 0) -> d (waver)
            Note(20.0, 0.30, 218.0, 0.9, 0.0, "d", 0, "d", 1.0),
            Note(20.30, 0.04, 208.0, 0.9, 25.0, "P", 0, "P", 1.0),
            Note(20.34, 0.30, 218.0, 0.9, 0.0, "d", 0, "d", 1.0),
            # In abiri-todi: M -> short P -> d (P is IN raga -> must NOT be absorbed)
            Note(60.0, 0.30, 183.0, 0.9, 0.0, "M", 0, "M", 1.0),
            Note(60.30, 0.05, 206.0, 0.9, 0.0, "P", 0, "P", 1.0),
            Note(60.35, 0.30, 218.0, 0.9, 0.0, "d", 0, "d", 1.0),
        ]
        out = absorb_passing(absorb_wavers(notes, None, raga_sections=sections), None, raga_sections=sections)
        kept = [(n.t, n.swara) for n in out if n.flag is None]
        flags = [(n.t, n.swara, n.flag) for n in out if n.flag is not None]
        self.assertIn((10.30, "P", "passing"), flags)
        self.assertIn((20.30, "P", "waver"), flags)
        self.assertIn((60.30, "P"), kept)

    def test_expression_analyzer_detectors(self):
        import numpy as np
        from pipeline.analyze_performance import (
            detect_andolans,
            detect_gamaks,
            detect_meends,
            detect_pakads,
            detect_phases,
            detect_tihais,
        )

        step = 0.01
        # 1. Meend (smooth 500c glide over 0.6s)
        t_m = np.arange(0.0, 0.80, step)
        c_m = np.linspace(0.0, 500.0, t_m.size)
        # 2. Andolan (2.8 Hz, 56c peak-to-peak on komal Ga in Miyan ki Todi)
        t_a = np.arange(0.0, 1.30, step)
        c_a = 300.0 + 28.0 * np.sin(2 * np.pi * 2.8 * t_a)
        # 3. Gamak (6.2 Hz, 180c peak-to-peak with strong voice)
        t_g = np.arange(0.0, 1.10, step)
        c_g = 500.0 + 90.0 * np.sin(2 * np.pi * 6.2 * t_g)
        # 4. Tihai (3 identical 1.5s melodic motifs resolving on Sam at 20.0s)
        t_u = np.arange(0.0, 1.50, step)
        motif = 200.0 + 260.0 * np.sin(2 * np.pi * t_u / 1.50) + 90.0 * np.cos(4 * np.pi * t_u / 1.50)
        c_tihai = np.concatenate([motif, motif, motif])

        contour = {
            "step": step,
            "runs": [
                [1.0, c_m.tolist()],
                [5.0, c_a.tolist()],
                [10.0, c_g.tolist()],
                [15.65, c_tihai.tolist()],
            ],
        }
        perf = {"raga": "todi", "swara_positions": {"S": 0, "r": 100, "g": 300, "M+": 600, "P": 700, "d": 800, "N": 1100}}
        notes_a = [{"t": 4.9, "dur": 1.5, "swara": "g", "octave": 0}]
        env_arr = np.full(1200, 0.85, dtype=np.float32)

        meends = detect_meends(contour)
        self.assertTrue(any(m["dir"] == "up" and 0.8 <= m["start"] <= 1.3 for m in meends), meends)

        andolans = detect_andolans(contour, notes_a, perf)
        self.assertTrue(any(a["swara"] == "g" and 4.8 <= a["start"] <= 5.5 for a in andolans), andolans)

        gamaks = detect_gamaks(contour, env_arr, 0.02)
        self.assertTrue(any(9.8 <= g["start"] <= 10.5 for g in gamaks), gamaks)

        tihais = detect_tihais(contour, env_arr, 0.02, [20.0], 24.0)
        self.assertEqual(len(tihais), 1, tihais)
        self.assertAlmostEqual(tihais[0]["period_s"], 1.5, delta=0.1)

        # 5. Pakad (Miyan ki Todi signature r-g-r-g-r-S)
        pakad_notes = [
            {"t": 1.0 + i * 0.25, "dur": 0.22, "swara": sw, "octave": 0}
            for i, sw in enumerate(["r", "g", "r", "g", "r", "S"])
        ]
        pakads = detect_pakads(pakad_notes, perf)
        self.assertEqual(len(pakads), 1, pakads)
        self.assertEqual(pakads[0]["phrase"], "r-g-r-g-r-S")

        # 6. Macro phases: alap, sargam, taar, taan
        p_notes = []
        # 1..8s Alap
        for s in range(1, 8):
            p_notes.append({"t": float(s), "dur": 0.8, "swara": "g", "octave": 0})
        # 12..19s Sargam
        for s in range(12, 19):
            for k in range(8):
                p_notes.append({"t": s + k * 0.11, "dur": 0.09, "swara": "r", "octave": 0})
        # 22..28s Taar Saptak
        for s in range(22, 28):
            p_notes.append({"t": float(s), "dur": 0.85, "swara": "S", "octave": 1})
        # 31..40s Taan (fast wide span, no consonants)
        sws = ["S", "r", "g", "M+", "P", "d", "N", "S", "N", "d", "P", "M+"]
        for s in range(31, 40):
            for k, sw in enumerate(sws):
                p_notes.append({"t": s + k * 0.08, "dur": 0.07, "swara": sw, "octave": 0})
        n_sec = 42
        ph = {
            "sargam_pulses": np.zeros(n_sec, dtype=np.float32),
            "other_pulses": np.zeros(n_sec, dtype=np.float32),
            "match_pulses": np.zeros(n_sec, dtype=np.float32),
            "vowel_a_frac": np.zeros(n_sec, dtype=np.float32),
        }
        ph["sargam_pulses"][12:19] = 2.0
        ph["match_pulses"][12:19] = 1.0
        phases = detect_phases(
            {**perf, "notes": p_notes},
            sams=[10.0, 20.0, 30.0],
            taal_sections=[{"start": 10.0, "end": 42.0}],
            phonetic=ph,
            duration=42.0,
        )
        types = {p["type"] for p in phases}
        self.assertTrue({"alap", "sargam", "taar", "taan"}.issubset(types), phases)

        # Automated bandish word spans suppress Sargam right on the sung words.
        phases_w = detect_phases(
            {**perf, "notes": p_notes},
            sams=[10.0, 20.0, 30.0],
            taal_sections=[{"start": 10.0, "end": 42.0}],
            phonetic=ph,
            duration=42.0,
            bandish_words=[(12.0, 19.0)],
        )
        self.assertFalse(any(p["type"] == "sargam" for p in phases_w), phases_w)
        self.assertTrue({"alap", "taar", "taan"}.issubset({p["type"] for p in phases_w}), phases_w)

        # A long held Taar Sa note spans multiple 1-second bins and must register as Taar Saptak.
        held_notes = [
            {"t": 12.0, "dur": 4.7, "swara": "S", "octave": 1},
            {"t": 17.0, "dur": 1.5, "swara": "S", "octave": 1},
        ]
        ph_empty = {k: np.zeros(24, dtype=np.float32) for k in ph}
        held_phases = detect_phases(
            {**perf, "notes": held_notes},
            sams=[10.0],
            taal_sections=[{"start": 10.0, "end": 24.0}],
            phonetic=ph_empty,
            duration=24.0,
        )
        self.assertTrue(
            any(p["type"] == "taar" and p["start"] <= 13.0 and p["end"] >= 16.0 for p in held_phases),
            held_phases,
        )

    def test_zero_override_3mod_sargam_tihai_and_rhythm_alap(self) -> None:
        import numpy as np
        from pipeline.analyze_performance import (
            detect_phases,
            detect_tihais,
            extract_contour_features,
            extract_phonetic_features,
            extract_rhythm_features,
        )
        from pipeline.rhythm_roll import KIND_DHA_DHIN

        # 1. Pitch-synchronized slow Sargam (3.5 notes/s) vs unsynchronized bandish words
        dur = 50.0
        fps = 50.0
        T = int(dur * fps)
        labels = ["-", "a", "e", "i", "o", "u", "s", "r", "g", "m", "p", "d", "n", "h", "j", "v"]
        idx_of = {c: i for i, c in enumerate(labels)}
        lp = np.full((T, len(labels)), -12.0, dtype=np.float32)
        lp[:, 0] = -0.05  # mostly blank

        # Build continuous contour: 0-10s slow alap, 12-30s slow Sargam (3.3 notes/s), 32-48s bandish words
        sw_seq = ["S", "r", "g", "M", "P", "d", "n"]
        sw_c = {"S": 0.0, "r": 100.0, "g": 300.0, "M": 500.0, "P": 700.0, "d": 800.0, "n": 1000.0}
        sw_char = {"S": "s", "r": "r", "g": "g", "M": "m", "P": "p", "d": "d", "n": "n"}
        c_step = 0.01
        c_arr = np.zeros(int(dur / c_step), dtype=np.float64)
        for k in range(int(dur / 0.30)):
            sw = sw_seq[k % len(sw_seq)]
            i0 = int(round(k * 0.30 / c_step))
            i1 = min(c_arr.size, int(round((k + 1) * 0.30 / c_step)))
            c_arr[i0:i1] = sw_c[sw]
            t_on = k * 0.30
            f0 = int(round((t_on - 0.04) * fps))
            if 12.0 <= t_on < 30.0 and 0 <= f0 < T - 5:
                # Pitch-synchronized swara consonant + open 'a' vowel
                cid = idx_of[sw_char[sw]]
                lp[f0 : f0 + 3, 0] = -2.5
                lp[f0 : f0 + 3, cid] = -0.15
                lp[f0 + 3 : f0 + 6, 0] = -2.0
                lp[f0 + 3 : f0 + 6, idx_of["a"]] = -0.2
            elif 32.0 <= t_on < 48.0 and 0 <= f0 < T - 5:
                # Bandish words: same {s,r,g,m,p,d,n} consonants on WRONG swara + o/u & h/j
                wrong_sw = sw_seq[(k + 3) % len(sw_seq)]
                cid = idx_of[sw_char[wrong_sw]] if (k % 2 == 0) else idx_of["h"]
                lp[f0 : f0 + 3, 0] = -2.5
                lp[f0 : f0 + 3, cid] = -0.15
                lp[f0 + 3 : f0 + 6, 0] = -2.0
                lp[f0 + 3 : f0 + 6, idx_of["o"]] = -0.2

        perf = {"raga": "todi", "swara_positions": sw_c, "contour": {"step": c_step, "runs": [[0.0, c_arr.tolist()]]}}
        pr = {"log_probs": lp, "fps": fps, "labels": labels, "vocal_rms": np.full(T, 0.1, dtype=np.float32)}
        # Rhythm roll: silent tabla 0-10s (Alap), steady resonant Dha strokes 10-50s (metered)
        rfps = 100.0
        n_r = int(dur * rfps)
        dha_sc = np.zeros(n_r, dtype=np.float32)
        dha_sc[int(10 * rfps) :] = 0.6
        st_t = np.arange(10.5, 49.5, 1.0, dtype=np.float64)
        rr = {
            "fps": rfps,
            "dha_score": dha_sc,
            "dayan_flux": dha_sc,
            "perc_energy": dha_sc,
            "stroke_t": st_t,
            "stroke_kind": np.full(st_t.size, KIND_DHA_DHIN, dtype=np.int8),
        }
        sams = [{"t": float(t), "cycle_s": 10.0, "taal": "jhaptaal"} for t in (11.0, 21.0, 31.0, 41.0)]
        cf = extract_contour_features(perf, dur, phonetic_fps=fps)
        pf = extract_phonetic_features(pr, cf["sw_gi_grid"], dur, sams=[s["t"] for s in sams])
        rf = extract_rhythm_features(rr, sams, [], dur)
        phases = detect_phases(perf, sams, [], pf, dur, rhythm=rf, contour_feat=cf)

        self.assertTrue(any(p["type"] == "alap" and p["end"] <= 12.0 for p in phases), phases)
        self.assertTrue(any(p["type"] == "sargam" and p["start"] <= 15.0 and p["end"] >= 26.0 for p in phases), phases)
        # Bandish stretch 32-48s must NOT be falsely labeled Sargam even with zero corrections.json["sahitya"]!
        self.assertFalse(any(p["type"] == "sargam" and p["end"] > 34.0 for p in phases), phases)

        # 2. Automated phonetic bol-tihai detection (flat pitch, 3-fold repeating bol ending on Sam)
        lp_t = np.full((int(25.0 * fps), len(labels)), -12.0, dtype=np.float32)
        lp_t[:, 0] = -0.05
        # Put a distinctive 3-fold 1.5s bol pattern ('m-a-u-l-a') ending at t_sam = 20.0s
        pat = ["m", "a", "o", "r", "a", "j", "a", "n", "e"]
        for rep in range(3):
            base = 20.15 - 3 * 1.5 + rep * 1.5
            for idx_ch, ch in enumerate(pat):
                f = int(round((base + idx_ch * 0.14) * fps))
                if 0 <= f < lp_t.shape[0] - 3:
                    lp_t[f : f + 3, 0] = -3.0
                    lp_t[f : f + 3, idx_of[ch]] = -0.1
        pr_t = {"log_probs": lp_t, "fps": fps, "labels": labels, "vocal_rms": np.full(lp_t.shape[0], 0.15, dtype=np.float32)}
        flat_contour = {"step": 0.01, "runs": [[0.0, [0.0] * 2500]]}
        tihais = detect_tihais(flat_contour, np.full(1250, 0.8, dtype=np.float32), 0.02, [{"t": 20.0, "cycle_s": 8.0}], 25.0, phonetic_roll=pr_t)
        self.assertEqual(len(tihais), 1, tihais)
        self.assertIn("phonetic", tihais[0]["modalities"])
        self.assertAlmostEqual(tihais[0]["period_s"], 1.5, delta=0.1)

    def test_confidence_gated_phase_specialization(self) -> None:
        import numpy as np
        from pipeline.analyze_performance import specialize_phases

        n_sec = 80
        cf = {
            "voiced_s": np.full(n_sec, 0.9, dtype=np.float32),
            "vel_c": np.full(n_sec, 600.0, dtype=np.float32),
            "trans_cnt": np.full(n_sec, 5.0, dtype=np.float32),
            "min_c": np.full(n_sec, 0.0, dtype=np.float32),
            "max_c": np.full(n_sec, 500.0, dtype=np.float32),
        }
        # 5-12s: slow sargam (must stay 'sargam')
        # 15-22s: fast wide sargam (must promote to 'sargam_taan')
        cf["vel_c"][15:22] = 2800.0
        cf["trans_cnt"][15:22] = 9.0
        cf["max_c"][15:22] = 1400.0
        # 25-32s: gamak taan (heavy gamak overlap)
        cf["vel_c"][25:32] = 2600.0
        cf["max_c"][25:32] = 1200.0
        # 35-42s: bol taan (high consonants + bandish o/u vowels)
        cf["vel_c"][35:42] = 2600.0
        cf["max_c"][35:42] = 1200.0
        # 45-52s: pure aakaar taan (low consonants -> must stay 'taan')
        cf["vel_c"][45:52] = 2800.0
        cf["max_c"][45:52] = 1300.0

        ph = {
            "has_roll": np.array(1, dtype=np.int8),
            "sargam_pulses": np.zeros(n_sec, dtype=np.float32),
            "other_pulses": np.zeros(n_sec, dtype=np.float32),
            "cons_rate": np.full(n_sec, 0.5, dtype=np.float32),
            "ou_vowel_frac": np.zeros(n_sec, dtype=np.float32),
            "hard_other_frac": np.zeros(n_sec, dtype=np.float32),
            "mukhda_sim": np.zeros(n_sec, dtype=np.float32),
        }
        # Bol-taan phonetics on 35-42s
        ph["sargam_pulses"][35:42] = 1.2
        ph["other_pulses"][35:42] = 1.0
        ph["cons_rate"][35:42] = 2.8
        ph["ou_vowel_frac"][35:42] = 0.16
        ph["hard_other_frac"][35:42] = 0.30
        # Sustained Bandish statement on 60-66s inside a 55-75s Vistar
        ph["cons_rate"][60:66] = 1.8

        coarse = [
            {"start": 5.0, "end": 12.0, "type": "sargam", "label": "Sargam", "conf": 0.9},
            {"start": 15.0, "end": 22.0, "type": "sargam", "label": "Sargam", "conf": 0.92},
            {"start": 25.0, "end": 32.0, "type": "taan", "label": "Taan", "conf": 0.88},
            {"start": 35.0, "end": 42.0, "type": "taan", "label": "Taan", "conf": 0.86},
            {"start": 45.0, "end": 52.0, "type": "taan", "label": "Taan", "conf": 0.90},
            {"start": 55.0, "end": 75.0, "type": "vistar", "label": "Vistar", "conf": 0.85},
        ]
        gamaks = [{"start": 26.0, "end": 29.5, "depth_c": 210}]
        spec = specialize_phases(coarse, cf, ph, gamaks, bandish_words=[(60.0, 66.0, 0.52)])
        by_start = {int(p["start"]): p for p in spec}

        self.assertEqual(by_start[5]["type"], "sargam")
        self.assertEqual(by_start[15]["type"], "sargam_taan")
        self.assertEqual(by_start[15]["parent"], "sargam")
        self.assertEqual(by_start[25]["type"], "gamak_taan")
        self.assertEqual(by_start[25]["parent"], "taan")
        self.assertEqual(by_start[35]["type"], "bol_taan")
        self.assertEqual(by_start[35]["parent"], "taan")
        self.assertEqual(by_start[45]["type"], "taan")
        self.assertTrue(any(p["type"] == "bandish" and p["start"] == 60.0 and p["end"] == 66.0 for p in spec), spec)

    def test_utterance_roll_segments_and_classifies(self) -> None:
        import json
        import tempfile
        import numpy as np
        from pathlib import Path
        from pipeline.utterance_roll import build_utterance_roll

        fps = 50.0
        dur = 44.0
        T = int(dur * fps)
        labels = ["-", "a", "e", "i", "o", "u", "s", "r", "g", "m", "p", "d", "n", "h", "j", "v", "b"]
        idx_of = {c: i for i, c in enumerate(labels)}
        lp = np.full((T, len(labels)), -12.0, dtype=np.float32)
        lp[:, 0] = -0.05

        sw_c = {"S": 0.0, "r": 100.0, "g": 300.0, "M": 500.0, "P": 700.0, "d": 800.0, "n": 1000.0}
        sw_seq = ["S", "r", "g", "M", "P", "d", "n"]
        sw_ch = {"S": "s", "r": "r", "g": "g", "M": "m", "P": "p", "d": "d", "n": "n"}
        c_step = 0.01
        runs = []
        notes = []

        # 3 repeating bol utterances (mukhda 'm-a-n-s-a-m-a-j-h-b-o') ending near Sams 10, 20, 30
        bol_pat = ["m", "a", "n", "s", "a", "m", "a", "j", "h", "b", "o"]
        for t_sam in (10.0, 20.0, 30.0):
            t0, t1 = t_sam - 3.2, t_sam + 0.1
            runs.append([t0, [300.0] * int(round((t1 - t0) / c_step))])
            notes.append({"t": t0, "dur": t1 - t0, "swara": "g", "octave": 0, "hz": 240.0})
            for k, ch in enumerate(bol_pat):
                f = int(round((t0 + 0.2 + k * 0.25) * fps))
                lp[f : f + 3, 0] = -3.0
                lp[f : f + 3, idx_of[ch]] = -0.1

        # 1 sargam utterance at 33.0-37.5s (pitch-synchronized swaras)
        c_sarg = []
        for k in range(15):
            sw = sw_seq[k % len(sw_seq)]
            t_n = 33.0 + k * 0.30
            c_sarg.extend([sw_c[sw]] * 30)
            notes.append({"t": t_n, "dur": 0.28, "swara": sw, "octave": 0, "hz": 200.0})
            f = int(round((t_n - 0.04) * fps))
            lp[f : f + 3, 0] = -3.0
            lp[f : f + 3, idx_of[sw_ch[sw]]] = -0.1
            lp[f + 3 : f + 6, 0] = -2.0
            lp[f + 3 : f + 6, idx_of["a"]] = -0.2
        runs.append([33.0, c_sarg])

        # 1 pure aakaar utterance at 39.0-42.0s (open 'a' only)
        runs.append([39.0, [500.0] * 300])
        notes.append({"t": 39.0, "dur": 3.0, "swara": "M", "octave": 0, "hz": 260.0})
        for f in range(int(39.2 * fps), int(41.8 * fps), 4):
            lp[f : f + 2, 0] = -1.5
            lp[f : f + 2, idx_of["a"]] = -0.25

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            slug = "demo-utt"
            d = data_dir / slug
            (d / "work").mkdir(parents=True)
            (d / "performance.json").write_text(json.dumps({
                "raga": "todi",
                "sa_hz": 200.0,
                "swara_positions": sw_c,
                "notes": notes,
                "contour": {"step": c_step, "runs": runs},
            }))
            (d / "sam.json").write_text(json.dumps({
                "sams": [{"t": 10.0, "cycle_s": 10.0}, {"t": 20.0, "cycle_s": 10.0}, {"t": 30.0, "cycle_s": 10.0}]
            }))
            # Create dummy vocals.wav and matching phonetic_roll.npz cache
            wav_p = d / "work" / "vocals.wav"
            wav_p.write_bytes(b"RIFF")
            st = wav_p.stat()
            np.savez_compressed(
                d / "work" / "phonetic_roll.npz",
                wav_mtime=np.float64(st.st_mtime),
                wav_size=np.int64(st.st_size),
                dur=np.float64(dur),
                fps=np.float64(fps),
                labels=np.array(labels, dtype="<U4"),
                log_probs=lp.astype(np.float16),
                vocal_rms=np.full(T, 0.12, dtype=np.float32),
                speech_act=np.clip(1.0 - np.exp(lp[:, 0]), 0.0, 1.0).astype(np.float32),
                utterances=np.zeros((0, 2), dtype=np.float32),
            )
            res = build_utterance_roll(slug, data_dir=data_dir)
            self.assertTrue((d / "work" / "utterance_roll.json").is_file())
            self.assertEqual(res["stats"]["utterances"], 5)
            modes = [u["mode"] for u in res["utterances"]]
            self.assertEqual(modes[:3], ["bol", "bol", "bol"], res["utterances"])
            self.assertEqual(modes[3], "sargam", res["utterances"][3])
            self.assertEqual(modes[4], "aakaar", res["utterances"][4])
            self.assertNotIn("clusters", res)

    def test_layer2_utterance_priors_enable_bol_alap_without_clustering(self) -> None:
        import numpy as np
        from pipeline.analyze_performance import extract_utterance_priors, specialize_phases

        dur = 50.0
        n_sec = int(dur)
        ur = {
            "utterances": [
                # Sustained Bol-Alap utterance (12-18s)
                {"start": 12.0, "end": 18.0, "mode": "bol", "mode_conf": 0.84,
                 "phonetic_metrics": {"sync": 0.92, "s_share": 0.50, "cons_s": 2.1, "ou": 0.11}},
                # Pure aakaar utterance (28-36s) -> must remain Vistar
                {"start": 28.0, "end": 36.0, "mode": "aakaar", "mode_conf": 0.90,
                 "phonetic_metrics": {"sync": 1.0, "s_share": 0.5, "cons_s": 0.6, "ou": 0.02}},
            ]
        }
        up = extract_utterance_priors(ur, dur)
        self.assertEqual(int(up["has_l2"]), 1)
        self.assertTrue(up["utt_edge"][12])
        self.assertNotIn("utt_bandish_cl", up)
        self.assertGreaterEqual(float(up["utt_bol_alap"][14]), 0.80)
        self.assertEqual(float(up["utt_bol_alap"][32]), 0.0)

        cf = {
            "voiced_s": np.full(n_sec, 0.9, dtype=np.float32),
            "vel_c": np.full(n_sec, 650.0, dtype=np.float32),
            "trans_cnt": np.full(n_sec, 4.5, dtype=np.float32),
            "min_c": np.full(n_sec, 0.0, dtype=np.float32),
            "max_c": np.full(n_sec, 500.0, dtype=np.float32),
        }
        ph = {
            "has_roll": np.array(1, dtype=np.int8),
            "sargam_pulses": np.zeros(n_sec, dtype=np.float32),
            "other_pulses": np.zeros(n_sec, dtype=np.float32),
            "cons_rate": np.full(n_sec, 1.8, dtype=np.float32),
            "ou_vowel_frac": np.zeros(n_sec, dtype=np.float32),
            "hard_other_frac": np.zeros(n_sec, dtype=np.float32),
            "mukhda_sim": np.zeros(n_sec, dtype=np.float32),
        }
        coarse = [{"start": 0.0, "end": 50.0, "type": "vistar", "label": "Vistar", "conf": 0.9}]
        spec = specialize_phases(coarse, cf, ph, [], utterance_priors=up)
        self.assertFalse(any(p["type"] == "bandish" for p in spec), spec)
        self.assertTrue(any(p["type"] == "bol_alap" and p["start"] == 12.0 and p["end"] == 18.0 for p in spec), spec)
        self.assertTrue(any(p["type"] == "vistar" and p["start"] <= 28.0 and p["end"] >= 36.0 for p in spec), spec)

    def test_analyze_recording_ignores_manual_phase_overrides_and_works_after_phase_notes(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from pipeline.analyze_performance import analyze_recording

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            slug = "demo-track"
            d = data_dir / slug
            d.mkdir()
            (d / "performance.json").write_text(json.dumps({
                "raga": "yaman",
                "sa_hz": 135.0,
                "notes": [{"t": 1.0, "dur": 4.0, "hz": 135.0, "swara": "S", "octave": 0}],
                "contour": {"step": 0.01, "runs": [[1.0, [0.0] * 400]]},
                "phase_notes": {"types": ["taan", "sargam"]},
            }))
            existing_phases = [{"start": 10.0, "end": 20.0, "type": "taan", "label": "Taan"}]
            (d / "expression.json").write_text(json.dumps({
                "schema": "hindustani-expression-v1",
                "slug": slug,
                "phases": existing_phases,
                "events": {"meend": [], "andolan": [], "gamak": [], "pakad": [], "tihai": []},
            }))
            # Legacy manual phase/tihai overrides in corrections.json must be ignored
            (d / "corrections.json").write_text(json.dumps({
                "tihai": [{"pulses": [30.0, 31.5, 33.0], "sam": 35.4}],
                "sargam": [{"start": 1.0, "end": 5.0}],
            }))

            # Full run succeeds even when phase_notes is already applied (contour-invariant!)
            res_full = analyze_recording(slug, data_dir=data_dir)
            self.assertEqual(res_full["mode"], "zero-override-3mod")
            self.assertEqual(res_full["events"]["tihai"], [])
            self.assertFalse(any(p["type"] == "sargam" for p in res_full["phases"]))

            # --events-only still preserves existing phases
            (d / "expression.json").write_text(json.dumps({
                "schema": "hindustani-expression-v1",
                "slug": slug,
                "phases": existing_phases,
                "events": {"meend": [], "andolan": [], "gamak": [], "pakad": [], "tihai": []},
            }))
            out = analyze_recording(slug, events_only=True, data_dir=data_dir)
            self.assertEqual(out["phases"], existing_phases)
            self.assertEqual(out["stats"]["phases"]["taan"], 1)
            self.assertEqual(out["events"]["tihai"], [])


class PhaseNotes(unittest.TestCase):
    def test_taan_notes_named_from_raga_and_fragments_merged(self):
        from pipeline.phase_notes import _taan
        sa = 200.0
        hz = lambda c: sa * 2 ** (c / 1200)
        n = lambda t, d, c: {"t": t, "dur": d, "hz": hz(c), "conf": 0.9, "swara": "?", "label": "?"}
        notes = [n(0.00, 0.12, 0), n(0.12, 0.03, 290), n(0.15, 0.10, 210), n(0.25, 0.10, 190), n(0.35, 0.12, 700)]
        out = _taan(notes, sa, ["S", "R", "M", "P"], {})
        self.assertEqual([x["label"] for x in out], ["S", "R", "P"])   # 290c is not in the raga: named Re, merged
        self.assertTrue(all(x["raga_only"] for x in out))
        self.assertAlmostEqual(out[1]["t"], 0.12)
        self.assertAlmostEqual(out[1]["dur"], 0.23)

    def test_taan_does_not_merge_short_fragment_across_silence(self):
        from pipeline.phase_notes import _taan
        sa = 200.0
        hz = lambda c: sa * 2 ** (c / 1200)
        n = lambda t, d, c: {"t": t, "dur": d, "hz": hz(c), "conf": 0.9, "swara": "?", "label": "?"}
        # 2.0 s silent gap between 0.17 and 2.17; the 0.02 s S after the pause must merge right, never bridge the pause
        notes = [n(0.00, 0.17, 0), n(2.17, 0.02, 0), n(2.19, 0.12, 300)]
        out = _taan(notes, sa, ["S", "g"], {})
        self.assertEqual([x["label"] for x in out], ["S", "g"])
        self.assertAlmostEqual(out[0]["dur"], 0.17)
        self.assertAlmostEqual(out[1]["t"], 2.17)
        self.assertAlmostEqual(out[1]["dur"], 0.14)

    def test_each_raga_section_names_its_own_taans(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        import pipeline.phase_notes as pn
        sa = 200.0
        hz = lambda c: sa * 2 ** (c / 1200)
        note = lambda t, c, sw: {"t": t, "dur": 0.15, "hz": hz(c), "conf": 0.9, "swara": sw, "label": sw, "cents_off": 0.0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "player").mkdir()
            (root / "player" / "ragas.json").write_text(json.dumps({"one": {"swaras": ["S", "d"]}, "two": {"swaras": ["S", "P"]}}))
            d = root / "data" / "x"
            d.mkdir(parents=True)
            perf = {"sa_hz": sa, "raga": "one", "stats": {}, "title": "x",
                    "ragas": [{"start": 0, "end": 10, "raga": "one"}, {"start": 10, "end": 20, "raga": "two"}],
                    "notes": [note(1.0, 760, "d"), note(11.0, 760, "d"), note(15.0, 0, "S"), note(15.2, 0, "S")]}
            (d / "performance.json").write_text(json.dumps(perf))
            (d / "expression.json").write_text(json.dumps({"phases": [{"type": "taan", "start": 0, "end": 12}]}))
            with mock.patch.object(pn, "DATA", root / "data"):
                new, _ = pn.phase_notes("x")
        labels = [n["label"] for n in new["notes"]]
        self.assertEqual(labels[:2], ["d", "P"])      # 760 cents: komal Dha in raga one, Pa in raga two
        self.assertEqual(labels[2:], ["S", "S"])      # outside taans nothing merges
        self.assertEqual([s["swaras"] for s in new["phase_notes"]["swaras_at"]], [["S", "d"], ["S", "P"]])

    def test_sargam_cleanup_adds_to_an_earlier_taan_cleanup(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        import pipeline.phase_notes as pn
        sa = 200.0
        hz = lambda c: sa * 2 ** (c / 1200)
        note = lambda t, d, c, sw: {"t": t, "dur": d, "hz": hz(c), "conf": 0.9, "swara": sw, "label": sw, "cents_off": 0.0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "player").mkdir()
            (root / "player" / "ragas.json").write_text(json.dumps({"r": {"swaras": ["S", "R", "P"]}}))
            d = root / "data" / "x"
            d.mkdir(parents=True)
            notes = [note(1.0, 0.12, 0, "S"), note(1.12, 0.03, 300, "g"), note(1.15, 0.12, 200, "R"),   # taan
                     note(5.0, 0.04, 700, "P"),                                                        # vistar
                     note(9.0, 0.12, 0, "S"), note(9.12, 0.03, 300, "g"), note(9.15, 0.12, 700, "P")]  # sargam
            (d / "performance.json").write_text(json.dumps({"sa_hz": sa, "raga": "r", "stats": {}, "title": "x", "notes": notes}))
            (d / "expression.json").write_text(json.dumps({"phases": [{"type": "taan", "start": 0, "end": 2},
                                                                     {"type": "sargam", "start": 8, "end": 10}]}))
            with mock.patch.object(pn, "DATA", root / "data"):
                first, _ = pn.phase_notes("x")                       # taans only, as approved earlier
                (d / "performance.json").write_text(json.dumps(first))
                second, st = pn.phase_notes("x", ("taan", "sargam"))  # adds the sargam passages
                self.assertEqual(first["notes"][:3], second["notes"][:3])  # earlier cleanup untouched
                with self.assertRaises(SystemExit):
                    (d / "performance.json").write_text(json.dumps(second))
                    pn.phase_notes("x", ("taan", "sargam"))
        self.assertEqual([n["label"] for n in first["notes"]], ["S", "R", "P", "S", "g", "P"])
        self.assertTrue(first["notes"][2].get("orn"))                 # vistar flicker marked once
        # Sargam: the 0.03 s fragment merges into the swara nearer in pitch, as in taans.
        self.assertEqual([n["label"] for n in second["notes"]], ["S", "R", "P", "S", "P"])
        self.assertEqual(second["phase_notes"]["types"], ["sargam", "taan"])
        self.assertEqual(st["sargam_notes"], [3, 2])
        self.assertTrue(all(n.get("raga_only") and "orn" not in n for n in second["notes"][3:]))

    def test_dual_consensus_mask_keeps_loud_voice_and_drops_quiet_bleed(self):
        import numpy as np
        from pipeline.vad_filter import dual_consensus_mask

        n = 120  # 1.2 s at 10 ms hop
        rel_p = np.full(n, -40.0)
        rel_a = np.full(n, -40.0)
        hz_p = np.zeros(n)
        hz_a = np.zeros(n)

        # 0.0-0.25s: loud held Sa' in primary (-2 dB), muted in aux (-50 dB) -> must stay kept
        rel_p[0:25] = -2.0
        hz_p[0:25] = 470.0
        # 0.35-0.60s: quiet tanpura bleed in primary (-16 dB), suppressed in aux (-48 dB) -> must drop
        rel_p[35:60] = -16.0
        hz_p[35:60] = 235.0
        # 0.70-0.95s: soft singing present in both (-18 dB / -17 dB) with matching pitch -> must stay kept
        rel_p[70:95] = -18.0
        rel_a[70:95] = -17.0
        hz_p[70:95] = 314.0
        hz_a[70:95] = 316.0
        # 1.00-1.15s: quiet harmonium in both (-18 dB / -18 dB) but discordant pitches -> must drop
        rel_p[100:115] = -18.0
        rel_a[100:115] = -18.0
        hz_p[100:115] = 235.0
        hz_a[100:115] = 353.0

        mask = dual_consensus_mask(rel_p, rel_a, hz_p, hz_a)
        self.assertTrue(mask[2:23].all())
        self.assertFalse(mask[35:60].any())
        self.assertTrue(mask[72:93].all())
        self.assertFalse(mask[100:115].any())

    def test_report_coverage_excludes_no_voice_masks(self):
        from unittest import mock
        import numpy as np
        from pipeline import report

        # 3.0 s of active vocal stem; notes cover 0.0-1.0 s, and 1.0-3.0 s is masked as no_voice.
        active = np.ones(300, dtype=bool)
        perf = {"notes": [{"t": 0.0, "dur": 1.0}]}
        corr = {"no_voice": [{"start": 1.0, "end": 3.0}]}
        fake_wav = mock.MagicMock()
        fake_wav.exists.return_value = True
        with mock.patch("pipeline.vad_filter.voice_activity", return_value=(active, {})):
            raw = report.coverage(perf, fake_wav)
            masked = report.coverage(perf, fake_wav, corr)
        self.assertLess(raw["covered"], 0.4)
        self.assertGreater(raw["gaps_total_seconds"], 1.5)
        self.assertEqual(masked["covered"], 1.0)
        self.assertEqual(masked["gaps_total_seconds"], 0.0)
        self.assertEqual(masked["longest_gaps"], [])


class TapPropagation(unittest.TestCase):
    """A verified Sam tap re-solves its neighbours when it exposes a phase or cycle error."""

    MATRA = 0.3
    SAMS = [2.0 + 16 * 0.3 * k for k in range(14)]  # 4.8 s teentaal cycles

    def _recording(self, tmp):
        import json
        from pathlib import Path

        import numpy as np
        import soundfile as sf

        sr = 22050
        rng = np.random.default_rng(1)
        y = 0.002 * rng.standard_normal(int(72.0 * sr))
        for k in range(16 * 14):
            t = 2.0 + k * self.MATRA
            i = int(t * sr)
            n = int(0.015 * sr)
            y[i:i + n] += 0.5 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.003 * sr))
            if k % 16 not in (9, 10, 11, 12):  # khali: no bayan
                n = int(0.25 * sr)
                amp = 0.7 if k % 16 == 0 else 0.45
                y[i:i + n] += amp * np.sin(2 * np.pi * 100 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.08 * sr))
        d = Path(tmp) / "x"
        (d / "work").mkdir(parents=True)
        sf.write(str(d / "work" / "no_vocals.wav"), y.astype(np.float32), sr)
        (d / "taal.json").write_text(json.dumps({"sections": [
            {"start": 0, "end": 70, "taal": "teentaal", "matras": 16, "cycle_s_approx": [4.8, 4.8]}]}))
        return d

    def _run(self, d, sams, new):
        import json
        from unittest import mock

        import pipeline.propagate_taps as pt
        (d / "sam.json").write_text(json.dumps({"sams": sams, "sections": []}))
        with mock.patch.object(pt, "DATA", d.parent):
            rep = pt.propagate("x", new_taps=new)
        return rep, [s["t"] for s in json.loads((d / "sam.json").read_text())["sams"]]

    def test_drifted_grid_is_resolved_from_two_taps(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d = self._recording(tmp)
            true = self.SAMS
            # The tracker drifted: 5 matras late in the middle (a phase error).
            sams = [{"t": t, "source": "seeded", "taal": "teentaal"} for t in true]
            for s in sams[3:11]:
                s["t"] = round(s["t"] + 5 * self.MATRA, 3)
            for i in (2, 11):
                sams[i] = {"t": true[i], "source": "tap", "taal": "teentaal"}
            rep, got = self._run(d, sams, [true[2], true[11]])
        self.assertEqual(rep["reviews"][0]["cause"], "phase")
        self.assertTrue(all(v["verdict"] == "confirmed" for v in rep["reviews"][0]["taps"].values()))
        mid = [t for t in got if true[2] < t < true[11]]
        self.assertEqual(len(mid), 8)
        self.assertLess(max(abs(a - b) for a, b in zip(mid, true[3:11])), 0.05)
        self.assertEqual(rep["needs_review"], [])

    def test_timing_only_difference_keeps_the_neighbours(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d = self._recording(tmp)
            true = self.SAMS
            sams = [{"t": round(t + 0.03, 3), "source": "seeded", "taal": "teentaal"} for t in true]
            sams[6] = {"t": true[6], "source": "tap", "taal": "teentaal"}
            before = [s["t"] for s in sams]
            rep, got = self._run(d, sams, [true[6]])
        self.assertIn(rep["reviews"][0]["cause"], ("timing", "none"))
        self.assertEqual(got, before)

    def test_wrong_cycle_length_is_resolved_and_named(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d = self._recording(tmp)
            true = self.SAMS
            # The tracker locked onto 24 matras (7.2 s) between two taps 9 cycles apart.
            sams = [{"t": true[1], "source": "tap", "taal": "teentaal"}]
            sams += [{"t": round(true[1] + 7.2 * k, 3), "source": "seeded", "taal": "teentaal"} for k in range(1, 6)]
            sams += [{"t": true[10], "source": "tap", "taal": "teentaal"}]
            rep, got = self._run(d, sams, [true[10]])
        r = rep["reviews"][0]
        self.assertEqual(r["cause"], "cycle")
        mid = [t for t in got if true[1] < t < true[10]]
        self.assertEqual(len(mid), 8)
        self.assertLess(max(abs(a - b) for a, b in zip(mid, true[2:10])), 0.05)

    def test_slow_laya_tap_resolves_drifted_cycles(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock

        import numpy as np
        import soundfile as sf

        import pipeline.propagate_taps as pt
        sr = 22050
        cyc = 24.0  # 12 matras of 2 s
        true = [4.0 + cyc * k for k in range(8)]
        rng = np.random.default_rng(2)
        y = 0.002 * rng.standard_normal(int(200 * sr))
        for k in range(12 * 8):
            t = 4.0 + 2.0 * k
            if k % 12 in (4, 5, 6, 7):  # khali: no bayan
                continue
            i = int(t * sr)
            n = int(1.2 * sr)
            amp = 0.8 if k % 12 == 0 else 0.4
            y[i:i + n] += amp * np.sin(2 * np.pi * 90 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.4 * sr))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "x"
            (d / "work").mkdir(parents=True)
            sf.write(str(d / "work" / "no_vocals.wav"), y.astype(np.float32), sr)
            (d / "taal.json").write_text(json.dumps({"sections": [
                {"start": 0, "end": 196, "taal": "ektaal", "matras": 12, "cycle_s_approx": [24.0, 24.0]}]}))
            sams = [{"t": t, "source": "tap" if i in (0, 1, 2, 6) else "seeded", "taal": "ektaal"}
                    for i, t in enumerate(true)]
            for s in sams[3:6]:
                s["t"] += 8.0  # four matras late
            (d / "sam.json").write_text(json.dumps({"sams": sams, "sections": []}))
            with mock.patch.object(pt, "DATA", d.parent):
                rep = pt.propagate("x", new_taps=[true[6]])
            got = [s["t"] for s in json.loads((d / "sam.json").read_text())["sams"]]
        r = rep["reviews"][0]
        self.assertEqual(r["laya"], "slow")
        self.assertEqual(r["cause"], "phase")
        mid = [t for t in got if true[2] < t < true[6]]
        self.assertEqual(len(mid), 3)
        self.assertLess(max(abs(a - b) for a, b in zip(mid, true[3:6])), 0.5)

    def test_tap_the_tabla_contradicts_is_flagged_not_propagated(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            d = self._recording(tmp)
            true = self.SAMS
            wrong = round(true[6] + 5 * self.MATRA, 3)  # on matra 6
            sams = [{"t": t, "source": "seeded", "taal": "teentaal"} for t in true]
            sams[6] = {"t": wrong, "source": "tap", "taal": "teentaal"}
            rep, got = self._run(d, sams, [wrong])
        v = rep["reviews"][0]["taps"][f"{wrong:.3f}"]
        self.assertEqual(v["verdict"], "disputed")
        self.assertAlmostEqual(v["tabla_sam"], true[6], delta=0.05)
        self.assertEqual(len(rep["needs_review"]), 1)
        # The other Sams stay where the tabla has them.
        self.assertTrue(all(any(abs(g - t) < 0.05 for g in got) for i, t in enumerate(true) if i != 6))

    def test_empirical_profile_learns_player_bayan_and_diagnoses_localized_phase_run(self):
        import tempfile
        import pipeline.propagate_taps as pt
        # Localized 1-matra phase run inside an otherwise aligned grid must be diagnosed as "phase",
        # while sub-matra timing jitter stays "timing".
        old_aligned = [4.0 + 4.8 * k for k in range(15)]
        new_shifted = list(old_aligned)
        for k in range(5, 9):
            new_shifted[k] += 0.30  # 4 consecutive Sams shifted by 1.0 matra
        diag_run = pt._diagnose(old_aligned, new_shifted, matra=0.30)
        self.assertEqual(diag_run["cause"], "phase")
        diag_jitter = pt._diagnose(old_aligned, [t + 0.04 for t in old_aligned], matra=0.30)
        self.assertEqual(diag_jitter["cause"], "none")

        # _FastGrid.empirical_profiles returns a (len(bt), matras) matrix aligned with canonical profile.
        with tempfile.TemporaryDirectory() as tmp:
            d = self._recording(tmp)
            sec = {"start": 0, "end": 70, "taal": "teentaal", "matras": 16, "cycle_s_approx": [4.8, 4.8]}
            fg = pt._FastGrid(d / "work" / "no_vocals.wav", 0.0, 70.0, sec)
            W = fg.empirical_profiles(self.SAMS[:6])
            self.assertEqual(W.shape, (len(fg.bt), 16))
            # Khali matras (9-12) stay negative and Sam (0) stays strongly positive.
            mean_w = W.mean(axis=0)
            self.assertGreater(mean_w[0], 0.3)
            self.assertLess(mean_w[9:13].mean(), -0.3)

    def test_track_sam_fast_khali_rescue_handles_harmonic_lock_on_acceleration(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        from pathlib import Path
        from pipeline.track_sam import extract_tabla_features, track_section

        sr = 22050
        # Teentaal accelerating abruptly mid-section: 0.32s/matra (5.12s cyc) -> 0.21s/matra (3.36s cyc)
        beat_ts = []
        t = 1.0
        for cyc in range(18):
            m = 0.32 if cyc < 9 else 0.21
            for q in range(16):
                beat_ts.append((t, q))
                t += m
        dur = t + 2.0
        rng = np.random.default_rng(7)
        y = 0.002 * rng.standard_normal(int(dur * sr))
        for bt_t, q in beat_ts:
            i = int(bt_t * sr)
            nd = int(0.025 * sr)
            if i + nd < len(y):
                y[i:i + nd] += 0.25 * np.sin(2 * np.pi * 2400 * np.arange(nd) / sr) * np.exp(-np.arange(nd) / (0.008 * sr))
            if q not in (9, 10, 11, 12):
                nb = int(0.16 * sr)
                if i + nb < len(y):
                    amp = 0.8 if q == 0 else 0.45
                    y[i:i + nb] += amp * np.sin(2 * np.pi * 95 * np.arange(nb) / sr) * np.exp(-np.arange(nb) / (0.07 * sr))
        true_sams = [bt_t for bt_t, q in beat_ts if q == 0]
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "no_vocals.wav"
            sf.write(str(wav), y.astype(np.float32), sr)
            feats = extract_tabla_features(wav)
            sec = {"start": 0.0, "end": dur, "taal": "teentaal", "matras": 16, "cycle_s_approx": [5.2, 3.3]}
            found = track_section(feats, sec, true_sams[:2])
        pred_ts = [s["t"] for s in found]
        matched = sum(1 for g in true_sams[2:] if min(abs(p - g) for p in pred_ts) <= 0.12)
        self.assertGreaterEqual(matched, len(true_sams[2:]) - 2)

    def test_fit_sa_curve_steps_cleanly_across_raga_sections(self):
        from pipeline.calibrate import fit_sa_curve
        from pipeline.transcribe import Note, sa_at

        sa = 150.0
        # Section 1 (0..400s): held S/P right at Sa=150 Hz; Section 2 (400..470s): retuned -34 cents (~147.08 Hz)
        notes = []
        for k in range(20):
            notes.append(Note(t=10.0 + k * 18.0, dur=0.3, swara="S", octave=0, label="S", hz=sa, cents_off=0.0, conf=0.9, snap_quality=1.0))
        for k in range(12):
            notes.append(Note(t=405.0 + k * 5.0, dur=0.3, swara="P", octave=0, label="P", hz=sa * 1.5 * 2 ** (-34 / 1200), cents_off=-34.0, conf=0.9, snap_quality=1.0))
        secs = [{"start": 0.0, "end": 400.0, "raga": "shuddh-kalyan"}, {"start": 400.0, "end": 470.0, "raga": "suha"}]
        curve, info = fit_sa_curve(notes, sa, raga_sections=secs)
        self.assertTrue(info["applied"])
        self.assertIsNotNone(curve)
        self.assertAlmostEqual(sa_at(399.0, sa, curve), 150.0, delta=0.15)
        self.assertAlmostEqual(sa_at(400.0, sa, curve), sa * 2 ** (-34 / 1200), delta=0.15)

    def test_report_out_of_raga_respects_raga_sections(self):
        from pipeline.report import out_of_raga

        perf = {
            "raga": "shuddh-kalyan",
            "ragas": [
                {"start": 0.0, "end": 100.0, "raga": "shuddh-kalyan"},
                {"start": 100.0, "end": 200.0, "raga": "suha"},
            ],
            "notes": [
                {"t": 10.0, "dur": 0.5, "swara": "M", "label": "M"},   # outside Shuddh Kalyan
                {"t": 110.0, "dur": 0.5, "swara": "M", "label": "M"},  # valid in Suha
                {"t": 120.0, "dur": 0.5, "swara": "g", "label": "g"},  # valid in Suha
                {"t": 130.0, "dur": 0.5, "swara": "G", "label": "G"},  # outside Suha
            ],
        }
        oor = out_of_raga(perf)
        self.assertEqual([x["t"] for x in oor], [10.0, 130.0])

    def test_align_bandish_l1_l2_helpers(self):
        from pipeline.align_bandish import (
            _discover_antara_start,
            _extract_line_variants,
            _find_mukhda_line_idx,
            _l2_window_is_non_bol,
        )

        # Sliding breath-sized sub-phrases for long lines
        vs = _extract_line_variants("Allah ke saamne jab jaaoge, tab poochhenge ye baat")
        self.assertIn(["allah", "ke", "saamne", "jab", "jaaoge"], vs)
        self.assertIn(["tab", "poochhenge", "ye", "baat"], vs)
        self.assertIn(["allah", "ke", "saamne"], vs)

        # Mukhda line index detection when mukhda is sthayi[1]
        sec = {
            "mukhda": "Maan ghate to kaa ghat jaaye",
            "sthayi": [
                {"text": "Chalo sakhi sautan ke ghar jaiye"},
                {"text": "Maan ghate to kaa ghat jaaye, pi ke darshan paaiye"},
            ],
        }
        self.assertEqual(_find_mukhda_line_idx(sec, sec["sthayi"]), 1)

        # Layer-2 Sargam/Aakaar guard rejects pure sargam/aakaar windows, allows bol windows
        utts = [
            {"start": 10.0, "end": 16.0, "mode": "sargam", "mode_conf": 0.88},
            {"start": 20.0, "end": 26.0, "mode": "bol", "mode_conf": 0.90},
        ]
        self.assertTrue(_l2_window_is_non_bol(utts, 11.0, 15.5))
        self.assertFalse(_l2_window_is_non_bol(utts, 21.0, 25.0))

        # Automated Antara onset discovery from curated antara line matches
        line_occs = [
            {"start": 50.0, "end": 54.0, "part": "sthayi", "line_idx": 0, "score": 0.65},
            {"start": 210.0, "end": 215.0, "part": "antara", "line_idx": 0, "score": 0.42},
            {"start": 240.0, "end": 245.0, "part": "antara", "line_idx": 1, "score": 0.45},
        ]
        self.assertAlmostEqual(_discover_antara_start(sec, line_occs, [], [], 0.0, 500.0), 210.0)

    def test_align_bandish_cycle_normalized_melodic_template(self):
        import numpy as np
        from pipeline.align_bandish import (
            _compute_local_cycles,
            _pitch_slice,
            _pitch_slice_scaled,
            _tempo_scale,
        )

        # Accelerating Drut sams (5.0s -> 3.5s) with one jittered Sam (+0.2s)
        sams = [0.0, 5.0, 10.0, 15.2, 20.0, 25.0, 29.0, 32.5, 36.0, 39.5, 43.0]
        cycs = _compute_local_cycles(sams)
        self.assertAlmostEqual(cycs[2], 5.0, delta=0.1)  # smoothed across jittered 15.2
        self.assertAlmostEqual(cycs[-1], 3.5, delta=0.1)

        # Steady tempo within ±6% stays exact scale=1.0; 30% speedup scales cleanly to 0.70
        self.assertEqual(_tempo_scale(5.2, 5.0), 1.0)
        self.assertAlmostEqual(_tempo_scale(3.5, 5.0), 0.70, places=3)

        # Synthetic pitch contour: same linear Mukhda ramp over 5.0s cycle (anchor) and 3.5s cycle (fast)
        dt = 0.1
        pgrid = np.full(500, np.nan, dtype=np.float32)
        for t_sam, cyc in [(10.0, 5.0), (40.0, 3.5)]:
            sc = cyc / 5.0
            ts = np.linspace(t_sam - 2.8 * sc, t_sam + 0.8 * sc, 36, endpoint=False)
            vals = np.linspace(0.0, 700.0, 36)
            for t, v in zip(ts, vals):
                pgrid[int(round(t / dt))] = v
        # At scale=1.0, scaled slice reproduces _pitch_slice bit-for-bit
        ref_fix = _pitch_slice(pgrid, 10.0 - 2.8, 10.0 + 0.8)
        ref_scl = _pitch_slice_scaled(pgrid, 10.0, 2.8, 0.8, 1.0, 36)
        self.assertTrue(np.allclose(ref_fix, ref_scl, equal_nan=True))
        # Fast cycle at scale=0.70 locks closely onto anchor template (far tighter than unscaled)
        fast_scl = _pitch_slice_scaled(pgrid, 40.0, 2.8, 0.8, 0.70, 36)
        fast_fix = _pitch_slice(pgrid, 40.0 - 2.8, 40.0 + 0.8)
        v_s = np.isfinite(ref_scl) & np.isfinite(fast_scl)
        v_f = np.isfinite(ref_fix) & np.isfinite(fast_fix)
        self.assertLess(float(np.mean(np.abs(fast_scl[v_s] - ref_scl[v_s]))), 25.0)
        self.assertGreater(float(np.mean(np.abs(fast_fix[v_f] - ref_fix[v_f]))), 60.0)

    def test_ear_verified_phase_spots(self):
        import json
        from pipeline.run import DATA

        spots = [
            {"slug": "todi-ashwini-bhide", "kind": "max_phase_count", "phase_types": ["sargam", "sargam_taan"], "max_count": 0, "note": "No false Sargams on Ashwini Bhide Todi"},
            {"slug": "malkauns-prabha-atre", "kind": "require_phase", "start": 30.0, "end": 40.0, "allow": ["bandish"], "forbid": ["sargam", "sargam_taan"], "note": "Prabha Atre 0:30-0:40 is Bandish, not Sargam"},
            {"slug": "yaman-madhav-umdekar", "kind": "require_phase", "start": 96.0, "end": 101.0, "allow": ["bandish"], "require_mukhda": True, "note": "Yaman opening Mukhda 1:36-1:41"},
            {"slug": "yaman-madhav-umdekar", "kind": "require_phase", "start": 1204.0, "end": 1228.0, "allow": ["sargam_taan"], "forbid": ["bol_taan"], "note": "Yaman slurred Sargam Taan 20:04-20:28"},
            {"slug": "yaman-madhav-umdekar", "kind": "forbid_mukhda", "start": 1668.0, "end": 1674.0, "note": "Yaman 27:48-27:54 is not Mukhda"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 439.0, "end": 445.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Vilambit Mukhda 7:19-7:25"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 503.0, "end": 507.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Vilambit Mukhda 8:23-8:27"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 801.0, "end": 806.0, "allow": ["bandish"], "require_mukhda": True, "require_part": "antara", "note": "Desh Vilambit Antara Sam 13:21-13:26"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "max_transitions", "start": 977.0, "end": 990.0, "max_phases": 2, "note": "Desh 16:17-16:30 calm (no 4-way flicker)"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1142.0, "end": 1148.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh ornamented Mukhda 19:02-19:08"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1175.0, "end": 1179.0, "allow": ["bol_alap"], "forbid": ["sargam", "sargam_taan"], "note": "Desh 19:35-19:39 is Hindi Bol-Alap, not Sargam"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1503.0, "end": 1508.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh soft-legato Mukhda 25:03-25:08"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1623.0, "end": 1638.0, "allow": ["sargam_taan"], "note": "Desh carved Sargam Taan 27:03-27:18"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_empty", "start": 1708.0, "end": 1712.0, "note": "Desh 28:28-28:32 silent rest trimmed"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1719.0, "end": 1722.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh core melodic Mukhda 28:39-28:42"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1798.0, "end": 1801.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh Drut Mukhda 29:58-30:01"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 1926.0, "end": 1945.0, "allow": ["sargam", "sargam_taan"], "note": "Desh continuous Sargam/Sargam Taan 32:06-32:25"},
            {"slug": "desh-kalyan-chattopadhyay", "kind": "require_phase", "start": 2123.0, "end": 2126.0, "allow": ["bandish"], "require_mukhda": True, "note": "Desh accelerating Drut Mukhda 35:23-35:26"},
            {"slug": "shuddh-kalyan-amit-mukherjee", "kind": "require_phase", "start": 361.0, "end": 366.0, "allow": ["bol_alap"], "forbid": ["bandish"], "note": "Shuddh Kalyan 6:01-6:06 is Bol-Alap, not false cluster Bandish"},
            {"slug": "shuddh-kalyan-amit-mukherjee", "kind": "require_phase", "start": 380.0, "end": 384.0, "allow": ["bandish"], "require_mukhda": True, "note": "Shuddh Kalyan Vilambit Mukhda 6:20-6:24 (Sam 6:23.02)"},
            {"slug": "shuddh-kalyan-amit-mukherjee", "kind": "require_phase", "start": 1410.0, "end": 1415.0, "allow": ["bol_taan"], "forbid": ["bandish"], "note": "Shuddh Kalyan 23:30-23:35 ascending Bol-Taan, not Bandish"},
            {"slug": "shuddh-kalyan-amit-mukherjee", "kind": "require_phase", "start": 1621.0, "end": 1633.0, "allow": ["sargam"], "forbid": ["vistar", "bol_alap"], "note": "Shuddh Kalyan 27:01-27:13 continuous Sargam"},
        ]

        def _ov(a0: float, a1: float, b0: float, b1: float) -> float:
            return max(0.0, min(a1, b1) - max(a0, b0))

        cache: dict[str, tuple[list[dict], list[dict]]] = {}
        checked = 0
        for spec in spots:
            slug = spec["slug"]
            ep = DATA / slug / "expression.json"
            if not ep.is_file():
                continue
            checked += 1
            if slug not in cache:
                phases = json.loads(ep.read_text()).get("phases", [])
                bp = DATA / slug / "bandish.json"
                occs: list[dict] = []
                if bp.is_file():
                    for sec in json.loads(bp.read_text()).get("sections", []):
                        occs.extend(sec.get("occurrences", []))
                cache[slug] = (phases, occs)
            phases, occs = cache[slug]
            kind = spec["kind"]
            if kind == "max_phase_count":
                cnt = sum(1 for p in phases if p["type"] in spec["phase_types"])
                self.assertLessEqual(cnt, spec["max_count"], spec["note"])
            elif kind == "require_empty":
                ov = [p["type"] for p in phases if _ov(spec["start"], spec["end"], p["start"], p["end"]) >= 1.0]
                self.assertEqual(ov, [], f"{spec['note']}: {ov}")
            elif kind == "max_transitions":
                ov = [p["type"] for p in phases if _ov(spec["start"], spec["end"], p["start"], p["end"]) >= 0.5]
                self.assertLessEqual(len(ov), spec["max_phases"], f"{spec['note']}: {ov}")
            elif kind == "forbid_mukhda":
                ov = [o for o in occs if _ov(spec["start"], spec["end"], o["start"], o["end"]) >= 0.5]
                self.assertEqual(len(ov), 0, spec["note"])
            elif kind == "require_phase":
                types = [p["type"] for p in phases if _ov(spec["start"], spec["end"], p["start"], p["end"]) >= 1.0]
                self.assertTrue(any(t in spec["allow"] for t in types), f"{spec['note']}: got {types}")
                self.assertFalse(any(t in spec.get("forbid", []) for t in types), f"{spec['note']}: got {types}")
                ov_o = [o for o in occs if _ov(spec["start"], spec["end"], o["start"], o["end"]) >= 0.5]
                if spec.get("require_mukhda"):
                    self.assertGreater(len(ov_o), 0, f"{spec['note']}: missing mukhda")
                if spec.get("require_part"):
                    self.assertTrue(any(o.get("part", "sthayi") == spec["require_part"] for o in ov_o), spec["note"])
        self.assertGreaterEqual(checked, 20)

    def test_phase_warning_edge_cases_resolved(self):
        import numpy as np
        from pipeline.analyze_performance import extract_utterance_priors, specialize_phases

        # 1. Bandish-aware utt_bol_guard fires even when sync >= 1.28 (e.g. Malkauns "Man samajh")
        ur = {
            "utterances": [
                {
                    "start": 10.0, "end": 14.0, "mode": "bol", "mode_conf": 0.97,
                    "bandish": {"line": "Man samajh baavare", "score": 0.57},
                    "phonetic_metrics": {"sync": 2.35, "s_share": 0.70, "cons_s": 3.4, "ou": 0.13},
                },
                {
                    "start": 20.0, "end": 23.0, "mode": "bol", "mode_conf": 0.82,
                    "phonetic_metrics": {"sync": 2.80, "s_share": 0.85, "cons_s": 3.9, "ou": 0.18},
                },
            ]
        }
        up = extract_utterance_priors(ur, 30.0)
        self.assertGreaterEqual(float(up["utt_bol_guard"][11]), 3.0)
        self.assertGreaterEqual(float(up["utt_bol_guard"][21]), 2.0)

        # 2. 3s leading/trailing remainders, per-second tarana_mask, cross-boundary Mukhda,
        #    and voiced-only l2_sarg_frac inside a taan with 2s silence
        n_sec = 70
        voiced_s = np.full(n_sec, 0.95, dtype=np.float32)
        voiced_s[52:54] = 0.0  # 2s breath silence inside 9s taan (50..59)
        cf = {
            "voiced_s": voiced_s,
            "vel_c": np.full(n_sec, 900.0, dtype=np.float32),
            "trans_cnt": np.full(n_sec, 5.0, dtype=np.float32),
            "min_c": np.zeros(n_sec, dtype=np.float32),
            "max_c": np.full(n_sec, 900.0, dtype=np.float32),
        }
        ph = {
            "has_roll": np.array(1, dtype=np.int8),
            "sargam_pulses": np.full(n_sec, 1.0, dtype=np.float32),
            "other_pulses": np.full(n_sec, 1.0, dtype=np.float32),
            "match_pulses": np.full(n_sec, 0.4, dtype=np.float32),
            "exp_mass": np.full(n_sec, 0.3, dtype=np.float32),
            "null_mass": np.full(n_sec, 0.3, dtype=np.float32),
            "cons_rate": np.full(n_sec, 2.5, dtype=np.float32),
            "ou_vowel_frac": np.full(n_sec, 0.04, dtype=np.float32),
            "hard_other_frac": np.full(n_sec, 0.25, dtype=np.float32),
            "mukhda_sim": np.zeros(n_sec, dtype=np.float32),
        }
        utt_sarg = np.zeros(n_sec, dtype=np.float32)
        utt_sarg[54:59] = 1.75  # 5/7 voiced = 71.4% >= 70%, while 5/9 total = 55.6%
        priors = {
            "has_l2": np.array(1, dtype=np.int8),
            "utt_edge": np.zeros(n_sec, dtype=bool),
            "utt_sargam": utt_sarg,
            "utt_bol_guard": np.zeros(n_sec, dtype=np.float32),
            "utt_bol_alap": np.zeros(n_sec, dtype=np.float32),
            "utt_bol_taan": np.zeros(n_sec, dtype=np.float32),
        }
        coarse = [
            {"start": 0.0, "end": 5.0, "type": "taan", "label": "Taan", "conf": 0.8},
            # 3s leading (5..8) + 4s bandish (8..12) + 3s trailing (12..15)
            {"start": 5.0, "end": 15.0, "type": "vistar", "label": "Vistar", "conf": 0.85},
            {"start": 15.0, "end": 22.0, "type": "taan", "label": "Taan", "conf": 0.8},
            # Pre-tarana Mukhda (23..27) inside vistar (22..38) whose tail crosses tarana (31..40)
            {"start": 22.0, "end": 38.0, "type": "vistar", "label": "Vistar", "conf": 0.85},
            # Cross-boundary Mukhda (43..46) split between vistar (38..45) and taan (45..50)
            {"start": 38.0, "end": 45.0, "type": "vistar", "label": "Vistar", "conf": 0.85},
            {"start": 45.0, "end": 50.0, "type": "taan", "label": "Taan", "conf": 0.8},
            # Taan with 2s silence + 5s L2 sargam -> sargam_taan (not bol_taan)
            {"start": 50.0, "end": 59.0, "type": "taan", "label": "Taan", "conf": 0.75},
        ]
        bw = [(8.0, 12.0, 0.45), (23.0, 27.0, 0.40), (43.0, 46.0, 0.42)]
        spec = specialize_phases(
            coarse, cf, ph, [], utterance_priors=priors, bandish_words=bw, tarana_ranges=[(31.0, 40.0)]
        )
        # No 3s gap at 5..8 or 12..15
        covered = np.zeros(n_sec, dtype=bool)
        for p in spec:
            covered[int(p["start"]) : int(p["end"])] = True
        self.assertTrue(bool(np.all(covered[5:15])), spec)
        # Pre-tarana Mukhda 23..27 carved despite tarana starting at 31
        self.assertTrue(any(p["type"] == "bandish" and p["start"] <= 23.0 and p["end"] >= 27.0 for p in spec), spec)
        # Cross-boundary Mukhda 43..46 carved cleanly
        self.assertTrue(any(p["type"] == "bandish" and p["start"] <= 43.0 and p["end"] >= 46.0 for p in spec), spec)
        # Voiced-only l2_sarg_frac promotes 50..59 to sargam_taan, not bol_taan
        self.assertTrue(any(p["type"] == "sargam_taan" and p["start"] == 50.0 and p["end"] == 59.0 for p in spec), spec)

    def test_build_pitch_grid_half_bin_alignment(self):
        import numpy as np
        from pipeline.align_bandish import _build_pitch_grid

        # A continuous voiced contour starting on a .x5 timestamp (half a 0.1s bin)
        # must populate EVERY 0.1s bin, not leave odd bins NaN via round-half-to-even.
        perf = {
            "contour": {
                "step": 0.01,
                "runs": [[378.35, [200.0] * 437]],  # 378.35 .. 382.71s
            }
        }
        grid = _build_pitch_grid(perf, 385.0, dt=0.1)
        # Every 0.1s bin from 378.4 (idx 3784) through 382.7 (idx 3827) must be finite
        sub = grid[3784:3828]
        self.assertEqual(int(np.isfinite(sub).sum()), sub.size)
        self.assertTrue(bool(np.allclose(sub, 200.0)))

    def test_mid_cycle_mukhda_words_never_force_bandish(self):
        import json, tempfile
        from pathlib import Path
        import numpy as np
        from pipeline.analyze_performance import (
            bandish_word_ranges,
            mid_cycle_mukhda_ranges,
            specialize_phases,
        )

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bandish = {
                "sections": [
                    {
                        "start": 0.0,
                        "end": 60.0,
                        "mukhda": "E karam karo, kripal dayal",
                        "sthayi": [
                            {"text": "E karam karo, kripal dayal"},
                            {"text": "Tum ho sab jag ke data"},
                        ],
                        "occurrences": [
                            {"start": 45.0, "end": 49.0, "sam": 48.0, "score": 0.45},
                        ],
                        "line_occurrences": [
                            # Mid-cycle sthayi[0] (sam=None) -> NOT bandish (goes to mid_cycle_mukhda_ranges)
                            {"start": 5.0, "end": 10.0, "part": "sthayi", "line_idx": 0, "score": 0.55},
                            # Mid-cycle sthayi[0] fast run -> NOT bandish (bol_taan)
                            {"start": 16.0, "end": 21.0, "part": "sthayi", "line_idx": 0, "score": 0.48},
                            # Non-mukhda sthayi[1] -> stays bandish
                            {"start": 30.0, "end": 35.0, "part": "sthayi", "line_idx": 1, "score": 0.65},
                            # Sam-anchored sthayi[0] -> stays bandish
                            {"start": 45.0, "end": 49.0, "part": "sthayi", "line_idx": 0, "score": 0.45, "sam": 48.0},
                        ],
                    }
                ]
            }
            (d / "bandish.json").write_text(json.dumps(bandish))
            bw, _ = bandish_word_ranges(d)
            mm = mid_cycle_mukhda_ranges(d)
            self.assertEqual(len(mm), 2)
            # Only sthayi[1] (30..35) and Sam-anchored Mukhda (45..49) enter bandish_word_ranges
            self.assertFalse(any(a <= 7.0 <= b for a, b, _ in bw))
            self.assertFalse(any(a <= 18.0 <= b for a, b, _ in bw))
            self.assertTrue(any(a <= 32.0 <= b for a, b, _ in bw))
            self.assertTrue(any(a <= 47.0 <= b for a, b, _ in bw))

            n_sec = 60
            vel = np.full(n_sec, 900.0, dtype=np.float32)
            vel[16:21] = 2400.0
            cf = {
                "voiced_s": np.full(n_sec, 0.95, dtype=np.float32),
                "vel_c": vel,
                "trans_cnt": np.full(n_sec, 4.0, dtype=np.float32),
                "min_c": np.zeros(n_sec, dtype=np.float32),
                "max_c": np.full(n_sec, 1000.0, dtype=np.float32),
            }
            ph = {
                "has_roll": np.array(1, dtype=np.int8),
                "sargam_pulses": np.zeros(n_sec, dtype=np.float32),
                "other_pulses": np.zeros(n_sec, dtype=np.float32),
                "cons_rate": np.full(n_sec, 2.0, dtype=np.float32),
                "ou_vowel_frac": np.zeros(n_sec, dtype=np.float32),
                "hard_other_frac": np.zeros(n_sec, dtype=np.float32),
                "mukhda_sim": np.zeros(n_sec, dtype=np.float32),
            }
            coarse = [{"start": 0.0, "end": 60.0, "type": "vistar", "label": "Vistar", "conf": 0.9}]
            spec = specialize_phases(coarse, cf, ph, [], bandish_words=bw, mid_mukhda_words=mm)
            self.assertTrue(any(p["type"] == "bol_alap" and p["start"] == 5.0 and p["end"] == 10.0 for p in spec), spec)
            self.assertTrue(any(p["type"] == "bol_taan" and p["start"] == 16.0 and p["end"] == 21.0 for p in spec), spec)
            self.assertTrue(any(p["type"] == "bandish" and p["start"] == 30.0 and p["end"] == 35.0 for p in spec), spec)
            self.assertTrue(any(p["type"] == "bandish" and p["start"] == 45.0 and p["end"] == 49.0 for p in spec), spec)


if __name__ == "__main__":
    unittest.main()
