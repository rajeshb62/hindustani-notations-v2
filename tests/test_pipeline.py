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
            kept = [float(r["time"]) for r in csv.DictReader((d / "out.csv").open())]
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

    def test_sam_anchor_merge_and_prune_covered_taps(self):
        from pipeline.track_sam import _merge_anchors, prune_covered_taps
        # New tap at 383.3 overrides old anchor at 383.95 (within 2s); distant anchor kept.
        merged = _merge_anchors([100.0, 383.95], [383.31, 804.0], tol_s=2.0)
        self.assertEqual(merged, [100.0, 383.31, 804.0])
        # Manual taps within 2s of a regenerated Sam are pruned; uncovered tap stays.
        rem = prune_covered_taps([383.95, 804.02, 1250.0], [{"t": 383.31}, {"t": 803.7}], tol_s=2.0)
        self.assertEqual(rem, [1250.0])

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


if __name__ == "__main__":
    unittest.main()
