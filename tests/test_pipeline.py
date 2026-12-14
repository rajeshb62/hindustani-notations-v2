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

        # 6. Macro phases: alap, sargam, taar, taan, bandish on contour + phonetic_roll
        fps = 50.0
        dur = 44.0
        T = int(dur * fps)
        labels = np.array(["-"] + list("abcdefghijklmnopqrstuvwxyz'"), dtype="<U4")
        idx_of = {ch: i for i, ch in enumerate(labels)}
        lp = np.full((T, len(labels)), -15.0, dtype=np.float32)
        lp[:, 0] = 0.0
        c_step = 0.01
        sw_c = {"S": 0.0, "r": 100.0, "g": 300.0, "M+": 600.0, "P": 700.0, "d": 800.0, "N": 1100.0}
        sw_ch = {"S": "s", "r": "r", "g": "g", "M+": "m", "P": "p", "d": "d", "N": "n"}

        runs = []
        # 1..8s Alap (calm, unmetered)
        runs.append([1.0, [300.0] * 700])
        # 12..19s Sargam (4 swaras/s, pitch-synced consonants)
        sarg_seq = ["S", "r", "g", "M+", "P", "d", "N", "S"]
        sarg_c = []
        for k in range(28):
            sw = sarg_seq[k % len(sarg_seq)]
            sarg_c.extend([sw_c[sw]] * 25)
            t_n = 12.0 + k * 0.25
            f = int(round((t_n - 0.06) * fps))
            if 0 <= f < T - 3:
                lp[f : f + 3, 0] = -4.0
                lp[f : f + 3, idx_of[sw_ch[sw]]] = -0.1
                lp[f + 3 : min(T, f + 6), 0] = -3.0
                lp[f + 3 : min(T, f + 6), idx_of["a"]] = -0.2
        runs.append([12.0, sarg_c])
        # 22..28s Taar Saptak (held upper octave Sa)
        runs.append([22.0, [1200.0] * 600])
        # 31..40s Aakaar Taan (fast wide sinusoidal/triangular scalar sweep on 'a')
        t_taan = np.arange(900) * c_step
        taan_c = 550.0 + 500.0 * np.sin(2.0 * np.pi * 1.4 * t_taan)
        runs.append([31.0, taan_c.tolist()])
        for f in range(int(31.2 * fps), int(39.8 * fps), 4):
            lp[f : f + 2, 0] = -3.0
            lp[f : f + 2, idx_of["a"]] = -0.2

        roll = {"fps": fps, "dur": dur, "labels": labels, "log_probs": lp, "vocal_rms": np.full(T, 0.15, dtype=np.float32)}
        perf_p = {"raga": "todi", "swara_positions": sw_c, "contour": {"step": c_step, "runs": runs}}
        phases = detect_phases(
            perf_p,
            sams=[10.0, 20.0, 30.0, 40.0],
            taal_sections=[{"start": 10.0, "end": dur, "matras": 16}],
            roll=roll,
            duration=dur,
        )
        types = {p["type"] for p in phases}
        self.assertTrue({"alap", "sargam", "taar", "taan"}.issubset(types), phases)
        self.assertTrue(all("parent" in p and "conf" in p for p in phases), phases)

        # A long held Taar Sa note must register as Taar Saptak even without phonetic_roll.
        held_perf = {
            "raga": "todi",
            "swara_positions": sw_c,
            "contour": {"step": 0.01, "runs": [[12.0, [1200.0] * 600]]},
        }
        held_phases = detect_phases(
            held_perf,
            sams=[10.0],
            taal_sections=[{"start": 10.0, "end": 24.0}],
            roll=None,
            duration=24.0,
        )
        self.assertTrue(
            any(p["type"] == "taar" and p["start"] <= 13.0 and p["end"] >= 16.0 for p in held_phases),
            held_phases,
        )

    def test_merge_curated_tihais(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from pipeline.analyze_performance import merge_curated_tihais

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            detected = [
                {"start": 100.0, "end": 104.5, "sam": 104.35, "period_s": 1.5, "pulses": [100.0, 101.5, 103.0], "score": 0.8},
                {"start": 200.0, "end": 204.5, "sam": 204.35, "period_s": 1.5, "pulses": [200.0, 201.5, 203.0], "score": 0.75},
            ]
            # Without corrections.json, returns detected untouched.
            self.assertEqual(merge_curated_tihais(detected, d), detected)

            # Curated tihais merge in start order and override overlapping automatic ones.
            (d / "corrections.json").write_text(json.dumps({
                "tihai": [
                    {"pulses": [150.0, 151.5, 153.0], "sam": 155.4},
                    {"start": 199.5, "end": 205.0, "sam": 204.35, "period_s": 1.5, "pulses": [199.6, 201.1, 202.6]},
                ]
            }))
            merged = merge_curated_tihais(detected, d)
            self.assertEqual([m["start"] for m in merged], [100.0, 149.9, 199.5])
            self.assertEqual(merged[1]["source"], "listener")
            self.assertEqual(merged[1]["period_s"], 1.5)
            self.assertEqual(merged[2]["source"], "listener")
            self.assertEqual(merged[2]["pulses"], [199.6, 201.1, 202.6])

    def test_analyze_recording_works_after_phase_notes_and_supports_events_only(self) -> None:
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
                "notes": [{"t": 1.0, "dur": 1.0, "hz": 135.0, "swara": "S", "octave": 0}],
                "contour": {"step": 0.01, "runs": [[1.0, [0.0] * 400]]},
                "phase_notes": {"types": ["taan", "sargam"]},
            }))
            existing_phases = [{"start": 10.0, "end": 20.0, "type": "taan", "label": "Taan", "parent": "taan"}]
            (d / "expression.json").write_text(json.dumps({
                "schema": "hindustani-expression-v1",
                "slug": slug,
                "phases": existing_phases,
                "events": {"meend": [], "andolan": [], "gamak": [], "pakad": [], "tihai": []},
            }))
            (d / "corrections.json").write_text(json.dumps({
                "tihai": [{"pulses": [30.0, 31.5, 33.0], "sam": 35.4}]
            }))

            # events_only preserves existing phases while refreshing events
            out_ev = analyze_recording(slug, events_only=True, data_dir=data_dir)
            self.assertEqual(out_ev["phases"], existing_phases)
            self.assertEqual(out_ev["stats"]["phases"]["taan"], 1)
            self.assertEqual(len(out_ev["events"]["tihai"]), 1)
            self.assertEqual(out_ev["events"]["tihai"][0]["pulses"], [30.0, 31.5, 33.0])

            # Contour-based phase detection runs cleanly even when phase_notes is already set
            out_full = analyze_recording(slug, data_dir=data_dir)
            self.assertTrue(any(p["type"] == "alap" for p in out_full["phases"]), out_full["phases"])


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

    def test_detect_phases_avartan_sargam_mukhda_tarana_and_precision_abstention(self):
        import numpy as np
        from pipeline.analyze_performance import detect_phases

        fps = 50.0
        dur = 52.0
        T = int(dur * fps)
        labels = np.array(["-"] + list("abcdefghijklmnopqrstuvwxyz'"), dtype="<U4")
        idx_of = {ch: i for i, ch in enumerate(labels)}
        lp = np.full((T, len(labels)), -15.0, dtype=np.float32)
        lp[:, 0] = 0.0
        c_step = 0.01
        sw_c = {"S": 0.0, "R": 200.0, "G": 400.0, "P": 700.0, "D": 900.0}
        sw_ch = {"S": "s", "R": "r", "G": "g", "P": "p", "D": "d"}
        seq = ["S", "R", "G", "P", "D"]

        runs = []
        # 2..14s: Sargam leading cleanly into a verified Mukhda on Sam at 16.5s (14.2..17.2s)
        sarg_c = []
        for k in range(48):
            sw = seq[k % len(seq)]
            sarg_c.extend([sw_c[sw]] * 25)
            f = int(round((2.0 + k * 0.25 - 0.06) * fps))
            if 0 <= f < T - 3:
                lp[f : f + 3, 0] = -4.0
                lp[f : f + 3, idx_of[sw_ch[sw]]] = -0.1
                lp[f + 3 : min(T, f + 6), 0] = -3.0
                lp[f + 3 : min(T, f + 6), idx_of["a"]] = -0.2
        runs.append([2.0, sarg_c])
        # 14.2..17.2s: Sam-anchored Mukhda (Bandish) — must NOT wipe out preceding 2..14s Sargam!
        runs.append([14.2, [400.0] * 300])
        # 20..26s: Ambiguous middle-velocity vocalization (~1100 c/s, moderate transitions) -> must abstain (None)
        t_amb = np.arange(600) * c_step
        amb_c = 400.0 + 180.0 * np.sin(2.0 * np.pi * 1.15 * t_amb)
        runs.append([20.0, amb_c.tolist()])
        # 30..48s: Tarana section with d/n/r/t syllables — must label Tarana, NEVER Sargam!
        tar_c = []
        for k in range(72):
            sw = seq[k % len(seq)]
            tar_c.extend([sw_c[sw]] * 25)
            f = int(round((30.0 + k * 0.25 - 0.06) * fps))
            if 0 <= f < T - 3:
                lp[f : f + 3, 0] = -4.0
                lp[f : f + 3, idx_of[sw_ch[sw]]] = -0.1
        runs.append([30.0, tar_c])

        roll = {"fps": fps, "dur": dur, "labels": labels, "log_probs": lp, "vocal_rms": np.full(T, 0.15, dtype=np.float32)}
        perf = {"raga": "bhupali", "swara_positions": sw_c, "contour": {"step": c_step, "runs": runs}}
        taal_secs = [
            {"start": 0.0, "end": 28.0, "matras": 16},
            {"start": 29.0, "end": 50.0, "matras": 16},
        ]
        bandish_secs = [
            {
                "start": 0.0, "end": 28.0,
                "occurrences": [{"sam": 16.5, "start": 14.2, "end": 17.2, "score": 0.55}],
                "line_occurrences": [],
            },
            {
                "start": 29.0, "end": 50.0, "style": "tarana",
                "occurrences": [], "line_occurrences": [],
            },
        ]
        phases = detect_phases(
            perf,
            sams=[1.0, 16.5, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0],
            taal_sections=taal_secs,
            roll=roll,
            duration=dur,
            bandish_sections=bandish_secs,
        )
        # 2..14s Sargam preserved right up to the 14.2..17.2s Bandish Mukhda
        self.assertTrue(any(p["type"] == "sargam" and p["start"] <= 3.0 and p["end"] >= 13.0 for p in phases), phases)
        self.assertTrue(any(p["type"] == "bandish" and p["start"] <= 14.5 and p["end"] >= 16.8 for p in phases), phases)
        # 20..26s ambiguous phrase remains unlabeled (precision-first abstention)
        self.assertFalse(any(p["start"] < 25.5 and p["end"] > 20.5 for p in phases), phases)
        # 30..48s Tarana section emits Tarana and zero Sargam
        self.assertTrue(any(p["type"] == "tarana" and p["start"] >= 29.0 for p in phases), phases)
        self.assertFalse(any(p["type"] in ("sargam", "sargam_taan") and p["end"] > 29.0 for p in phases), phases)

    def test_contour_smoothing_has_no_zero_pad_edge_drop(self):
        import numpy as np
        from pipeline.analyze_performance import _build_signal_tracks

        # Flat 500c and 1200c runs must stay exact at run edges (no zero-padding toward 0c)
        perf = {
            "raga": "yaman",
            "contour": {"step": 0.01, "runs": [[1.0, [500.0] * 100], [3.0, [1200.0] * 100]]},
        }
        tr = _build_signal_tracks(perf, None, 5.0)
        c1 = tr["c"][tr["voiced"]]
        self.assertTrue(np.all((np.abs(c1 - 500.0) < 1e-3) | (np.abs(c1 - 1200.0) < 1e-3)), c1[:10])
        vv = tr["vel"][np.isfinite(tr["vel"])]
        self.assertTrue(np.all(vv < 1e-3), vv[:10])

    def test_detect_phases_vistar_bol_alap_bol_taan_taan_and_alap_guards(self):
        import numpy as np
        from pipeline.analyze_performance import detect_phases

        fps = 50.0
        dur = 95.0
        T = int(dur * fps)
        labels = np.array(["-"] + list("abcdefghijklmnopqrstuvwxyz'"), dtype="<U4")
        idx_of = {ch: i for i, ch in enumerate(labels)}
        lp = np.full((T, len(labels)), -15.0, dtype=np.float32)
        lp[:, 0] = 0.0
        c_step = 0.01
        sw_c = {"S": 0.0, "R": 200.0, "G": 400.0, "M+": 600.0, "P": 700.0, "D": 900.0, "N": 1100.0}

        runs = []
        # 2..8s: slow Vistar (gentle smooth 120c sway, open vowel 'a')
        t1 = np.arange(600) * c_step
        runs.append([2.0, (400.0 + 120.0 * np.sin(2.0 * np.pi * 0.25 * t1)).tolist()])
        for f in range(int(2.2 * fps), int(7.8 * fps), 4):
            lp[f : f + 2, 0] = -3.0
            lp[f : f + 2, idx_of["a"]] = -0.2

        # 10..16s: slow Bol-Alap (gentle sway + strong obstruents k/b/j + o/u vowels)
        t2 = np.arange(600) * c_step
        runs.append([10.0, (400.0 + 120.0 * np.sin(2.0 * np.pi * 0.25 * t2)).tolist()])
        bol_seq = ["k", "o", "b", "u", "j", "c", "o"]
        for k in range(36):
            f = int(round((10.1 + k * 0.16) * fps))
            ch = bol_seq[k % len(bol_seq)]
            if f + 2 < T:
                lp[f : f + 2, 0] = -4.0
                lp[f : f + 2, idx_of[ch]] = -0.1

        # 18..24s: fast Bol-Taan (fast wide smooth run + strong obstruents k/b/j + o/u)
        t3 = np.arange(600) * c_step
        runs.append([18.0, (550.0 + 500.0 * np.sin(2.0 * np.pi * 1.45 * t3)).tolist()])
        for k in range(36):
            f = int(round((18.1 + k * 0.16) * fps))
            ch = bol_seq[k % len(bol_seq)]
            if f + 2 < T:
                lp[f : f + 2, 0] = -4.0
                lp[f : f + 2, idx_of[ch]] = -0.1

        # 26..32s: fast Aakaar Taan (open vowel 'a')
        t4 = np.arange(600) * c_step
        runs.append([26.0, (550.0 + 500.0 * np.sin(2.0 * np.pi * 1.45 * t4)).tolist()])
        for f in range(int(26.2 * fps), int(31.8 * fps), 4):
            lp[f : f + 2, 0] = -3.0
            lp[f : f + 2, idx_of["a"]] = -0.2

        # 34.3..38.5s: singing carrying 0.3s past section 1 end (34.0) -> must NOT become Alap!
        runs.append([34.3, [400.0] * 420])
        # 42.0..48.0s: calm interlude >=2s after section 1 end inside a 20s gap -> valid Alap!
        runs.append([42.0, [400.0] * 600])
        # 55..60s: Drut cycle 1 Taan, 60..65s: ambiguous gray-zone cycle (abstain), 65..70s: Drut cycle 3 Taan
        # Adjacent-only merge must NOT bridge over the abstained 60..65s cycle!
        t5 = np.arange(500) * c_step
        runs.append([55.2, (550.0 + 500.0 * np.sin(2.0 * np.pi * 1.55 * t5)).tolist()])
        runs.append([60.2, (450.0 + 180.0 * np.sin(2.0 * np.pi * 1.15 * t5)).tolist()])
        runs.append([65.2, (550.0 + 500.0 * np.sin(2.0 * np.pi * 1.55 * t5)).tolist()])
        for f in range(int(55.3 * fps), int(70.0 * fps), 4):
            lp[f : f + 2, 0] = -3.0
            lp[f : f + 2, idx_of["a"]] = -0.2
        # 76.3..84.0s: post-final-section tail after section 2 end (76.0) -> must NEVER become Alap!
        runs.append([76.3, [400.0] * 770])

        roll = {"fps": fps, "dur": dur, "labels": labels, "log_probs": lp, "vocal_rms": np.full(T, 0.15, dtype=np.float32)}
        perf = {"raga": "yaman", "swara_positions": sw_c, "contour": {"step": c_step, "runs": runs}}
        taal_secs = [
            {"start": 0.0, "end": 34.0, "matras": 12},
            {"start": 54.0, "end": 76.0, "matras": 16},
        ]
        # Vilambit sams (16s cycles) in sec 1; Drut sams (5s cycles) in sec 2
        sams = [1.0, 17.0, 33.0, 55.0, 60.0, 65.0, 70.0, 75.0]
        phases = detect_phases(perf, sams=sams, taal_sections=taal_secs, roll=roll, duration=dur)

        self.assertTrue(any(p["type"] == "vistar" and p["start"] <= 3.0 and p["end"] >= 7.0 for p in phases), phases)
        self.assertTrue(any(p["type"] == "bol_alap" and p["start"] <= 11.0 and p["end"] >= 15.0 for p in phases), phases)
        self.assertTrue(any(p["type"] == "bol_taan" and p["start"] <= 19.0 and p["end"] >= 23.0 for p in phases), phases)
        self.assertTrue(any(p["type"] == "taan" and p["start"] <= 27.0 and p["end"] >= 31.0 for p in phases), phases)
        # Immediate 0.3s continuation past section end (34.3..38.5) is NOT Alap
        self.assertFalse(any(p["type"] == "alap" and p["start"] < 39.0 and p["end"] > 34.0 for p in phases), phases)
        # Genuine calm interlude (42..48s) inside 20s inter-section gap IS Alap
        self.assertTrue(any(p["type"] == "alap" and p["start"] <= 43.0 and p["end"] >= 47.0 for p in phases), phases)
        # Post-last-section tail (76.3..84.0) is NEVER Alap
        self.assertFalse(any(p["type"] == "alap" and p["end"] > 75.0 for p in phases), phases)
        # Drut Taans at 55..60 and 65..70 must NOT merge across the abstained 60..65 cycle
        drut_taans = [p for p in phases if p["type"] == "taan" and p["start"] >= 54.0]
        self.assertEqual(len(drut_taans), 2, drut_taans)

        # Unannotated recording (no taal, no sams): fast singing must NOT be labeled Alap
        fast_only = {"raga": "yaman", "swara_positions": sw_c, "contour": {"step": c_step, "runs": [[2.0, (550.0 + 500.0 * np.sin(2.0 * np.pi * 1.45 * t4)).tolist()]]}}
        unann = detect_phases(fast_only, sams=[], taal_sections=[], roll=None, duration=10.0)
        self.assertEqual(unann, [])

    def test_phase_notes_explicit_subtype_whitelist(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from pipeline import phase_notes as pn

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            d = data_dir / "demo"
            d.mkdir(parents=True)
            (root / "player").mkdir(parents=True)
            (root / "player" / "ragas.json").write_text(json.dumps({"bhupali": {"swaras": ["S", "R", "G", "P", "D"]}}))
            sa = 200.0
            hz = lambda c: sa * 2 ** (c / 1200)
            # Notes in bol_taan (1..2s), sargam_taan (5..6s), and bandish (10..11s)
            notes = [
                {"t": 1.1, "dur": 0.12, "hz": hz(290), "conf": 0.9, "swara": "g", "octave": 0, "label": "g", "cents_off": 0.0},
                {"t": 5.1, "dur": 0.12, "hz": hz(290), "conf": 0.9, "swara": "g", "octave": 0, "label": "g", "cents_off": 0.0},
                {"t": 10.1, "dur": 0.12, "hz": hz(290), "conf": 0.9, "swara": "g", "octave": 0, "label": "g", "cents_off": 0.0},
            ]
            (d / "performance.json").write_text(json.dumps({
                "raga": "bhupali", "sa_hz": sa, "notes": notes, "stats": {"note_count": 3},
            }))
            (d / "expression.json").write_text(json.dumps({
                "phases": [
                    {"start": 1.0, "end": 2.0, "type": "bol_taan", "label": "Bol-Taan", "parent": "taan"},
                    {"start": 5.0, "end": 6.0, "type": "sargam_taan", "label": "Sargam Taan", "parent": "sargam"},
                    {"start": 10.0, "end": 11.0, "type": "bandish", "label": "Bandish", "parent": "vistar"},
                ]
            }))
            with mock.patch.object(pn, "DATA", data_dir):
                cleaned_ts, _ = pn.phase_notes("demo", types=("taan", "sargam"))
                # bol_taan and sargam_taan get cleaned; bandish does not
                self.assertEqual([n.get("raga_only") for n in cleaned_ts["notes"]], [1, 1, None])
                # `--types vistar` must NOT clean `bandish` even though bandish.parent == 'vistar'
                cleaned_v, _ = pn.phase_notes("demo", types=("vistar",))
                self.assertEqual([n.get("raga_only") for n in cleaned_v["notes"]], [None, None, None])


if __name__ == "__main__":
    unittest.main()
