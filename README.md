# Hindustani notations

A fresh transcription + listening app. Goal: sargam that is accurate enough that switching from the recording to the notes at any moment still feels like the same performance.

The older Claude Code app baked **labels** at a pinned Sa. If Sa or a CREPE octave hop was wrong, the player could only replay the mistake. This app stores **measured pitch (Hz)** and derives swaras from Sa, so a wrong Sa is fixed by re-pinning it (`pipeline.retranscribe --sa`) without re-running voice separation or pitch tracking.

## Why a new app

Accuracy is the product. Noise, tanpura/tabla, and a wrong Sa destroy the experience even if 90% of frames are close.

| Failure in the old path | What this app does instead |
|---|---|
| Labels frozen at one Sa | Notation is Hz-first; Sa comes from tanpura + vocal evidence and can be re-pinned |
| 12 equal 100-cent steps | Swara positions measured per performance (just table as the fallback); the synth plays the same positions |
| Score loop vs CREPE (circular) | Confidence = tracker confidence × distance-to-swara |
| One f0 source | CREPE if installed, else pYIN (both are saved; only one is used so far) |
| Tanpura bleed as “notes” | Sa taken first from accompaniment; Sa/Pa pitches heard *outside* vocal segments are dropped (sung Sa/Pa are kept) |
| No way to see a bad snap | Player shows cents off the ideal swara and dims low-confidence notes |
| Quantized notes lose meend/gamak | Notes glide over each note's measured glide time; taans play note by note as transcribed (`hear_notes`), not as their phase-aware names |

Listening is still the judge. This architecture makes a wrong Sa or a shaky frame *visible and fixable* instead of baked in.

## Recordings

Audio is not in git. All recordings are from the Internet Archive's NCPA collection; fetch them (checked by size) into `data/` before listening:

```bash
python3 -m pipeline.fetch_audio
```

| Performance | Internet Archive item | Side |
|---|---|---|
| Chhayanat — Pandit Raja Kale (Sa ≈ 172 Hz; the tape's Shuddh Kalyan is on side A) | [ICCR-1854-AC](https://archive.org/details/dni.ncaa.ICCR-1854-AC) | B |
| Pandit Jasraj — Jaunpuri for the first ~15 min; the rest not identified (both Ni, no Dha) | [SF-SFC000755-AC](https://archive.org/details/dni.ncaa.SF-SFC000755-AC) | A |
| Pandit Jasraj — Gujari Todi for the first ~15 min (Todi without Pa; Ma-tuned tanpura); the rest not identified (mixed Ga/Dha, then near Asavari) | [SF-SFC000755-AC](https://archive.org/details/dni.ncaa.SF-SFC000755-AC) | B |
| Todi — D. V. Paluskar | [SKSS-T206-AC](https://archive.org/details/dni.ncaa.SKSS-T206-AC) (Bandishes in Raga Todi, Vol. I) | A |
| Todi — Ghulam Ali | [SKSS-T206-AC](https://archive.org/details/dni.ncaa.SKSS-T206-AC) | B |
| Todi — Vidushi Ashwini Bhide Deshpande | [SKSS-T208-AC](https://archive.org/details/dni.ncaa.SKSS-T208-AC) (Bandishes in Raga Todi, Vol. III) | A |
| Desh — Shri Kalyan Chattopadhyay (vilambit ektal, drut teentaal) | [ICCR-923-AC](https://archive.org/details/dni.ncaa.ICCR-923-AC) | A |
| ~~Bihag — Ustad Khadim Hussain Khan~~ — hidden: tape noise drowns the singer (`data/<slug>/hidden.json` keeps a recording out of the player) | [SF-SFC001103-AC](https://archive.org/details/dni.ncaa.SF-SFC001103-AC) | A |
| Yaman — Pandit Madhav Umdekar | [SF-SFC000980-AC](https://archive.org/details/dni.ncaa.SF-SFC000980-AC) | A |
| Shuddh Kalyan — Shri Amit Mukherjee (vilambit jhoomra, then drut teentaal; Sa ≈ 148.5 Hz) | [ICCR-1634-AC](https://archive.org/details/dni.ncaa.ICCR-1634-AC) | A |
| Malkauns & Khamaj — Dr. Prabha Atre (Malkauns drut ektaal 0:00–11:30, then Khamaj alap + keherwa thumri; Sa ≈ 235.5 Hz) | [SKSS-O153-AC](https://archive.org/details/dni.ncaa.SKSS-O153-AC) | A |

## Listen

```bash
cd player
python3 serve.py
# then open http://127.0.0.1:8765/  (ICCR Side B loads automatically)
```

Use `serve.py`, not `python3 -m http.server`. Chrome will not scrub or rewind unless the server answers byte **Range** requests (`206 Partial Content`). Plain `http.server` ignores Range, Chrome’s `currentTime` seek fails, and the timer snaps back to `0:00`.

Open http://127.0.0.1:8765/

Space play/pause · **N** switches what you hear: **Recording ↔ Notes** (each note at its ideal just-intonation pitch, gliding over its measured glide time). Notes are scheduled on the Web Audio clock and glide into short notes, so fast passages don't click. Notes mode plays the voice as transcribed, not the phase-aware names shown on screen (see `hear_notes` below).

## Listening feedback

While listening, press **F** to mark the start of a stretch and **F** again to mark its end; playback pauses and a text box opens (⌘/Ctrl+Enter saves, Esc cancels). Feedback is saved by `serve.py` to `data/<slug>/feedback.json` (start, end, text, and which mode you were hearing) and committed with the transcription. Marks show under the scrub bar; **Feedback (n)** in the footer lists them — click one to jump there, ✕ to delete.

To check a stretch: select a feedback (or nothing, for ±4 s around the playhead) and press **L** — once to loop it, again to loop **A/B** (recording and notes alternate each pass), again to stop. The **1×** button slows playback to 0.75× / 0.5× with pitch preserved; notes stay in sync.

## Wah!

At a concert a listener lifts an open palm and says *Wah!* when the singer does something fine. **Wah!** in the player is that: a listener's appreciation of what the singer is doing at that moment, shared with everyone who plays the recording. It is not feedback (nothing is sent to be fixed) and not a playback control (it changes nothing about what is heard), so its button sits on the stage, at the lower right, not in the transport bar.

Press **W** or the **Wah!** button while the track plays (it is greyed out when stopped): the moment is stamped at the playhead and a hand rises over the stage, opening from fanned fingers into a flat palm. From then on, whenever anyone plays the recording, the hand rises again as playback reaches that moment; several Wah!s within 1.5 s rise as one, "Wah! ×3". (Not after a seek: only when playback runs through it.) Gold dots above the scrub bar mark each Wah!; hover one to see which phase it fell in (Taan, Sargam…), click it to hear the 3 s leading up to it. A mis-tap can be undone from the note that appears for 4 s, and **⇧W** removes the nearest Wah! (within 5 s).

The local app saves its Wah!s through `serve.py` to `data/<slug>/wah.json` (`t`, what was being heard, when). They are never published, and they are low stakes: fine to reset or lose. The public site's Wah!s are its own listeners', shared through `/api/wah/<slug>` (`deploy/api/wah/[slug].js`, a Vercel function over the project's Upstash Redis store). Each Wah! posted there hands back a private token that only that listener's browser keeps, so a listener can undo or remove only their own. The endpoint accepts only published recordings and limits each listener to 30 Wah!s a minute and 400 a day, and each recording to 5000.

## Basics (taals, phases, ornaments)

http://127.0.0.1:8765/basics — **Hear Theka** plays real tabla loops from `player/thekas/`. Teentaal, Ektaal and Jhaptaal are two avartans cut Sam-to-Sam from our own recordings (Demucs pulls the tabla forward); Dadra, Rupak and Keherwa are Vijay Khare / TablaRadio.com loops from the Internet Archive. Chautaal is assembled from those recorded tabla strokes (no clean pakhawaj theka found yet). Clips are matched on perceived loudness (LUFS). Rebuild with `python -m pipeline.build_thekas` (needs the `no_vocals.wav` stems).

## Public site (listener)

https://hindustani-notations.vercel.app is a static, read-only copy of the player and /basics: no feedback, Sam taps or local API, and audio streams from the Internet Archive. It carries only the recordings listed in `deploy/published.json`; add a slug there once its recording and transcription are good enough to share, then:

```bash
.venv/bin/python -m pipeline.publish --dry-run   # what would change
.venv/bin/python -m pipeline.publish             # rebuild ~/hn_deploy/yaman, deploy, check the live site
```

The deploy folder is the one linked to the Vercel project; everything in it except `.vercel/` is rebuilt on each publish. `data/<slug>/feedback.json` is never published.

## Loop transcribed notes (standalone)

Same server, different page. Plays ICCR Side B or Jasraj Side A as an 8-beat looping stream (quantized like the Claude Code melody generator, but from the transcription, not random):

http://127.0.0.1:8765/loop.html

## Transcribe a new recording

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 -m pipeline.run path/to/performance.mp3 --title "Performance title"
```

That writes `data/<slug>/performance.json` and copies/links audio for the player.

Options:

- `--sa 96.97` pin Sa if you already know it
- `--skip-demucs` if you already have a vocal wav
- `--f0-csv path.csv` reuse an existing CREPE/pYIN file (`time,frequency,confidence`)
- `--raga todi` (or any of the 16 in `pipeline/raga.py`) choose Sa as the tanpura peak — read as Sa, Pa or Ma, any octave — that puts the singing on the raga's swaras, and report how much held singing is on them (`raga_check`). Paluskar's Todi: the strongest tanpura peak was Pa; the raga fit picked Sa at 161.5 Hz (92% vs 44%).

CREPE is not installed in this venv. For long recordings run the chunked, resumable tracker under any Python that has `crepe` (TensorFlow-based; separate from this venv), then pass its CSV with `--f0-csv`:

```bash
/path/to/venv-with-crepe/bin/python \
    pipeline/crepe_chunked.py data/<slug>/work/vocals.wav data/<slug>/work/f0_crepe.csv
```

**Voice separation** uses the MelBand RoFormer "bleedless" model (`audio-separator`, overlap 2; `pipeline/isolate.py`), with htdemucs as a fallback. On listener-labelled Desh stretches htdemucs had it backwards — singing lost to the accompaniment (−74 dB in the voice stem), harmonium leaked into it (−30 dB) — while RoFormer put singing at −25 dB, harmonium at −88 dB and silence at digital silence. Re-running all recordings with it raised agreement with Jasraj's sung sargam from 38/43 to 41/43 and fixed 10 of 12 feedback stretches. About 1.5× real time on Apple GPU. On an 8 GB machine a whole 47-minute side swaps instead (≈60 s per step, ~11 h); Amit Mukherjee's Shuddh Kalyan was separated with the same model and overlap in 10-minute pieces (`audio-separator … --chunk_duration 600`, ~16 min each) and the stems joined end to end. A sarangi (Paluskar 10:49–10:58) is still kept as "voice".

Pitch is then kept only where the voice stem is within 30 dB of its 95th-percentile level (`pipeline/vad_filter.py`).

## Re-transcribe without re-tracking

Changing the note grouping, or re-pinning Sa, only needs the saved `work/f0.vad.csv`:

```bash
python3 -m pipeline.retranscribe                          # all performances
python3 -m pipeline.retranscribe iccr-1854-side-b --sa 97.2
```

Grouping follows the by-ear known-good settings: join same-swara frames across gaps up to 75 ms, never across octaves; absorb sub-20 ms flickers inside a held note (A–x–A → A); then drop anything still under 20 ms. Two-frame kan swaras survive.

Notes that are not something the singer sang are **removed from the transcription** (listed with the reason in `performance.json` → `removed_notes`): `range` — more than 5 semitones outside the singer's own range (time-weighted 1st–99th percentile), i.e. instrument bleed or the tracker jumping to the voice's 2nd harmonic (Jasraj side A 25:33, where a held S' flips to S'' at exactly 2×); `octave` — short notes flickering exactly an octave from their neighbour (Jasraj 21:46). The pitch curve drops those frames too. Every other note, including fast ornaments and glide fragments, is kept.

## Per-performance tuning (`pipeline/calibrate.py`)

Intonation depends on raga and singer, so each performance gets its own swara positions:

1. **Sa** is refined by the median offset of held Sa and Pa notes (the fixed reference swaras). Always re-derived from the original pin, so re-running is stable.
2. **Other swaras** move to the median of their held (≥150 ms), trusted notes, clamped to ±30¢ of the just table; swaras with fewer than 8 held notes keep the table value.
3. Everything is relabelled against those positions. They are stored in `performance.json` (`swara_positions`, `calibration`) and used by both players.

Checked against sargam sung by the singer (Jasraj side A 0:00–0:39): the pinned Sa was ~8¢ low, komal Ga/Dha sit ~14/12¢ above the table, and the transcription agrees with 39 of 43 sung syllables matched to held pitches. `--no-calibrate` reverts to the pinned Sa and the just table.

## Listener corrections (`data/<slug>/corrections.json`)

Curated by hand from each recording's listening feedback, only where the feedback clearly says what is there: `no_voice` ranges (sarangi/harmonium/tanpura only — pitch dropped there before notes are formed, so neither notes nor the pitch curve play) and `drop_notes` (a specific note heard as not the singer's, audited in `removed_notes` as `listener`). `no_voice` and `drop_notes` are applied by `pipeline.run` and `pipeline.retranscribe`. Automatic detection of instrument-only passages was tried and parked: timbre embeddings (PANNs) and accompaniment-pitch overlap both flagged soft singing under loud accompaniment as "no voice" when checked by ear.

`sahitya` marks ranges where the listener hears words (bandish text), not sargam. The phase labels in `expression.json` (`pipeline.analyze_performance`) call a stretch Sargam from a high rate of consonants that start sargam syllables (s r g m p d n). Bandish words are full of them ("mere man", "begun gun", tarana "dim ta na"). So no Sargam phase is formed within 2 s of sung words: the `sahitya` ranges, the bandish lines found by `pipeline.align_bandish`, and `"kind": "tarana"` sections of `bandish.json`. On Bhide's Todi this removed 5 of 6 Sargam labels, including the three the listener flagged.

`voice_in_accompaniment` marks ranges where the listener hears the singer right through but the transcription goes silent. The vocal separator can put a very low voice in the accompaniment stem: in Umdekar's Yaman, his held mandra Sa (~68 Hz) sits on the tanpura's lowest string, and `vocals.wav` is digital silence at 5:56.2–5:59.8. The automatic held-note rescue in `vad_filter` deliberately ignores notes below ~1.2×Sa, because the tanpura drone is always there. Inside these listener-marked ranges only, gaps in the vocal pitch track are filled, in order: raw pitch frames the loudness filter dropped (confident and within a fifth of the voice); pitch read from `no_vocals.wav` (pYIN, searched within a fifth of the voice either side of the gap); and a gap of at most 1 s with the same note on both sides, held at that pitch at low confidence, because the listener heard the note held through it. In Yaman, 5:55.9–5:56.6 has no usable pitch in any source, not even the original recording, so the bridge holds the mandra Sa across it. `pipeline.run` and `pipeline.retranscribe` apply it. `python3 -m pipeline.recover_voice <slug>` re-transcribes just those ranges in an existing `performance.json`, using its Sa and swara positions, and leaves every other note untouched.

`python3 -m pipeline.phase_notes <slug> [--apply]` cleans notes using the recording's phases (`expression.json`). Inside taan phases each note is named from the raga's swaras only (`raga_only`), same-name neighbours merge, and fragments under 50 ms fold into the neighbour nearer in pitch: a taan's voice never settles, so naming every pitch it slides through gave Bhide's Todi 20.5 notes/s with 15.6% of taan time out of raga (vistar: 3.4%). Everywhere else nothing is removed; notes under 80 ms are marked `orn` and the player shows them small and dim. Without `--apply` it writes `performance.phase.json` for comparison. Each taan is named from the raga sung at that moment (`performance.json` `ragas` sections; Jasraj's sides and Raja Kale's hold two ragas each). Fragments never merge across a silence of 50 ms or more: a taan note once bridged a 2.4 s pause the listener marked "no singing" (Ghulam Ali 13:57, Bhide 24:04). `--types taan,sargam` cleans Sargam passages the same way: fast sung swaras slide like a taan, and in Desh 31:36.6–31:44 (41 swaras written down by ear) the screen went from 84 names, 43 of them extra, to 52 names with 37 right and none missing. It adds to an earlier cleanup without redoing it (`phase_notes.types` records what is done). Applied to every recording, taans and Sargam both, after the listener compared trials by ear (Bhide, Marwa, Yaman, Desh, Ghulam Ali) and found each easier to follow with the singing than the old notes: Desh 16698 → 13506 notes, Ghulam Ali 17753 → 12399, Yaman 9296 → 8493, Bhide's Todi 10831 → 8414, Marwa 13572 → 11641, Abhogi 12150 → 11712, Raja Kale 14419 → 11690, Jasraj side A 29941 → 21420, side B 24734 → 19083, Paluskar 12075 → 9886. `retranscribe` rebuilds raw notes and then redoes the cleanup recorded in `phase_notes.types`, so a rebuild for new feedback keeps it (Marwa rebuilt to identical notes). To add the silence rule to the first cleanups, the taan notes were rebuilt from the notes those cleanups started from; everything outside taans and Sargam came out identical.

The phase-aware notes are for reading, not for hearing. Played back, a taan's few long, steady, raga-named notes lose the voice's movement: in Raja Kale's taan at 1:33.1–1:38.1, 34 notes stood in for 80, and half the pitch frames were more than 50 cents from the note played. So each note a cleanup replaces is kept in `performance.json` `hear_notes`, and Notes mode plays those in place of the phase-aware note they fall inside (`pipeline/hear_notes.py`; the player does the same). A hear note plays only inside a phase-aware note still in the transcription, so notes removed later (no-voice cleanup) stay silent; a phase-aware note with none plays as itself. Pitch frames inside phase-aware notes within 50 cents of the note played: Raja Kale 70% → 88% (1:33.1–1:38.1: 51% → 80%), Desh 66% → 87%, Ghulam Ali 58% → 85%, Marwa 55% → 81%, Malkauns 40% → 76%. `phase_notes` records `hear_notes` itself, so `retranscribe` keeps them. Recordings cleaned before it did got theirs from the `performance.json` committed just before their cleanup (`python3 -m pipeline.hear_notes <slug> --source git:<rev>`; Raja Kale plays exactly its 14419 pre-cleanup notes again); Malkauns and Shuddh Kalyan, phase-aware from their first commit, from a rebuild (`--source <rebuilt performance.json>`). A rebuild with today's pipeline fits less well where it has drifted from the committed notes (Abhogi: 78% against 88% from git), so git comes first. On the listener site they ride with the lazily loaded `detail.json`; until it arrives Notes plays the phase-aware notes.

## Passing notes (`absorb_passing` in `pipeline/transcribe.py`)

When the raga is known, a short (≤ 120 ms) out-of-raga note the voice only passes through between two neighbouring raga notes is absorbed into them: Yaman 1:44, N → n (30 ms) → D reads N D, as the singer means it. The run's time is split between the neighbours, the note is audited in `removed_notes` as `passing`, and the pitch curve is unchanged. Held out-of-raga notes are left as sung (nearest swara) — whether a held note between two raga notes is a deliberate foreign note or a meend that turns back is a judgement for the ear, not the code. Checked by ear on Yaman 1:44 and Ghulam Ali 5:17. 6–14% of notes per recording, almost all 2–3 frames.

A short (≤ 120 ms) dip to the next semitone outside the raga that returns to the same note (Yaman N n N, P d P) is a waver inside a held note: the three become one continuous note, so the player does not re-strike it (`absorb_wavers`, audited as `waver`). Only dips that stay on the held note's side of the dip note's centre are merged (85–91% of them); deeper dips stay as sung.

**Octave slips** (`_fix_octave_slips`, in `prepare_frames`): the pitch jumps about an octave between two adjacent 10 ms frames and jumps back within 120 ms, with steady pitch on both sides for at least 30 ms and at least as long as the slip — a tracker octave error, moved back (Ghulam Ali 11:54.0: N → "S" → n was N → S' → n). 48–190 per recording, mostly 20–60 ms. The 1.4 s-median octave fix before it misses these in sargam that spans an octave.

## Sam (`pipeline/track_sam.py`, `pipeline/refine_sam.py`)

`track_sam` finds each cycle's Sam from the tabla stem (`work/no_vocals.wav`), seeded by listener taps and vocal-mukhda anchors, and writes `data/<slug>/sam.json`. It works on a 20 ms grid, so `refine_sam` then puts each Sam on the onset of its Dha at 1 ms: where the dayan attack starts, as the knock is heard. Taps only move onto the onset of their stroke. A tracked Sam may move to a different stroke within 0.3 matra (at most 0.65 s), but only to a clear Dha (dayan knock plus a booming bayan) that also fits midway between its neighbouring Sams. Changed Sams keep the old time as `t_tracked`. Matching `sam` times in `bandish.json` move with them.

```bash
.venv/bin/python -m pipeline.refine_sam todi-ashwini-bhide --dry-run   # list the changes
```

`track_sam` runs it automatically (`--no-refine` to skip).

A Sam tapped in the player (**S**) is evidence for the whole grid, not a one-Sam patch. `serve.py` runs `pipeline.propagate_taps` 15 s after the tap. It first places the tap (`refine_sam.apply_taps`, below), then checks it against the tabla and works out why the Sam there was wrong:

- **Verify.** At fast laya, the matra beats are tracked and the taal's bayan/khali pattern (bass on the bhari matras, none on the khali) is folded over three cycles around the tap. At slow laya, the cycles either side of the tap are compared with the tabla pattern of cycles bounded by taps. A tap the tabla clearly puts 2+ matras elsewhere is *disputed*: it stays, nothing is propagated from it, and it is flagged.
- **Diagnose and re-solve.** Every computer-placed Sam between the tap and its neighbouring taps (or the section edge) is re-solved with the taps fixed: an anchored phase Viterbi over the beat grid (fast), or a cycle-pattern dynamic programme (slow), then snapped onto the Dha. Comparing old and new names the cause. *timing*: within 1.5 matra; the old Sams are kept, since that is this method's resolution. *phase*: right cycle length, drifted. *cycle*: wrong cycle length or laya, so Sams are added or removed. Only *phase* and *cycle* replace the stretch. Past the outermost taps the old grid's extent stands, and a Sam listed in `dropped_sams` is never re-created.
- **Widen or escalate.** If the laya now runs outside the section's `cycle_s_approx`, `taal.json` is widened so the player keeps counting. A disputed tap, or another taal's profile fitting the stretch clearly better, is a khayal-level question: it is listed under `needs_review` and the webhook asks the agent to reassess the taal or sections.

Every decision is logged in `sam.json` `tap_reviews`. On Desh, the 16 drut taps replayed from the old grid came out *cycle* (the tracker had kept ~5.3 s cycles after the laya rose to ~3.5 s at 35:15). The result matched a hand-checked grid for 156 of 170 Sams within 0.4 s, and 14 of 15 taps were confirmed (the 15th is 27:38, where the tabla is still settling).

Placing a tap (`pipeline.refine_sam --apply-taps` runs this step alone): the tap goes on the Dha just before it (taps lag the stroke by up to ~0.45 s). It replaces a Sam only when that Sam is in the same `taal.json` section and within half a cycle of it (two Sams are never that close); otherwise it adds a new Sam. Within 2 s of a section boundary a tap may replace a Sam on either side of it. Well inside a section, a computer-placed Sam left within half the section's cycle of a new tap is dropped as well, since it cannot also be a Sam; at a boundary nothing extra is dropped, because the last slow Sam and the first fast one can both be real a few seconds apart (Bhide: 4.2 s). Otherwise no other Sam moves. A tap the listener says was a mistake goes in `sam.json` `rejected_taps` and is never applied again. While the feedback box is open the player ignores its shortcuts: two Sams were once tapped by the "s" of "there is…" typed outside the box. Each tap is judged against the Sams as they were before, never against another tap, so a run of taps cannot replace one another in a chain. Two taps within a second count as one (the later wins). The player re-sends its whole tap list on every tap; a tap already applied (it matches a Sam's `t_tapped`) is skipped, so re-sends change nothing. Removing a tap in the player does not remove the Sam it made. A full `track_sam` re-track runs only for a recording that has no `sam.json` yet, because re-tracking a recording replaces Sams that were corrected by hand. On Bhide's Todi, 98 Sams moved 0–31 ms onto their stroke's onset (the tracker sat a median 9 ms early).

This pass only looks within a fraction of a matra, so it cannot catch a Sam that is a whole stroke-group out of phase. In Bhide's vilambit, the singer's Sam syllable ("yaa", a held komal Re) starts with the Sam Dha at every Sam confirmed by ear. Comparing the tabla's ±4 s pattern around each tracked Sam with the pattern around confirmed Sams found 6 Sams between 8:02 and 13:00 that were ~1.1 s early. Moving them onto the Dha where "yaa" starts evened that run's cycles to 42.2–43.4 s. 17:11, 18:36 and 21:18 were also moved by that check and are marked `"refine": "theka+yaa"`; 22:35.75 and 29:49.46 were placed by ear (`"listener"`). Sams that land in silence, or in a stretch of dense tabla fills, are left for a listener tap. In Umdekar's Yaman vilambit the Sam stroke itself is often soft, but the tabla always leads into it with strokes 4, 2 and 1 eighth-matras before (about 2.2, 1.1 and 0.55 s); six Sams were moved 0.15–0.5 s to where that lead-in fits (`"refine": "lead-in"`), which evened the cycles to a steady 57 s → 46 s. In its madhya teentaal the bayan barely registers on the tape, so those Sams were only put on their stroke onsets.

A vilambit theka can also be misread as a faster taal: its subdivisions repeat every few seconds. In Kalyan Chattopadhyay's Desh the first pass read 17:00–27:34 as madhya jhaptaal (~5.6 s cycles), but the singer's mukhda ("saavan gheri aai") returns on Sam every 47–58 s through that whole stretch, so the vilambit ektaal runs until the drut teentaal at 27:35. Sams there that the listener had not tapped were placed by matching each whole cycle of tabla (bayan, dayan and bayan resonance, resampled to the cycle) against the listener-tapped ektaal cycles, with cycle lengths kept smooth (`"refine": "theka-cycle"`; `corr` is that cycle's match). Tapped cycles score 0.34–0.55, and the same cycles shifted by two matras score 0.15–0.27.

## Where is it weakest? (`pipeline/report.py`)

```bash
python3 -m pipeline.report            # all performances; also writes data/<slug>/report.json
```

Per performance: how much of the time the voice stem is sounding is covered by notes, and the longest uncovered stretches; held notes outside the raga (when known); every listening-feedback entry as a pass/fail check ("no voice" → few notes, "continuous singing" → covered, "Sa'' not in the voice" → no notes two octaves up); and agreement with sung sargam where `sargam_labels.json` exists (Jasraj side A 0:00–0:39, written down by ear by a listener). Coverage needs the local voice stem.

## Tests

```bash
.venv/bin/python -m unittest discover tests
```

## Layout

```text
pipeline/     isolate → Sa → f0 → VAD → transcribe
player/       listen-along UI
deploy/       public-site config: which recordings are published, Vercel routing
tests/        pipeline unit tests
data/         per-performance audio + performance.json
```
