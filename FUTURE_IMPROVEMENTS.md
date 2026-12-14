# Future Improvements & Research Backlog

Structured backlog of concrete, ear-grounded upgrades uncovered while refining Phase Identification and Bandish/Sahitya Alignment across the 12-recording catalog.

Organized into four tracks:
1. [Phonetic Recognition](#1-phonetic-recognition)
2. [Sahitya / Bandish Recognition](#2-sahitya--bandish-recognition)
3. [Sam Marking & Taal Tracking](#3-sam-marking--taal-tracking)
4. [Phase Identification](#4-phase-identification)

---

## 1. Phonetic Recognition

### 1.1 High-Register Phonetic Roll (`> 300 Hz` / Taar Saptak & Female Vocals)
- **Observed bottleneck:** `MMS_FA` (`wav2vec2`) is trained on normal speaking pitch (`85–250 Hz`). When a singer climbs above `~320–420 Hz` in **Taar Saptak** (e.g. `desh-kalyan-chattopadhyay` `34:06–34:26`, `355–419 Hz`) or on upper-register female vocals, wide harmonic spacing (~400 Hz) undersamples speech formants and `MMS_FA` dumps `> 92%` probability onto the CTC blank token. High-register `Sargam` and Taar `Antara` lyrics then look like *aakaar*.
- **Proposed solution:**
  - Detect sustained high-F0 vocal stretches (`> 300 Hz`) and pitch-shift those segments down **5–7 semitones** into speaking range (`130–220 Hz`, duration-preserving) before running `MMS_FA`, fusing shifted and unshifted frame posteriors.
  - Longer term: evaluate a singing-trained phonetic CTC encoder alongside `MMS_FA`.

---

## 2. Sahitya / Bandish Recognition

### 2.1 Clipped 2-Word Drut Mukhda Sam Touches (Bottom Lyric Bar)
- **Observed behavior:** In fast Drut `Sargam` stretches (e.g. `desh-kalyan-chattopadhyay` `31:33.8–31:36.3` and `31:58.2–32:00.5`), the singer briefly touches the opening words of the Mukhda (*"badariyaa gheri"*) onto Sam and immediately resumes `Sargam` without dwelling on the Sam word (*"aayi"*).
- **Proposed solution:** Keep `#phase-line` steady as `Sargam` (no 2 s flicker), while optionally allowing a verified 2-word Mukhda prefix landing right before Sam to softly pulse `#bandish-line` at the bottom.

### 2.2 Off-Sam *Bol-Alap / Bol-Baant* Mukhda Line Tracking
- **Observed behavior:** During `Bol-Alap` (e.g. `desh-kalyan-chattopadhyay` `35:06–35:14`), the singer elaborates the Mukhda words (*"Kaari badariyaa gheri aayi"*) deliberately delayed `+0.8–0.9 s` behind Sam across consecutive cycles.
- **Proposed solution:** Keep the top phase as `Bol-Alap`, while allowing line tracking to highlight the elaborated Sthayi/Antara text in `#bandish-line` using lag-tolerant melodic + phonetic verification.

### 2.3 Guarding High-MAE Sthayi Collisions Against Strong Antara Matches
- **Observed behavior:** At `desh-kalyan-chattopadhyay` `34:55.9–34:59.9` (`taar_frac = 0.80`), `antara[0]` (*"daamini chamak janaayi"*) scored `0.427`, whereas Pass 1 accepted Sthayi `Kaari badariyaa` at `0.312` despite an `817 c` pitch MAE against the Sthayi Mukhda template.
- **Proposed solution:** When a raw Sthayi Mukhda match has extreme melodic disagreement (`p_mae > 450 c`) and a curated Antara line beats it cleanly, prefer the Antara line.

### 2.4 Curated Sahitya Verification — `desh-kalyan-chattopadhyay` Drut `sthayi[1]` Mismatch
- **Observed discrepancy (verified by ear):** In `data/desh-kalyan-chattopadhyay/bandish.json` Drut section (*"Kaari badariyaa gheri aayi"*), `sthayi[1]` is currently listed as *"Piya bin laage naa mora jiyaa"* (`पिया बिन लागे ना मोरा जिया`). However, at **`30:16–30:22`** Pt. Kalyan Chattopadhyay clearly sings ***"Chahun or andhiyaari chhaayi"*** as the second line of the Bandish.
- **Proposed solution:** Re-verify the full Drut Sthayi and Antara lyrics of `desh-kalyan-chattopadhyay` by ear against the recording, update `bandish.json`, and re-run `align_bandish` + `analyze_performance`.

---

## 3. Sam Marking & Taal Tracking

### 3.1 Automated `sam_word` Landing Drift Auditing
- **Observed signal:** In accelerating Drut passages (e.g. `desh-kalyan-chattopadhyay` `35:04–35:14`, as cycles tighten from `4.63 s → 4.28 s → 3.80 s`), two consecutive Mukhda cadences landed `+0.8–0.9 s` after tracked Sams (`35:08.32`, `35:12.77`) before snapping dead-on at `35:24.83`.
- **Proposed solution:** Add a `sam_word` landing offset check inside `pipeline/audit_sam.py` that flags stretches where verified Mukhda `sam_word` landings systematically drift from tracked tabla Sams across 3+ consecutive cycles.

---

## 4. Phase Identification

### 4.1 High-Register `Sargam` / `Sargam Taan` Continuity
- **Observed gap:** In `desh-kalyan-chattopadhyay` `34:06–34:26` (`355–419 Hz`), continuous Taar-register Sargam splits across `Vistar` → `Taar Saptak` → `Vistar` because `MMS_FA` blanks out consonants above `320 Hz`.
- **Proposed solution:** Once **1.1 (high-F0 pitch-shifted `MMS_FA`)** restores consonant posteriors in Taar Saptak, re-evaluate continuous high-register Sargam without loosening low/mid-register precision.

### 4.2 *Bol-Baant* / Syncopated Bandish Play Inside Drut `Bol-Alap`
- **Observed nuance:** Fast Drut passages where the singer plays rhythmically with Mukhda words across avartans (`35:01–35:15`) sit between slow lyrical `Bol-Alap` and fast `Bol-Taan`.
- **Proposed solution:** Explore whether cycle-locked rhythmic bol bursts warrant a distinct cue in `player/basics.html`.

### 4.3 Sparse Held-Note Sargam Cadences Before Mukhda
- **Observed gap (parked for later):** At `shuddh-kalyan-amit-mukherjee` `26:19–26:27` (Avartan 1 tail before Mukhda *"E karam"*), Pt. Amit Mukherjee sings slow, sparse swara names with a long ~3 s held *"Saaaa..."* followed by *"Dha Pa Dha"* into the Mukhda (`26:27`). Because consonant density drops during the sustained vowel and the phrase flows directly into the Mukhda without a following Sargam section to bridge to, it stays `Vistar` (similarly brief pre-/post-Mukhda edge gaps at `25:29–25:40` and `27:24–27:30`).
- **Proposed solution:** Revisit only if a singing-trained phonetic encoder (**1.1**) can cleanly separate sparse held swara names from *aakaar* without triggering false positives on Hindi lyrics.
