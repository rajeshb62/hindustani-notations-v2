# Future Improvements & Research Backlog

Structured backlog of concrete, empirically motivated upgrades uncovered while building and auditing automated Phase Identification, Layer-2 Utterance Roll, and Layer-3 Bandish/Sahitya Alignment across the 12-recording catalog.

Organized into four dedicated tracks for future improvement runs:
1. [Utterance & Phonetic Recognition (Layer 1 & Layer 2)](#1-utterance--phonetic-recognition-layer-1--layer-2)
2. [Sahitya / Bandish Recognition (Layer 3)](#2-sahitya--bandish-recognition-layer-3)
3. [Sam Marking & Taal Tracking](#3-sam-marking--taal-tracking)
4. [Phase Identification](#4-phase-identification)

---

## 1. Utterance & Phonetic Recognition (Layer 1 & Layer 2)

### 1.1 High-Register Phonetic Roll (`> 300 Hz` / Taar Saptak & Female Vocals)
- **Observed bottleneck:** `MMS_FA` (`wav2vec2`) is trained on normal speaking pitch (`85–250 Hz`). When a singer climbs above `~320–420 Hz` in **Taar Saptak** (e.g. `desh-kalyan-chattopadhyay` `34:06–34:26`, `355–419 Hz`) or on upper-register female vocals, wide harmonic spacing (~400 Hz) undersamples speech formants and `MMS_FA` dumps `> 92%` probability onto the CTC blank token (`tot_cons` drops ~3× even while weak `p = 0.04–0.10` posteriors remain pitch-synchronized). High-register `Sargam` and Taar `Antara` lyrics then look like pure *aakaar* to Layer 2 and downstream stages.
- **Proposed solution:**
  - Detect sustained high-F0 vocal stretches (`> 300 Hz` from `performance.json` / CREPE) and pitch-shift those segments down **5–7 semitones** into speaking range (`130–220 Hz`, time-aligned / duration-preserving) before running `MMS_FA`, fusing shifted and unshifted frame posteriors (max or confidence-weighted blend).
  - Longer term: evaluate a singing-trained phonetic CTC encoder alongside `MMS_FA`.

### 1.2 Slow-Sargam Consonant-to-Vowel Lead Window
- **Observed signal:** Spot-checking crisp Sargam consonants in `shuddh-kalyan-amit-mukherjee` showed consonant onsets often lead swara pitch arrival by `150–190 ms`, slightly past the current `[+20 ms, +120 ms]` discrete `match_pulses` window in `pipeline/analyze_performance.py`.
- **Proposed solution:** Test widening or velocity-adapting the consonant→swara match window (`+20..+180 ms` in slow/medium tempo, tighter in fast `Sargam Taan`) while verifying zero false-positive drift on bandish stretches (`todi-ashwini-bhide`, `malkauns-prabha-atre` `0:34–0:39`).

### 1.3 Tempo-Invariant Layer-2 Repeating-Bol Clustering
- **Observed behavior:** `pipeline/utterance_roll.py` clusters repeating bol utterances within a section, which is very effective in steady tempo, but rapid Drut tempo acceleration (`5.1 s → 3.5 s`) and clipped 2.5 s Mukhda breaths can split fast vs slow renditions of the same refrain into separate clusters or unclustered singletons.
- **Proposed solution:** Normalize utterance pitch/phonetic signatures by utterance duration (phase-warped contour + bag-of-phonemes) when computing cluster affinity so fast late-Drut refrains merge cleanly into the same cluster as early-Drut statements.

---

## 2. Sahitya / Bandish Recognition (Layer 3)

### 2.1 Unmatched Repeating Refrains & Sahitya Coverage Audit
- **Observed behavior:** Layer 2 (`utterance_roll.json`) can cluster a repeating Antara or variant composition refrain even when Layer 3 (`align_bandish.py`) cannot match it to any curated line in `bandish.json` (e.g. `desh-kalyan-chattopadhyay` Cluster 3 at `33:34.7–33:39.7`, `34:26.6–34:31.4`, `34:31.4–34:36.1`, where `expression.json` marks `Bandish` on top while both `#bandish-line` and the Sahitya drawer stay quiet).
- **Proposed solution:**
  - Emit a lightweight build-time `bandish_gaps` report listing repeating Layer-2 clusters with `bandish_match = None` (timestamps, swaras, consensus phonetics) so missing stanzas or gharana text variants can be verified and added to curated `bandish.json` lyrics.
  - Pair with **1.1 (high-F0 pitch-shifted `MMS_FA`)** so Taar-register Antara refrains align directly to curated Antara lines.
  - Optionally show a subtle bottom-bar cue (`ANTARA · Refrain`) when an unmatched repeating cluster fires after `antara_start`, while keeping the Sahitya drawer strictly highlighted only on verified lines.

### 2.2 Clipped 2-Word Drut Mukhda Sam Touches (Bottom Lyric Bar)
- **Observed behavior:** In fast Drut `Sargam` stretches (e.g. `desh-kalyan-chattopadhyay` `31:33.8–31:36.3` and `31:58.2–32:00.5`), the singer briefly touches the opening words of the Mukhda (*"badariyaa gheri"*) onto Sam and immediately resumes `Sargam` without dwelling on the Sam word (*"aayi"*).
- **Proposed solution:** Keep `#phase-line` steady as `Sargam` (no 2 s flicker), while optionally allowing a verified 2-word Mukhda prefix landing right before Sam to softly pulse `#bandish-line` at the bottom.

### 2.3 Off-Sam *Bol-Alap / Bol-Baant* Mukhda Line Tracking
- **Observed behavior:** During `Bol-Alap` (e.g. `desh-kalyan-chattopadhyay` `35:06–35:14`), the singer elaborates the Mukhda words (*"Kaari badariyaa gheri aayi"*) deliberately delayed `+0.8–0.9 s` behind Sam across consecutive cycles (`MMS_FA` decoded `'kalipakleliigahake'`, Pass-1 score `0.299`, pitch MAE drops from `458 c → 150 c` at `+0.9 s` lag).
- **Proposed solution:** Keep the top phase as `Bol-Alap` (accurate musically), while allowing Pass 3 (`_align_section_lines`) to highlight the elaborated Sthayi/Antara text in `#bandish-line` using lag-tolerant melodic + phonetic verification so listeners see *which* words are being developed.

### 2.4 Guarding High-MAE Sthayi Collisions Against Strong Antara Matches
- **Observed behavior:** At `desh-kalyan-chattopadhyay` `34:55.9–34:59.9` (`taar_frac = 0.80`), Pass 3 scored `antara[0]` (*"daamini chamak janaayi"*) at `0.427` (`[0.46, 0.34, 0.49]`), whereas Pass 1 accepted Sthayi `Kaari badariyaa` at `0.312` despite an `817 c` pitch MAE against the Sthayi Mukhda template (it survived because `ph_cos = 0.67 >= 0.62`).
- **Proposed solution:** In Pass 2/3, when a raw Sthayi Mukhda match has extreme melodic disagreement (`p_mae > 450 c`, > 4.5 semitones off the Mukhda tune!) and a curated Antara line beats it cleanly in Pass 3, prefer the Antara line rather than mislabeling a Taar Antara landing as the Sthayi Mukhda.

### 2.5 Curated Sahitya Verification — `desh-kalyan-chattopadhyay` Drut `sthayi[1]` Mismatch
- **Observed discrepancy (verified by ear):** In `data/desh-kalyan-chattopadhyay/bandish.json` Drut section (*"Kaari badariyaa gheri aayi"*), `sthayi[1]` is currently listed as *"Piya bin laage naa mora jiyaa"* (`पिया बिन लागे ना मोरा जिया`), followed by Antara *"Chahun disi se daamini chamak janaayi"* / *"Koyal kuhu-kuhu hiya mein birahaa agan badhaayi"*. However, at **`30:16–30:22`** Pt. Kalyan Chattopadhyay clearly sings ***"Chahun or andhiyaari chhaayi"*** as the second line of the Bandish (not *"Piya bin laage naa mora jiyaa"*), which also caused a previous regression check to mislabel `30:16–30:22` as `Bol-Alap`.
- **Proposed solution:** Re-verify the full Drut Sthayi and Antara lyrics of `desh-kalyan-chattopadhyay` by ear against the recording, update `bandish.json` (`sthayi` / `antara` text & Devanagari), and re-run `align_bandish` + `analyze_performance` on `desh-kalyan-chattopadhyay`.

---

## 3. Sam Marking & Taal Tracking

### 3.1 Layer 2 / Layer 3 → Sam Bootstrapping (New Recordings)
- **Observed opportunity:** Onboarding brand-new recordings (especially ati-vilambit or weak-tabla tapes) currently relies on pitch-only `pipeline/find_mukhda.py` or manual seed taps.
- **Proposed solution:** Fuse Layer-1 `phonetic_roll.npz` and Layer-2 repeating bol clusters into `pipeline/find_mukhda.py` so even melodically varied Mukhda returns lock onto Sam automatically with zero manual taps.

### 3.2 Automated `sam_word` Landing Drift Auditing
- **Observed signal:** In accelerating Drut passages (e.g. `desh-kalyan-chattopadhyay` `35:04–35:14`, as cycles tighten from `4.63 s → 4.28 s → 3.80 s`), two consecutive Mukhda cadences landed `+0.8–0.9 s` after tracked Sams (`35:08.32`, `35:12.77`) before snapping dead-on at `35:24.83`.
- **Proposed solution:** Add a cross-layer `sam_word` landing offset audit inside `pipeline/audit_sam.py` that flags local stretches where verified Mukhda `sam_word` landings systematically drift from tracked tabla Sams — distinguishing brief artistic *atita* play (1–2 cycles) from genuine tabla-tracker phase drift (3+ cycles).

---

## 4. Phase Identification

### 4.1 High-Register `Sargam` / `Sargam Taan` Continuity
- **Observed gap:** In `desh-kalyan-chattopadhyay` `34:06–34:26` (`355–419 Hz`), continuous Taar-register Sargam currently splits across `Vistar` → `Taar Saptak` → `Vistar` because `MMS_FA` blanks out consonants above `320 Hz`.
- **Proposed solution:** Once **1.1 (high-F0 pitch-shifted `MMS_FA`)** restores consonant posteriors in Taar Saptak, re-evaluate `detect_phases` + `specialize_phases` so continuous high-register Sargam stays unified without loosening low/mid-register Sargam precision.

### 4.2 *Bol-Baant* / Syncopated Bandish Play Inside Drut `Bol-Alap`
- **Observed nuance:** Fast Drut passages where the singer plays rhythmically with Mukhda words across avartans (`35:01–35:15`) sit between slow lyrical `Bol-Alap` and fast `Bol-Taan`.
- **Proposed solution:** Explore whether cycle-locked rhythmic bol bursts (`1200–1900 c/s`, high consonant rate, repeated Sthayi words) warrant a confidence-gated sub-distinction or richer phase explanation cue in `player/basics.html`.

### 4.3 Golden Audited Regression Suite in `evals/`
- **Observed lesson:** Throughout this worktree, auditing real musical timestamps across `desh-kalyan-chattopadhyay`, `yaman-madhav-umdekar`, `todi-ashwini-bhide`, and `malkauns-prabha-atre` caught subtle regressions immediately (e.g. `binary_closing` edge erosion, single-Sam tempo jitter, island absorption of confident Sargam).
- **Proposed solution:** Formalize our audited golden-spot invariants (Sargam precision, Mukhda recall/rejection, Antara tagging, anti-flicker `rapid_4_in_12s`) as an automated `evals/phase_bandish_audit.py` regression script runnable in CI and before every future improvement commit.

### 4.4 Sparse Held-Note Sargam Cadences Before Mukhda
- **Observed gap (parked for later):** At `shuddh-kalyan-amit-mukherjee` `26:19–26:27` (Avartan 1 tail before Mukhda *"E karam"*), Pt. Amit Mukherjee sings slow, sparse swara names with a long ~3 s held *"Saaaa..."* followed by *"Dha Pa Dha"* into the Mukhda (`26:27`). Because consonant density drops during the sustained vowel and the phrase flows directly into the Mukhda breath without a following Sargam section to bridge to, it currently stays `Vistar` (similarly brief pre-Mukhda / post-Mukhda edge gaps at `25:29–25:40` and `27:24–27:30`).
- **Proposed solution:** Revisit only if a clean, high-precision utterance-level Sargam detector emerges (e.g. from a singing-trained phonetic encoder in **1.1**) that can distinguish sparse held swara names from *aakaar* without triggering false positives on Hindi lyrics.
