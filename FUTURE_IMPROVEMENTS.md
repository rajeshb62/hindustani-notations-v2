# Future Improvements & Research Backlog

Open list of concrete, empirically motivated upgrades identified while auditing the 12-recording catalog.

---

## 1. Layer 1 — High-Register Phonetic Roll (`> 300 Hz` / Taar Saptak & Female Vocals)
- **Observed bottleneck:** `MMS_FA` (`wav2vec2`) is trained on normal speaking pitch (`85–250 Hz`). When a singer climbs above `~320–420 Hz` in **Taar Saptak** (e.g. `desh-kalyan-chattopadhyay` `34:06–34:26`, `355–419 Hz`) or on upper-register female vocals, wide harmonic spacing (~400 Hz) undersamples speech formants and `MMS_FA` dumps `> 92%` probability onto the CTC blank token (`tot_cons` drops ~3× even while weak `p = 0.04–0.10` posteriors remain pitch-synchronized). High-register `Sargam` then looks like pure *aakaar* to Layer 2 and Phase Detection.
- **Proposed solution:**
  - Detect sustained high-F0 vocal stretches (`> 300 Hz` from `performance.json` / CREPE) and pitch-shift those segments down **5–7 semitones** into speaking range (`130–220 Hz`, time-aligned / duration-preserving) before running `MMS_FA`, fusing the shifted and unshifted posteriors (max or confidence-weighted blend per frame).
  - Longer term: evaluate a singing-adapted phonetic CTC encoder alongside `MMS_FA`.

## 2. Layer 1 — Slow-Sargam Consonant-to-Vowel Lead Window
- **Observed signal:** Spot-checking crisp Sargam consonants in `shuddh-kalyan-amit-mukherjee` showed consonant onsets often lead pitch arrival by `150–190 ms`, slightly past the current `[+20 ms, +120 ms]` discrete `match_pulses` window in `pipeline/analyze_performance.py`.
- **Proposed solution:** Test widening or velocity-adapting the consonant→swara match window (`+20..+180 ms` in slow/medium tempo, tighter in fast `Sargam Taan`) while verifying zero false-positive drift on bandish stretches (`todi-ashwini-bhide`, `malkauns-prabha-atre` `0:34–0:39`).

## 3. Layer 2 / Layer 3 — Clipped Drut Mukhda Sam Touches (Bottom Lyric Bar)
- **Observed behavior:** In fast Drut `Sargam` stretches (e.g. `desh-kalyan-chattopadhyay` `31:33.8–31:36.3` and `31:58.2–32:00.5`), the singer briefly touches the first words of the Mukhda (*"badariyaa gheri"*) onto Sam and immediately jumps back into `Sargam` without holding the Sam word (*"aayi"*).
- **Proposed solution:** Keep the top `#phase-line` steady as `Sargam` (no 2 s flicker), while optionally allowing a 2-word Mukhda prefix match (`"badariyaa gheri"`) right before Sam to softly pulse `#bandish-line` at the bottom.

## 4. Layer 2 / Layer 3 → Sam Bootstrapping & Drift Auditing (New Recordings)
- **Observed opportunity:** Existing 12 recordings already have audited `sam.json` files, but onboarding brand-new recordings (especially ati-vilambit or weak-tabla tapes) currently relies on pitch-only `pipeline/find_mukhda.py` or manual seed taps.
- **Proposed solution:**
  - Fuse Layer-1 `phonetic_roll.npz` / Layer-2 repeating bol clusters into `pipeline/find_mukhda.py` so melodic variations of the Mukhda still lock onto Sam with zero manual taps.
  - Add a verified `sam_word` landing drift check into `pipeline/audit_sam.py`.

## 5. Layer 2 / Layer 3 / UI — Unmatched Repeating Refrains & Sahitya Coverage
- **Observed behavior:** Layer 2 (`utterance_roll.json`) can cluster a repeating Antara or variant composition refrain even when Layer 3 (`align_bandish.py`) cannot match it to any curated line in `bandish.json` (e.g. `desh-kalyan-chattopadhyay` Cluster 3 at `33:34.7–33:39.7`, `34:26.6–34:31.4`, `34:31.4–34:36.1`, where `expression.json` marks `Bandish` on top while both `#bandish-line` and the Sahitya drawer stay quiet).
- **Proposed solution (for a future Sahitya / Bol improvement run):**
  - Emit a lightweight build-time `bandish_gaps` report listing repeating Layer-2 clusters with `bandish_match = None` (timestamps, swaras, consensus phonetics) so missing stanzas or gharana text variants can be verified and added to curated `bandish.json` lyrics.
  - Pair with Upgrade #1 (high-F0 pitch-shifted `MMS_FA`) so Taar-register Antara refrains align directly to curated Antara lines.
  - Optionally display a subtle bottom-bar cue (`ANTARA · Refrain`) when a repeating cluster is detected after `antara_start` without a curated text match, while keeping the Sahitya drawer strictly matched to verified lines.

