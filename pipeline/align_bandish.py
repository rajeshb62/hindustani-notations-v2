#!/usr/bin/env python3
"""Spot known bandish mukhda / sthayi / antara occurrences around tracked Sams.

Reads:
  data/<slug>/bandish.json   (curated mukhda/sthayi/antara phrases per section)
  data/<slug>/sam.json       (tracked Sam timestamps)
  data/<slug>/work/vocals.wav (isolated vocal stem)

Uses torchaudio's multilingual MMS_FA forced aligner with wildcard padding ("*")
around each Sam window to distinguish genuine bandish mukhda returns from
wordless aakaar, sargam, or taan passages, and writes detected `occurrences`
back into data/<slug>/bandish.json.

    .venv/bin/python -m pipeline.align_bandish todi-paluskar-side-a
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .run import DATA


def _clean_words(text: str) -> list[str]:
    """Normalize romanized bol text to MMS_FA lowercase ASCII word tokens."""
    s = text.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    return [w for w in s.split() if w]


def _load_aligner():
    bundle = torchaudio.pipelines.MMS_FA
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = bundle.get_model(with_star=True).to(device)
    model.eval()
    return bundle, device, model, bundle.get_tokenizer(), bundle.get_aligner()


def _spot_window(
    wav_path: Path,
    t0: float,
    t1: float,
    words: list[str],
    bundle,
    device,
    model,
    tokenizer,
    aligner,
    info_sr: int,
    info_frames: int,
) -> tuple[float, float, float, list[float]]:
    """Return (mean_score, start_s, end_s, per_word_scores) for `words` inside [t0, t1]."""
    i0 = max(0, int(round(t0 * info_sr)))
    i1 = min(info_frames, int(round(t1 * info_sr)))
    if i1 - i0 < int(0.35 * info_sr) or not words:
        return 0.0, t0, t1, []
    y, _ = sf.read(wav_path, start=i0, stop=i1, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # Skip near-silent vocal frames (instrumental interlude)
    if float(np.sqrt(np.mean(y * y))) < 0.008:
        return 0.0, t0, t1, []
    wf = torch.from_numpy(y).unsqueeze(0)
    if info_sr != bundle.sample_rate:
        wf = torchaudio.functional.resample(wf, info_sr, bundle.sample_rate)
    with torch.inference_mode():
        emission, _ = model(wf.to(device))
        emission = emission[0].cpu()
    toks = tokenizer(["*"] + words + ["*"])
    spans = aligner(emission, toks)[1:-1]
    actual_t0 = i0 / info_sr
    actual_dur = (i1 - i0) / info_sr
    ratio = actual_dur / max(1, emission.shape[0])
    w_scores: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    for sp in spans:
        if not sp:
            w_scores.append(0.0)
            continue
        w_scores.append(float(np.mean([s.score for s in sp])))
        starts.append(actual_t0 + sp[0].start * ratio)
        ends.append(actual_t0 + sp[-1].end * ratio)
    if not starts:
        return 0.0, actual_t0, actual_t0 + actual_dur, w_scores
    return float(np.mean(w_scores)), min(starts), max(ends), w_scores


def align_bandish(slug: str, *, aligner_ctx=None) -> dict:
    d = DATA / slug
    bpath = d / "bandish.json"
    spath = d / "sam.json"
    wav = d / "work" / "vocals.wav"
    if not bpath.exists():
        raise FileNotFoundError(f"Missing {bpath}")
    if not spath.exists():
        raise FileNotFoundError(f"Missing {spath}")
    if not wav.exists():
        raise FileNotFoundError(f"Missing {wav}")

    bandish = json.loads(bpath.read_text())
    sams = [float(s["t"]) for s in json.loads(spath.read_text()).get("sams", [])]
    corr_path = d / "corrections.json"
    no_voice: list[tuple[float, float]] = []
    if corr_path.exists():
        no_voice = [(float(r["start"]), float(r["end"])) for r in json.loads(corr_path.read_text()).get("no_voice", [])]
    info = sf.info(wav)
    bundle, device, model, tokenizer, aligner = aligner_ctx if aligner_ctx is not None else _load_aligner()

    for sec in bandish.get("sections", []):
        if sec.get("kind") in ("tarana", "chhota-khayal") and not sec.get("spot_bol"):
            continue
        s_start = float(sec.get("start", 0.0))
        s_end = float(sec.get("end", info.duration))
        spot_text = sec.get("spot_bol") or sec.get("mukhda") or ""
        words = _clean_words(spot_text)
        ant_words = _clean_words(sec.get("antara_spot_bol") or "")
        ant_start = sec.get("antara_start")
        pre_s = float(sec.get("pre_sam_s", 3.5))
        post_s = float(sec.get("post_sam_s", 1.2))
        min_score = float(sec.get("min_score", 0.28))

        sec_sams = [t for t in sams if s_start - 2.0 <= t <= s_end + 2.0]
        occs: list[dict] = []
        all_scores: list[float] = []
        for t_sam in sec_sams:
            if any(a <= t_sam <= b for a, b in no_voice):
                all_scores.append(0.0)
                continue
            sc, ws, we, w_scores = _spot_window(
                wav,
                t_sam - pre_s,
                t_sam + post_s,
                words,
                bundle,
                device,
                model,
                tokenizer,
                aligner,
                info.samplerate,
                info.frames,
            )
            best_sc, best_ws, best_we, best_w = sc, ws, we, w_scores
            best_words = words
            if ant_words and (ant_start is None or t_sam >= float(ant_start) - 18.0):
                asc, aws, awe, aw_scores = _spot_window(
                    wav,
                    t_sam - pre_s,
                    t_sam + post_s,
                    ant_words,
                    bundle,
                    device,
                    model,
                    tokenizer,
                    aligner,
                    info.samplerate,
                    info.frames,
                )
                if asc > best_sc and sum(1 for x in aw_scores if x >= 0.25) >= max(1, (len(ant_words) + 1) // 2):
                    best_sc, best_ws, best_we, best_w = asc, aws, awe, aw_scores
                    best_words = ant_words
            all_scores.append(best_sc)
            # Also require the anchor lead-in words to have real phonetic support (not just 1 lucky vowel)
            strong_words = sum(1 for x in best_w if x >= 0.25)
            need_strong = max(1, (len(best_words) + 1) // 2)
            if best_sc >= min_score and strong_words >= need_strong:
                occs.append(
                    {
                        "sam": round(t_sam, 3),
                        "start": round(max(s_start, best_ws - 0.15), 3),
                        "end": round(min(s_end, max(best_we, t_sam + 0.65) + 0.35), 3),
                        "score": round(best_sc, 3),
                    }
                )
        sec["occurrences"] = occs
        sec["stats"] = {
            "sams_checked": len(sec_sams),
            "detected": len(occs),
            "median_detected_score": round(float(np.median([o["score"] for o in occs])), 3) if occs else 0.0,
            "median_all_score": round(float(np.median(all_scores)), 3) if all_scores else 0.0,
        }

    bpath.write_text(json.dumps(bandish, indent=1, ensure_ascii=False))
    return bandish


def main() -> None:
    ap = argparse.ArgumentParser(description="Align known bandish mukhdas around tracked Sams using MMS_FA.")
    ap.add_argument("slugs", nargs="+", help="Recording folder name(s) under data/")
    args = ap.parse_args()
    ctx = _load_aligner()
    for slug in args.slugs:
        out = align_bandish(slug, aligner_ctx=ctx)
        print(f"=== {slug} bandish alignment ===", flush=True)
        for sec in out.get("sections", []):
            st = sec.get("stats", {})
            if not st:
                continue
            print(
                f"  {sec.get('laya', '?'):12s} · \"{sec.get('mukhda', '')}\" · "
                f"{st.get('detected', 0)}/{st.get('sams_checked', 0)} Sams detected "
                f"(med det={st.get('median_detected_score', 0):.3f}, med all={st.get('median_all_score', 0):.3f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
