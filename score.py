#!/usr/bin/env python
"""Score generated TTS audio on Higgs-Multilingual-Eval.

Expects the layout produced by prepare_inputs.py (data/) and your TTS
(outputs/<lang>/<id>.wav); see AGENTS.md. Writes per-sample, per-language,
and summary results to results/.

Usage:
    python score.py                          # all languages present in outputs/
    python score.py --langs cy th zh         # subset
    python score.py --no-sim                 # skip speaker similarity
    python score.py --config my_config.yaml
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.wer import calculate_cer, calculate_wer  # noqa: E402

REF_SCORES_PATH = Path(__file__).resolve().parent / "utils" / "reference_scores.json"

# Tier 1 = languages where the ASR transcriber is reliable on the reference
# audio itself (macro WER <= this threshold, in %); Tier 2 = the rest.
TIER1_MAX_REF_WER = 7.0


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_rows(data_dir: Path, lang: str) -> list[dict]:
    jsonl = data_dir / f"{lang}.jsonl"
    if not jsonl.exists():
        sys.exit(f"error: {jsonl} not found — run prepare_inputs.py first")
    with open(jsonl) as f:
        return [json.loads(line) for line in f]


def resolve_outputs(rows: list[dict], out_lang_dir: Path, allow_partial: bool) -> list[dict]:
    """Attach each row's generated-audio path; fail loudly on missing files."""
    missing = [r["id"] for r in rows if not (out_lang_dir / f"{r['id']}.wav").exists()]
    if missing and not allow_partial:
        sys.exit(
            f"error: {len(missing)} missing output wav(s) in {out_lang_dir} "
            f"(e.g. {missing[:5]}). Generate them, or pass --allow-partial to "
            "score only the samples that exist."
        )
    rows = [r for r in rows if r["id"] not in set(missing)]
    if not rows:
        sys.exit(f"error: no output wavs found in {out_lang_dir}")
    for r in rows:
        r["output_wav"] = str(out_lang_dir / f"{r['id']}.wav")
    return rows


def get_transcripts(lang: str, rows: list[dict], transcripts_dir: Path,
                    asr, overwrite: bool) -> dict[str, str]:
    """Transcribe generated audio, with a per-language on-disk cache."""
    cache_path = transcripts_dir / f"{lang}.jsonl"
    if cache_path.exists() and not overwrite:
        cached = {}
        with open(cache_path) as f:
            for line in f:
                rec = json.loads(line)
                cached[rec["id"]] = rec["transcript"]
        if all(r["id"] in cached for r in rows):
            print(f"[{lang}] using cached transcripts ({cache_path})")
            return cached

    print(f"[{lang}] transcribing {len(rows)} wavs ...")
    hyps = asr.transcribe([r["output_wav"] for r in rows], lang=lang)
    transcripts = {r["id"]: h for r, h in zip(rows, hyps)}
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "transcript": transcripts[r["id"]]},
                               ensure_ascii=False) + "\n")
    return transcripts


def load_reference_scores() -> dict[str, dict]:
    """Per-language reference-audio ASR scores ({lang: {"wer": %, "cer": %}})."""
    if REF_SCORES_PATH.exists():
        with open(REF_SCORES_PATH) as f:
            return json.load(f)["scores"]
    return {}


def load_tiers() -> dict[str, int]:
    """Tiers derived from reference-audio WER (see TIER1_MAX_REF_WER)."""
    return {lang: (1 if s["wer"] <= TIER1_MAX_REF_WER else 2)
            for lang, s in load_reference_scores().items()}


def macro(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r[key] is not None]
    return sum(vals) / len(vals) if vals else None


def build_summary(per_language: list[dict], tiers: dict[str, int]) -> dict:
    groups = {"All": per_language}
    if tiers:
        groups = {
            "Tier 1": [r for r in per_language if r["tier"] == 1],
            "Tier 2": [r for r in per_language if r["tier"] == 2],
            "All": per_language,
        }
    return {
        name: {
            "n_langs": len(rows_),
            "wer": macro(rows_, "wer"),
            "cer": macro(rows_, "cer"),
            "wer_micro": macro(rows_, "wer_micro"),
            "cer_micro": macro(rows_, "cer_micro"),
            "sim": macro(rows_, "sim"),
            # Reference-audio ASR scores over the same language group, for
            # reporting alongside the TTS scores (transcriber contribution).
            "ref_wer": macro(rows_, "ref_wer"),
            "ref_cer": macro(rows_, "ref_cer"),
        }
        for name, rows_ in groups.items() if rows_
    }


def write_results(results_dir: Path, per_sample: list[dict],
                  per_language: list[dict], summary: dict) -> None:
    """(Re)write all three results files; called after every language."""
    with open(results_dir / "per_sample.jsonl", "w") as f:
        for rec in per_sample:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(results_dir / "per_language.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["language", "n", "wer", "cer",
                                          "wer_micro", "cer_micro", "sim",
                                          "ref_wer", "ref_cer", "tier"])
        w.writeheader()
        w.writerows(per_language)

    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--langs", nargs="*", help="languages to score (default: all in outputs/)")
    ap.add_argument("--no-sim", action="store_true", help="skip speaker similarity")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score only the output wavs that exist instead of failing")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe even if cached transcripts exist")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["paths"]["data_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    langs = args.langs or sorted(p.name for p in outputs_dir.iterdir() if p.is_dir())
    if not langs:
        sys.exit(f"error: no language directories found in {outputs_dir}")
    print(f"Scoring {len(langs)} language(s): {' '.join(langs)}")

    print(f"Loading {cfg['asr']['model_card']} ...")
    from utils.omni_asr import OmnilingualASR
    asr = OmnilingualASR(model_card=cfg["asr"]["model_card"],
                         device=cfg["asr"]["device"],
                         batch_size=cfg["asr"]["batch_size"])

    sim_model = None
    if not args.no_sim:
        finetune = cfg["paths"].get("wavlm_finetune_path")
        if not finetune or not Path(finetune).exists():
            sys.exit(
                "error: paths.wavlm_finetune_path not found — download "
                "wavlm_large_finetune.pth (see README) and set the path in your "
                "config, or pass --no-sim."
            )
        print("Loading WavLM speaker-similarity model ...")
        from utils.speaker_sim import WavLMSpeakerVerifier, calculate_similarity
        sim_model = WavLMSpeakerVerifier(
            finetune_ckpt=finetune,
            wavlm_large_ckpt=cfg["paths"].get("wavlm_large_path"),
            device=cfg["asr"]["device"])

    ref_scores = load_reference_scores()
    tiers = load_tiers()
    results_dir.mkdir(parents=True, exist_ok=True)
    per_sample: list[dict] = []
    per_language: list[dict] = []
    summary: dict = {}

    for lang in langs:
        rows = load_rows(data_dir, lang)
        rows = resolve_outputs(rows, outputs_dir / lang, args.allow_partial)
        transcripts = get_transcripts(lang, rows, results_dir / "transcripts",
                                      asr, args.overwrite)

        wer_e = wer_n = cer_e = cer_n = 0
        sample_wers: list[float] = []
        sample_cers: list[float] = []
        sims: list[float] = []
        for r in rows:
            hyp = transcripts[r["id"]]
            we, wn = calculate_wer(r["text_to_synthesize"], hyp, lang)
            ce, cn = calculate_cer(r["text_to_synthesize"], hyp, lang)
            wer_e += we; wer_n += wn; cer_e += ce; cer_n += cn
            sample_wer = 100.0 * we / max(1, wn)
            sample_cer = 100.0 * ce / max(1, cn)
            sample_wers.append(sample_wer)
            sample_cers.append(sample_cer)
            sim = None
            if sim_model is not None:
                sim = calculate_similarity(str(data_dir / r["prompt_audio_path"]),
                                           r["output_wav"], sim_model)
                sims.append(sim)
            per_sample.append({
                "id": r["id"], "language": lang, "transcript": hyp,
                "wer_edits": we, "wer_ref_len": wn,
                "cer_edits": ce, "cer_ref_len": cn,
                "wer": sample_wer, "cer": sample_cer, "sim": sim,
            })

        lang_row = {
            "language": lang,
            "n": len(rows),
            # Headline metrics: mean of per-sample rates.
            "wer": sum(sample_wers) / len(sample_wers),
            "cer": sum(sample_cers) / len(sample_cers),
            # For reference: corpus-level (micro) within the language.
            "wer_micro": 100.0 * wer_e / max(1, wer_n),
            "cer_micro": 100.0 * cer_e / max(1, cer_n),
            "sim": sum(sims) / len(sims) if sims else None,
            "ref_wer": ref_scores.get(lang, {}).get("wer"),
            "ref_cer": ref_scores.get(lang, {}).get("cer"),
            "tier": tiers.get(lang),
        }
        per_language.append(lang_row)
        summary = build_summary(per_language, tiers)
        write_results(results_dir, per_sample, per_language, summary)
        sim_str = f"{lang_row['sim']:.4f}" if lang_row["sim"] is not None else "-"
        print(f"[{lang}] n={lang_row['n']} WER={lang_row['wer']:.2f}% "
              f"CER={lang_row['cer']:.2f}% SIM={sim_str}")

    print(f"\n{'':8s}{'langs':>6s}{'WER%':>8s}{'CER%':>8s}{'SIM':>8s}")
    for name, s in summary.items():
        sim_str = f"{s['sim']:.4f}" if s["sim"] is not None else "-"
        print(f"{name:8s}{s['n_langs']:>6d}{s['wer']:>8.2f}{s['cer']:>8.2f}{sim_str:>8s}")
    print(f"\nResults written to {results_dir}/")


if __name__ == "__main__":
    main()
