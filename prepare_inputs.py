#!/usr/bin/env python
"""Download the Higgs-Multilingual-Eval dataset and materialize it on disk.

Fetches each language's parquet from HuggingFace and writes the layout that
TTS inference and score.py consume (see AGENTS.md):

    data/<lang>/waveform/<id>.wav   # reference (prompt) audio, 16 kHz mono
    data/<lang>.jsonl               # one row per sample

The parquet's embedded audio is written out byte-for-byte; nothing is decoded
or resampled.

Usage:
    python prepare_inputs.py                 # all languages
    python prepare_inputs.py --langs cy th   # subset
"""

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "bosonai/Higgs-Multilingual-Eval"

JSONL_FIELDS = ["prompt_text", "text_to_synthesize", "language",
                "source", "source_id", "speaker_id", "gender", "duration_s"]


def list_language_parquets(repo_id: str) -> dict[str, list[str]]:
    """Map language -> its parquet file path(s) in the dataset repo."""
    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    langs: dict[str, list[str]] = {}
    for f in files:
        if f.endswith(".parquet") and "/" in f:
            langs.setdefault(f.split("/")[0], []).append(f)
    return {k: sorted(v) for k, v in langs.items()}


def prepare_language(repo_id: str, lang: str, parquets: list[str],
                     data_dir: Path, overwrite: bool) -> None:
    jsonl_path = data_dir / f"{lang}.jsonl"
    wav_dir = data_dir / lang / "waveform"

    if jsonl_path.exists() and not overwrite:
        n_rows = sum(1 for _ in open(jsonl_path))
        n_wavs = len(list(wav_dir.glob("*.wav"))) if wav_dir.exists() else 0
        if n_rows == n_wavs > 0:
            print(f"[{lang}] already prepared ({n_rows} samples) — skipping")
            return

    rows_out = []
    wav_dir.mkdir(parents=True, exist_ok=True)
    for shard in parquets:
        local = hf_hub_download(repo_id, shard, repo_type="dataset")
        table = pq.read_table(local)
        for row in table.to_pylist():
            sample_id = row["id"]
            wav_path = wav_dir / f"{sample_id}.wav"
            with open(wav_path, "wb") as f:
                f.write(row["prompt_audio"]["bytes"])
            rec = {"id": sample_id,
                   "prompt_audio_path": f"{lang}/waveform/{sample_id}.wav"}
            rec.update({k: row[k] for k in JSONL_FIELDS})
            rows_out.append(rec)

    if len(rows_out) != 100:
        sys.exit(f"error: {lang} yielded {len(rows_out)} samples, expected 100")

    with open(jsonl_path, "w") as f:
        for rec in rows_out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{lang}] wrote {len(rows_out)} samples")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--langs", nargs="*", help="languages to prepare (default: all)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-download and rewrite even if already prepared")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_dir = Path(cfg["paths"]["data_dir"])

    available = list_language_parquets(REPO_ID)
    langs = args.langs or sorted(available)
    unknown = [l for l in langs if l not in available]
    if unknown:
        sys.exit(f"error: language(s) not in {REPO_ID}: {unknown}")

    print(f"Preparing {len(langs)} language(s) into {data_dir}/")
    for lang in langs:
        prepare_language(REPO_ID, lang, available[lang], data_dir, args.overwrite)
    print("done")


if __name__ == "__main__":
    main()
