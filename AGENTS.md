# AGENTS.md

Instructions for evaluating a TTS model on Higgs-Multilingual-Eval. The benchmark
has 110 languages with 100 samples each; for every sample you synthesize the given
target text in the voice of a reference audio clip, then score the result with
`score.py` (WER, CER, and speaker similarity).

This repo provides data download and scoring only. **You bring your own TTS
inference code** — step 3 defines the exact contract your generated audio must meet.

## 1. Environment setup

Requires **Python 3.10 or 3.11** (omnilingual-asr 0.2.0's metadata excludes
Python >= 3.12.1) and a CUDA GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Install torch/torchaudio first, matching your CUDA version; then
`requirements.txt`. Do not change the pinned `jiwer` and `unidecode` versions —
they affect WER/CER values and results must be comparable across users.

## 2. Download the benchmark data

```bash
python prepare_inputs.py                 # all 110 languages (~6.6 GB)
python prepare_inputs.py --langs cy th   # or a subset
```

This downloads [bosonai/Higgs-Multilingual-Eval](https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval)
from HuggingFace and materializes it as:

```
data/
├── cy.jsonl                 # 100 rows, one per sample
├── cy/
│   └── waveform/
│       ├── cy_0000.wav      # reference (prompt) audio, 16 kHz mono
│       └── ...
└── ... (one jsonl + waveform dir per language)
```

Each `data/<lang>.jsonl` row has these fields:

| Field | Description |
| --- | --- |
| `id` | Sample ID, `<lang>_0000` … `<lang>_0099` |
| `prompt_audio_path` | Reference audio path, relative to `data/` (e.g. `cy/waveform/cy_0000.wav`) |
| `prompt_text` | Transcript of the reference audio |
| `text_to_synthesize` | The target text to synthesize |
| `language` | Benchmark language code |
| `source` | Source corpus key |
| `source_id` | The clip's ID in its source corpus |
| `speaker_id` | Speaker label, or null if the source has none |
| `gender` | `male` / `female`, or null if unlabeled |
| `duration_s` | Reference audio duration in seconds |

Only `id`, `prompt_audio_path`, `prompt_text`, and `text_to_synthesize` are needed
to run the benchmark; the rest is metadata.

## 3. Generate TTS audio (the `outputs/` contract)

For [leaderboard runs](leaderboard/README.md#how-the-models-were-run), use the
same recommended settings for all 110 languages, including unsupported ones.
Pass the language hint where accepted and cap clips at 40 s. Generate each
sample once (no best-of-N). Count model refusals and failures as 100% error
without retrying or dropping them.

For each row in `data/<lang>.jsonl`, use your TTS model to synthesize
`text_to_synthesize` in the voice of `prompt_audio_path` (whose transcript is
`prompt_text`), and write the result to:

```
outputs/<lang>/<id>.wav      # e.g. outputs/cy/cy_0000.wav
```

Rules:

- **File names must match the sample `id` exactly** — `score.py` joins on them.
- **wav format is required.** Any sample rate and channel count is fine; the
  scorer converts to 16 kHz mono internally.
- **Do not skip samples.** `score.py` fails on missing files by default;
  `--allow-partial` exists for debugging runs only, and partial results are not
  valid benchmark numbers.
- **Keep durations sane** — roughly 5–45 s, matching the length of the target
  speech. Near-empty clips (< 0.05 s) and clips that run on for minutes are
  generation failures: they can crash the speaker-similarity model, and the
  transcriber only reads the first 39.5 s. Only regenerate such samples for
  runs outside the leaderboard.

## 4. Download the speaker-similarity weights

Speaker similarity uses UniSpeech's WavLM-Large speaker-verification model
(see [microsoft/UniSpeech](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification)).
Download the fine-tuned checkpoint (~1.3 GB):

```bash
wget https://huggingface.co/hidoba/wavlm_large_finetune/resolve/main/wavlm_large_finetune.pth
# sha256: 51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b
```

Then set `paths.wavlm_finetune_path` in `config.yaml` to where you saved it.
Leave `paths.wavlm_large_path: null` — s3prl auto-downloads the pretrained
WavLM-Large backbone on first use (~3.2 GB, cached).

To skip speaker similarity entirely, pass `--no-sim` to `score.py` instead.

## 5. Score

```bash
python score.py                    # every language present in outputs/
python score.py --langs cy th zh   # subset
python score.py --no-sim           # skip speaker similarity
```

The transcriber (`omniASR_LLM_7B_v2`, ~31 GB) is downloaded on first use into
the fairseq2 cache (override the location with `FAIRSEQ2_CACHE_DIR`).

Outputs, written to `results/`:

- `per_sample.jsonl` — per-sample transcript, WER/CER edit counts and rates,
  similarity
- `per_language.csv` — per-language `wer_c100` (the reported WER/CER: mean of
  per-sample WER/CER, each capped at 100%), uncapped `wer` and `cer` (mean of
  per-sample rates), mean similarity (plus `wer_micro`/`cer_micro`,
  corpus-level `Σ edits / Σ ref_len` reference columns)
- `summary.json` — macro-averages across languages (report `wer_c100`) for
  All, Tier 1 and Tier 2. Tier 1 = the 73 languages whose reference-audio
  WER/CER in `utils/reference_scores.json` is ≤ 5% (`TIER1_MAX_REF_WER` in
  `score.py`); Tier 2 = the other 37
- `transcripts/<lang>.jsonl` — ASR cache; reused on re-runs, `--overwrite`
  forces re-transcription. Delete or re-run with `--overwrite` if you regenerate
  audio for a language you already scored.

## 6. Submit a model to the leaderboard

Follow [Add your model](README.md#add-your-model) for the model details and
reproduction instructions to include. Never post API keys on GitHub.
Maintainers run every model themselves and merge results only after reproducing
the scores.

If you haven't run the full benchmark, use the issue route. With a full run,
prepare a results pull request (preferred) using this checklist.

1. Verify that `results/per_language.csv` covers all 110 languages with 100
   samples each and that `results/summary.json` includes speaker similarity.
2. Copy only `per_language.csv` and `summary.json` from `results/` into
   `leaderboard/<model>/`. Add a `supported` column to the copied CSV. Use `1`
   for languages on the developer's published list and `0` for all others.
3. Register the folder, display name and model card or API docs URL in
   `MODELS` in `leaderboard/make_table.py`. Add the pinned versions, run date
   and settings to the [Models table](leaderboard/README.md#models).
4. Run `python leaderboard/make_table.py --write` and check the generated
   row in `README.md` against the scores and supported-language count.

## Rules for agents

- Never edit `utils/` (metrics, normalization, transcriber) or the pinned
  requirements — any change breaks comparability with published numbers.
- Never commit `data/`, `outputs/`, `results/`, or model weights (gitignored).
- If a language errors, fix and re-score that language; do not silently drop it
  from the summary.
