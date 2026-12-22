# Higgs-Multilingual-Eval

<p align="center">
  <img src="assets/banner.png" alt="Higgs-Multilingual: an open TTS benchmark for zero-shot voice cloning across 110 languages and 8,000+ speakers" width="100%">
</p>

<p align="center">
  <a href="https://www.boson.ai/blog/higgs-multilingual"><img src="https://img.shields.io/badge/Boson%20AI-Blog%20Post-2e8b3e" alt="Blog post"></a>
  <a href="https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-ffd21e?logo=huggingface&logoColor=ffd21e" alt="Dataset on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache--2.0-blue" alt="Code license: Apache-2.0"></a>
  <a href="https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval"><img src="https://img.shields.io/badge/Data-CC--BY--SA--4.0-lightgrey" alt="Data license: CC-BY-SA-4.0"></a>
</p>

A TTS benchmark for multilingual zero-shot voice cloning, spanning **110 languages**
with 100 samples each. Every sample pairs a reference audio clip (with its
transcript) and a distinct target text: a TTS model must synthesize the target
text in the reference speaker's voice. This repo contains the evaluation
pipeline — data download and scoring; the dataset itself, including the full
language list, schema, and data sources, lives on
[HuggingFace](https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval).

Generated audio is scored on two axes:

- **WER / CER** — intelligibility and text fidelity, via
  [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr)
  (`omniASR_LLM_7B_v2`) transcription of the generated audio.
- **Speaker similarity** — voice-cloning quality, via WavLM-Large
  speaker-verification embeddings
  ([UniSpeech](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification)).

## Leaderboard

<!-- leaderboard:start -->
| # | Model | Langs supported | WER/CER ↓ All | Tier 1 ↓ | Tier 2 ↓ | SIM ↑ |
|---|---|---|---|---|---|---|
| 1 | [Higgs TTS 3.1](https://docs.boson.ai/models/higgs-tts/overview) | 110 | **7.94** | **3.93** | **15.86** | 0.732 |
| 2 | [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 109 | 9.27 | 4.44 | 18.79 | **0.767** |
| 3 | [Higgs TTS 3](https://docs.boson.ai/models/higgs-tts/overview) | 110 | 10.51 | 5.42 | 20.55 | 0.722 |
| 4 | [Fish S3 Pro](https://docs.fish.audio/developer-guide/models-pricing/models/s3-pro) | 68 | 16.15 | 11.28 | 25.73 | 0.674 |
| 5 | [Inworld TTS-2](https://docs.inworld.ai/tts/tts-models) | 87 | 19.09 | 11.84 | 33.40 | 0.598 |
| 6 | [VoXtream3](https://huggingface.co/herimor/voxtream3) | 75 | 19.50 | 12.13 | 34.04 | 0.746 |
| 7 | [Fish Drama 3](https://huggingface.co/fishaudio/drama-3) | 76 | 20.36 | 14.07 | 32.78 | 0.679 |
| 8 | [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | 42 | 25.11 | 19.92 | 35.35 | 0.700 |
| 9 | [Voxtral TTS 3 (Preview)](https://docs.mistral.ai/models/voxtral-mini-tts-3-0) | 38 | 29.86 | 22.16 | 45.07 | 0.651 |
| 10 | [Fish S2 Pro](https://huggingface.co/fishaudio/s2-pro) | 76 | 32.58 | 25.21 | 47.12 | 0.685 |
| 11 | [Cartesia Sonic 3.6](https://docs.cartesia.ai/build-with-cartesia/tts-models/latest) | 43 | 32.76 | 27.68 | 42.78 | 0.712 |
| 12 | [Fish S2.1 Pro](https://docs.fish.audio/developer-guide/models-pricing/models-overview) | 76 | 33.83 | 26.08 | 49.13 | 0.673 |
| 13 | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 30 | 36.90 | 30.17 | 50.17 | 0.761 |
| 14 | [Qwen3-TTS 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 10 | 45.16 | 37.56 | 60.16 | 0.700 |
<!-- leaderboard:end -->

WER/CER in %; tiers are explained under [Methodology](#methodology), SIM is speaker
similarity (0–1). Every model is scored on all 110 languages, including ones its
developer doesn't list as supported. Run settings and per-language results are in
[`leaderboard/`](leaderboard/).

### Add your model

We run every model ourselves before adding it to the leaderboard. There are two
ways to submit a zero-shot voice cloning model:

- **Pull request (preferred):** if you have run the benchmark yourself, open a
  pull request that adds your results (see below). Once our run reproduces your
  scores, we merge it.
- **Issue:** otherwise,
  [open an issue](https://github.com/boson-ai/Higgs-Multilingual-Eval/issues/new),
  and we add the model from our own run.

Either way, give the model's name, supported languages, recommended settings,
and the following:

- **API models:** a link to the API docs and the model ID. Email an API key to
  jonah@boson.ai, with enough credit and rate limit for 11,000 requests.
  **Never post a key on GitHub.**
- **Open-weight models:** links to the weights and code (with pinned commits),
  setup instructions, and a script that writes audio to `outputs/<lang>/<id>.wav`
  ([Quickstart](#quickstart), step 3). We run on NVIDIA A100 40 GB GPUs (up to 8
  per node) with CUDA 12.x.

A results pull request contains:

1. `leaderboard/<model>/per_language.csv` and `summary.json`, as `score.py`
   writes them to `results/` for a full run (all 110 languages). Add a
   `supported` column to the CSV: 1 if the language is on your published list,
   else 0.
2. Your model in `MODELS` in `leaderboard/make_table.py`.
3. A row in the [Models table](leaderboard/README.md#models) with the pinned
   versions and settings.
4. The README table, rebuilt with `python leaderboard/make_table.py --write`.

Use the same settings for all 110 languages, apart from the language hint, and
generate each sample once (no best-of-N). See
[how the models were run](leaderboard/README.md#how-the-models-were-run) for the
other rules. Including your own scores is welcome, as it helps us check our run.

## Quickstart

Requires Python 3.10 or 3.11 and a CUDA GPU. See [AGENTS.md](AGENTS.md) for the
same workflow written as step-by-step instructions for coding agents.

**1. Set up the environment**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**2. Download the benchmark data** (~6.6 GB)

```bash
python prepare_inputs.py                 # all languages, or --langs cy th ...
```

This writes `data/<lang>.jsonl` (100 samples per language) and the reference
audio to `data/<lang>/waveform/`.

**3. Generate audio with your TTS model**

For each row of `data/<lang>.jsonl`, synthesize `text_to_synthesize` in the
voice of `prompt_audio_path` (transcript: `prompt_text`) and save it as
`outputs/<lang>/<id>.wav`. Any sample rate works; the scorer resamples
internally. 

**4. Download the speaker-similarity checkpoint** (~1.3 GB)

```bash
wget https://huggingface.co/hidoba/wavlm_large_finetune/resolve/main/wavlm_large_finetune.pth
# sha256: 51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b
```

Set `paths.wavlm_finetune_path` in `config.yaml` to this file. The pretrained
WavLM-Large backbone is auto-downloaded by s3prl on first use.

**5. Score**

```bash
python score.py                          # or --langs cy th ..., --no-sim
```

The transcriber (~31 GB) downloads on first use. Results land in `results/`:
`per_sample.jsonl`, `per_language.csv`, and `summary.json` (macro-averaged
WER %, CER %, and speaker similarity).

## Methodology

**Transcription.** Generated audio is transcribed with Omnilingual ASR's
`omniASR_LLM_7B_v2`, prompted with the sample's language. Audio is converted to
16 kHz mono and truncated to the model's 39.5 s limit before transcription.

**Text normalization.** Before comparison, both the target text and the
transcript are normalized with Omnilingual ASR's per-language scheme
(lower-casing, punctuation/diacritic handling, script-specific character
mappings), extended with benchmark-specific entries in
`utils/omnilingual/norm_config_module.py`.

**WER/CER** is computed at the word level, except for eight languages scored
at the character level (`am ja km ko my th yue zh`): most are written without
spaces between words, and Korean and Amharic space words inconsistently, so
word-level alignment is unreliable. We cap each sample's WER/CER at 100% so
clips that run on far past the target text count as one complete failure
rather than dominating its language's average.

**No digits in target texts.** Spoken digits are not consistently transcribed
as numerals or as words, especially in low-resource languages, and
normalization tools like num2words do not support most of these languages. We
therefore use a digit-free setup: all target texts contain no digits.

**Two-tier reporting.** WER/CER is only as trustworthy as the ASR itself, so
we split languages into two tiers by how well the ASR transcribes the
benchmark's own reference audio. Tier 1 is the 73 languages whose
reference-audio WER/CER is at most 5%; Tier 2 is the remaining 37. Summary
results are reported overall and per tier. The per-language reference-audio
WER/CER ships with the repo (`utils/reference_scores.json`) and is reported
alongside the TTS scores in `results/` (`ref_wer`/`ref_cer` columns).

## Repository layout

```
prepare_inputs.py    # downloads the dataset from HuggingFace into data/
score.py             # transcribes outputs/, computes WER/CER/similarity into results/
config.yaml          # paths and ASR settings (edit wavlm_finetune_path)
utils/wer.py         # WER/CER metrics + text normalization
utils/omni_asr.py    # Omnilingual ASR wrapper
utils/speaker_sim.py # WavLM speaker-similarity model
utils/omnilingual/   # per-language normalization config
leaderboard/         # per-language results of the leaderboard models + make_table.py
AGENTS.md            # the evaluation workflow, written for coding agents
```

## Acknowledgements

- Portions of `utils/` (text normalization and metric plumbing) are derived from
  [facebookresearch/omnilingual-asr](https://github.com/facebookresearch/omnilingual-asr),
  © Meta Platforms, Inc., licensed under Apache-2.0. Transcription uses their
  `omniASR_LLM_7B_v2` model.
- Speaker similarity uses the WavLM-Large speaker-verification model from
  [microsoft/UniSpeech](https://github.com/microsoft/UniSpeech), via
  [s3prl](https://github.com/s3prl/s3prl).
- The benchmark data is drawn from 13 public speech corpora; see the
  [dataset card](https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval)
  for the full source and license table.

## License

The code in this repository is released under [Apache-2.0](LICENSE). The
dataset is released separately under CC-BY-SA-4.0 (see the
[dataset card](https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval)).

## Authors

Jonah Mackey¹, Ke Bai¹, Ruskin Raj Manku¹, Xiling Zhao¹, Huapeng Zhou¹, Hao Yu¹,
David Ifeoluwa Adelani²³⁴, Murdock Aubry¹, Silin Meng¹, Mu Li¹, Alex Smola¹

¹Boson AI · ²McGill University · ³Mila-Quebec AI Institute · ⁴Canada CIFAR AI Chair

## Citation

If you use Higgs-Multilingual in your work, please cite:

```bibtex
@misc{higgs_multilingual_2026,
  title     = {{Higgs-Multilingual}: An Open Benchmark for Zero-Shot Voice Cloning in 110 Languages},
  author    = {Mackey, Jonah and Bai, Ke and Manku, Ruskin Raj and Zhao, Xiling and Zhou, Huapeng and
               Yu, Hao and Adelani, David Ifeoluwa and Aubry, Murdock and Meng, Silin and Li, Mu and
               Smola, Alex},
  year      = {2026},
  publisher = {Boson AI},
  url       = {https://github.com/boson-ai/Higgs-Multilingual-Eval},
  note      = {Dataset: https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval},
}
```
