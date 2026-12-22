# Leaderboard results

The scores behind the [README leaderboard](../README.md#leaderboard), one folder
per model, in the same format `score.py` writes to `results/`:

- `summary.json`: macro-averages over `Tier 1`, `Tier 2` and `All` languages.
- `per_language.csv`: one row per language. `supported` is 1 if the language
  is on the developer's published supported-language list when we ran the
  model, else 0.

Main columns: `wer_c100` is the headline WER/CER (each sample capped at 100%),
`wer` the uncapped mean, `sim` the speaker similarity. See the
[Methodology](../README.md#methodology) for the rest.

`make_table.py` rebuilds the README table from these files
(`python leaderboard/make_table.py --write`).

## How the models were run

- Commercial models were run through their vendors' APIs, and open-weight
  models with their developers' recommended settings, in November and
  December 2026 (dates per model below).
- Every model is run on all 110 languages, including ones its developer
  doesn't list as supported. A request the model refuses or fails counts as
  100% error.
- Clips are capped at 40 s, and each request names the language wherever the
  model accepts it.

## Models

| Folder | Model | Version | Run | Settings |
|---|---|---|---|---|
| `higgs_tts_3_1` | Higgs TTS 3.1 | Boson API `higgs-tts-3.1` | 2026-12-02 | API default sampling (temperature 0.8, top-p 0.95, top-k 50); language sent |
| `higgs_tts_3` | Higgs TTS 3 | Boson API `higgs-tts-3` | 2026-11-18 | Same as Higgs TTS 3.1 |
| `omnivoice` | OmniVoice | [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice) @ `999c332`, `omnivoice` 0.2.1 | 2026-11-20 | Developer's eval settings (32 steps, guidance 2.0) with `preprocess_prompt: true`; language hint |
| `inworld_tts_2` | Inworld TTS-2 | Inworld API `inworld-tts-2` | 2026-11-18/19 | No sampling controls; language hint where Inworld lists the language |
| `fish_s3_pro` | Fish S3 Pro | Fish Audio API `s3-pro` | 2026-12-02 | Sampling fixed by the API (values sent have no effect); language sent (it steers only Fish's text normalization) |
| `voxtream3` | VoXtream3 | [`herimor/voxtream3`](https://huggingface.co/herimor/voxtream3) @ `80b7ba4`, [code](https://github.com/herimor/voxtream) @ `17e65c9` | 2026-12-22 | Developer's settings (temperature 0.9, top-k 50, top-p 0.9, guidance 2.0) with the length limit set to 40 s; the model takes no reference transcript; language hint for its 75 languages. The other 35 are read as a related language the model supports (the developer's stand-in table, e.g. Galician as Portuguese), and for 9 of them the text given to the model is rewritten: letters replaced for `ckb eo ig mhr ps tg yo`, `km` and `my` romanised |
| `fish_drama_3` | Fish Drama 3 | Fish Audio API `drama-3` | 2026-11-18 | Model-card sampling (temperature 1.0, top-p 0.9, repetition penalty 1.2); language sent |
| `zonos3_mini` | ZONOS3-Mini | [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) @ `2921b88`, [runtime](https://github.com/Zyphra/ZONOS3-Mini) @ `aaa1a98` (CUDA server) | 2026-12-03 | Server defaults (temperature 0.75, top-k 80, top-p 0.69, repetition penalty 2.4); voice cloned from the reference clip's speaker embedding (the model takes no transcript); language sent with its text normalization for its 42 languages, other languages sent as written |
| `voxtral_tts_3` | Voxtral TTS 3 (Preview) | Mistral API `voxtral-mini-tts-3-0` | 2026-11-18 | No sampling controls; the API takes only the reference audio (no transcript or language). Requests refused by Mistral's moderation (2.0%) count as 100% error |
| `fish_s2_pro` | Fish S2 Pro | Fish Audio API `s2-pro` | 2026-11-18 | API default sampling (temperature 0.7, top-p 0.7, repetition penalty 1.2); language sent |
| `sonic_3_6` | Cartesia Sonic 3.6 | Cartesia API `sonic-3.6-2026-08-27` | 2026-11-18 | The API takes no reference transcript; locale sent where Cartesia supports the language, otherwise the voice is cloned as English |
| `fish_s2_1_pro` | Fish S2.1 Pro | Fish Audio API `s2.1-pro` | 2026-11-18 | Same as Fish S2 Pro |
| `voxcpm2` | VoxCPM2 | [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) @ `32279ef`, `voxcpm` 2.0.3 | 2026-12-02 | Developer's defaults (guidance 2.0, 10 steps) with `trim_silence_vad: true`; the model takes no language hint |
| `qwen3_tts_1_7b` | Qwen3-TTS 1.7B | [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) @ `fd4b254`, `qwen-tts` 0.1.1 | 2026-11-18 | Checkpoint sampling (temperature 0.9, top-p 1.0, top-k 50, repetition penalty 1.05); language hint for its 10 languages, `auto` otherwise |
