"""In-process wrapper around Meta's Omnilingual ASR, the benchmark's transcriber.

Inputs may be any wav your TTS emitted: they are resampled/downmixed to the
16 kHz mono the model expects, and truncated to its 40 s input cap, before
transcription.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

import soundfile as sf

# Only audio files shorter than 40 seconds are accepted for inference by Omnilingual ASR.
_MAX_SEC = 39.5
# Omnilingual ASR's feature extractor is fixed at 16 kHz mono; any other rate
# mis-scales the time axis and corrupts the transcript (and thus the WER/CER).
_TARGET_SR = 16000


def _ensure_16k_mono(path: str, tmp_dir: str) -> str:
    """Return ``path`` if already 16 kHz mono, else a converted copy in ``tmp_dir``.

    TTS models commonly output 22.05/24/44.1 kHz; resample here so the model
    always receives 16 kHz mono regardless of caller.
    """
    try:
        info = sf.info(path)
        if info.samplerate == _TARGET_SR and info.channels == 1:
            return path
        import torch
        import torchaudio

        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim == 2:                       # stereo -> mono
            data = data.mean(axis=1)
        wav = torch.from_numpy(data).unsqueeze(0)
        if sr != _TARGET_SR:
            wav = torchaudio.functional.resample(wav, sr, _TARGET_SR)
        out = os.path.join(tmp_dir, f"sr16k_{abs(hash(path))}.wav")
        sf.write(out, wav.squeeze(0).numpy(), _TARGET_SR, subtype="FLOAT")
        return out
    except Exception as e:
        raise RuntimeError(
            f"Could not read/convert {path!r} to 16 kHz mono; "
            "scoring it anyway would produce a meaningless transcript."
        ) from e


def _load_lang_map() -> dict[str, str]:
    """ISO-639-1/3 -> BCP-47 used by Omnilingual ASR."""
    res = Path(__file__).parent / "omnilingual" / "omni_asr_lang_codes.json"
    with open(res) as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


LANG_TO_BCP47: dict[str, str] = _load_lang_map()


def _truncate_if_needed(path: str, tmp_dir: str) -> str:
    """Return ``path`` unchanged, or a <=39.5s truncated copy in ``tmp_dir``."""

    try:
        info = sf.info(path)
        if info.frames / info.samplerate <= _MAX_SEC:
            return path
        data, sr = sf.read(path, frames=int(_MAX_SEC * info.samplerate),
                           dtype="float32", always_2d=False)
        out = os.path.join(tmp_dir, f"trunc_{abs(hash(path))}.wav")
        sf.write(out, data, sr, subtype="FLOAT")
        return out
    except Exception:
        return path


class OmnilingualASR:
    """Omnilingual ASR transcriber."""

    DEFAULT_MODEL_CARD = "omniASR_LLM_7B_v2"

    def __init__(self, model_card: str = DEFAULT_MODEL_CARD, device: str = "cuda",
                 batch_size: int = 8):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        self.model_card = model_card
        self.batch_size = batch_size
        self.pipeline = ASRInferencePipeline(model_card=model_card, device=device)

    @staticmethod
    def to_bcp47(lang: str) -> str | None:
        """Map an ISO-639-1/3 code to Omnilingual's BCP-47 code, or None.

        A code already containing ``_`` (e.g. ``eng_Latn``) is treated as BCP-47.
        """
        if "_" in lang:
            return lang
        return LANG_TO_BCP47.get(lang)

    def transcribe(self, wav_paths: Sequence[str], lang: str) -> list[str]:
        """Transcribe each wav, all in the same ``lang``. Returns one string per wav."""
        if not wav_paths:
            return []

        bcp47 = self.to_bcp47(lang)
        if bcp47 is None:
            print(f"Omnilingual ASR: no BCP-47 mapping for {lang!r}; running unconditioned")
        langs = [bcp47] * len(wav_paths) if bcp47 else None

        with tempfile.TemporaryDirectory(prefix="omni_asr_trunc_") as tmp_dir:
            paths_16k = [_ensure_16k_mono(p, tmp_dir) for p in wav_paths]
            paths = [_truncate_if_needed(p, tmp_dir) for p in paths_16k]
            n_conv = sum(1 for a, b in zip(wav_paths, paths_16k) if a != b)
            n_trunc = sum(1 for a, b in zip(paths_16k, paths) if a != b)
            if n_conv:
                print(f"Converted {n_conv}/{len(wav_paths)} clips to 16 kHz mono for OmniASR")
            if n_trunc:
                print(f"Truncated {n_trunc}/{len(wav_paths)} clips to <= {_MAX_SEC}s for OmniASR")
            out = self.pipeline.transcribe(paths, lang=langs, batch_size=self.batch_size)

        return [(t or "").strip() for t in out]
