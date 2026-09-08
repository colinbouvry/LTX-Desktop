"""Kokoro-82M text-to-speech, run on CPU through onnxruntime.

Deliberately not a torch model. The published torch/`chatterbox` style TTS packages pin
`torch`, `transformers` and `diffusers` to exact versions that collide head-on with the
ones LTX needs, so nothing of that shape can share this virtualenv. onnxruntime brings
none of that: the whole runtime is numpy + onnxruntime + a phonemizer.

Running on CPU is a feature rather than a compromise -- synthesis never contends with a
render for the GPU slot, so a voiceover can be written while a generation is in flight.
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Any, cast

import numpy as np

from services.tts_pipeline.tts_pipeline import SynthesizedSpeech

logger = logging.getLogger(__name__)

# Kokoro voice names encode their language in the first letter (the second is gender).
# A voice only ever speaks its own language: phonemizing French through an "a" voice
# yields confident English-sounding gibberish rather than an error, so the language is
# derived from the voice here instead of being a parameter the caller can get wrong.
_VOICE_PREFIX_LANGUAGES: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}

_DEFAULT_LANGUAGE = "en-us"


def language_for_voice(voice: str) -> str:
    """espeak-ng language code for a Kokoro voice name."""
    return _VOICE_PREFIX_LANGUAGES.get(voice[:1], _DEFAULT_LANGUAGE)


class KokoroTtsPipeline:
    """Wraps a loaded Kokoro session. Construct via :meth:`create`."""

    def __init__(self, kokoro: Any, sample_rate: int) -> None:
        self._kokoro = kokoro
        self._sample_rate = sample_rate

    @staticmethod
    def create(model_path: str, voices_path: str) -> "KokoroTtsPipeline":
        # Imported here, not at module scope: the backend must start (and report health)
        # on a machine that has never downloaded the speech model.
        from kokoro_onnx import Kokoro
        from kokoro_onnx.config import SAMPLE_RATE

        kokoro = cast(Any, Kokoro)(model_path, voices_path)
        logger.info("[tts] Kokoro loaded from %s", Path(model_path).name)
        return KokoroTtsPipeline(kokoro, int(cast(int, SAMPLE_RATE)))

    def voices(self) -> list[str]:
        return sorted(cast(list[str], self._kokoro.get_voices()))

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str,
        speed: float,
    ) -> SynthesizedSpeech:
        language = language_for_voice(voice)
        # Kokoro splits past its 510-phoneme limit on punctuation and word boundaries by
        # itself and pauses between batches, so long voiceover text needs no chunking here.
        samples, sample_rate = cast(
            "tuple[Any, int]",
            self._kokoro.create(text, voice=voice, speed=speed, lang=language),
        )
        waveform = np.asarray(samples, dtype=np.float32)
        duration = float(len(waveform)) / float(sample_rate)
        _write_wav(Path(output_path), waveform, int(sample_rate))
        logger.info(
            "[tts] %s (%s) %.2fs -> %s", voice, language, duration, Path(output_path).name
        )
        return SynthesizedSpeech(
            path=output_path, duration=duration, sample_rate=int(sample_rate)
        )


def _write_wav(path: Path, waveform: "np.ndarray[Any, Any]", sample_rate: int) -> None:
    """Write mono 16-bit PCM.

    Kokoro peaks near but not at full scale, so this clips rather than normalizes: scaling
    each clip to its own peak would make loudness drift between lines of the same voiceover.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(waveform, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
