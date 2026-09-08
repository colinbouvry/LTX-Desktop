"""TTS pipeline protocol definitions."""

from __future__ import annotations

from typing import NamedTuple, Protocol


class SynthesizedSpeech(NamedTuple):
    """What a synthesis produced, as measured from the written file."""

    path: str
    duration: float
    sample_rate: int


class TtsVoice(NamedTuple):
    id: str
    # espeak-style language code the UI groups voices on (en-us, fr-fr, ...).
    language: str


class TtsPipeline(Protocol):
    """A loaded engine. Construction is engine-specific -- see the loader protocols."""

    def voices(self) -> list[TtsVoice]: ...

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str,
        speed: float,
    ) -> SynthesizedSpeech: ...


class KokoroTtsLoader(Protocol):
    """Kokoro: one ONNX model plus one archive holding every voice style."""

    @staticmethod
    def list_voices(voices_path: str) -> list[TtsVoice]: ...

    @staticmethod
    def create(model_path: str, voices_path: str) -> TtsPipeline: ...


class PocketTtsLoader(Protocol):
    """Pocket TTS: one language pack (weights, tokenizer, voice states) per folder."""

    @staticmethod
    def list_voices(pack_dir: str, language: str) -> list[TtsVoice]: ...

    @staticmethod
    def create(pack_dir: str, language: str) -> TtsPipeline: ...
