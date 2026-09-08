"""TTS pipeline protocol definitions."""

from __future__ import annotations

from typing import NamedTuple, Protocol


class SynthesizedSpeech(NamedTuple):
    """What a synthesis produced, as measured from the written file."""

    path: str
    duration: float
    sample_rate: int


class TtsPipeline(Protocol):
    @staticmethod
    def create(model_path: str, voices_path: str) -> "TtsPipeline": ...

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str,
        speed: float,
    ) -> SynthesizedSpeech: ...

    def voices(self) -> list[str]: ...
