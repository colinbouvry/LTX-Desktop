"""Local text-to-speech: turn a line of dialogue into a wav the timeline can use."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from threading import RLock
from typing import TYPE_CHECKING

from _routes._errors import HTTPError
from api_types import (
    ModelCheckpointID,
    SpeechVoice,
    SpeechVoicesResponse,
    SynthesizeSpeechRequest,
    SynthesizeSpeechResponse,
)
from handlers.base import StateHandlerBase
from runtime_config.model_download_specs import get_existing_cp_path, is_cp_downloaded
from services.interfaces import TtsPipeline
from services.tts_pipeline.kokoro_tts_pipeline import language_for_voice
from state.app_state_types import AppState

if TYPE_CHECKING:
    from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)

# Both files or nothing: the loader raises on a missing one rather than degrading.
_TTS_CPS: tuple[ModelCheckpointID, ModelCheckpointID] = (
    "kokoro-82m-onnx",
    "kokoro-82m-voices",
)

# Speech is an input to generation, not a render, so it lands in a subdirectory of the
# outputs dir. The external-generations poll only iterdirs the top level and only accepts
# video/image suffixes, so wavs here are never mistaken for finished clips.
_SPEECH_SUBDIR = "speech"


class TtsHandler(StateHandlerBase):
    """Synthesizes speech on the CPU.

    Holds no GPU slot: Kokoro is an onnxruntime model a few hundred MB wide, so a
    voiceover can be written while a render is running. The loaded session is cached
    for the process -- reloading costs about a second and the weights are small enough
    that keeping them resident is cheaper than the churn.
    """

    def __init__(
        self,
        state: AppState,
        lock: RLock,
        tts_pipeline_class: type[TtsPipeline],
        config: "RuntimeConfig",
    ) -> None:
        super().__init__(state, lock, config)
        self._tts_pipeline_class = tts_pipeline_class
        self._pipeline: TtsPipeline | None = None

    def voices(self) -> SpeechVoicesResponse:
        """The installed voices, or an empty list when the model is not downloaded.

        Not an error: the UI uses this to decide between offering the voices and
        offering the download.
        """
        if not self._is_downloaded():
            return SpeechVoicesResponse(voices=[], available=False)
        pipeline = self._load()
        return SpeechVoicesResponse(
            voices=[
                SpeechVoice(id=voice, language=language_for_voice(voice))
                for voice in pipeline.voices()
            ],
            available=True,
        )

    def synthesize(self, req: SynthesizeSpeechRequest) -> SynthesizeSpeechResponse:
        if not self._is_downloaded():
            raise HTTPError(409, "TTS_MODEL_NOT_DOWNLOADED")

        pipeline = self._load()
        if req.voice not in pipeline.voices():
            raise HTTPError(400, f"Unknown voice: {req.voice}")

        output_path = (
            self.config.outputs_dir
            / _SPEECH_SUBDIR
            / f"speech_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.wav"
        )
        try:
            speech = pipeline.synthesize(
                req.text,
                str(output_path),
                voice=req.voice,
                speed=req.speed,
            )
        except Exception as exc:
            raise HTTPError(500, f"Speech synthesis failed: {exc}") from exc

        return SynthesizeSpeechResponse(
            audio_path=speech.path,
            duration=speech.duration,
            sample_rate=speech.sample_rate,
            voice=req.voice,
        )

    def _is_downloaded(self) -> bool:
        return all(is_cp_downloaded(self.models_dir, cp_id) for cp_id in _TTS_CPS)

    def _load(self) -> TtsPipeline:
        # Cached without the lock held across the load: it is CPU-only and idempotent, so
        # two racing callers cost one wasted construction rather than a corrupt state.
        cached = self._pipeline
        if cached is not None:
            return cached
        model_cp, voices_cp = _TTS_CPS
        pipeline = self._tts_pipeline_class.create(
            str(get_existing_cp_path(self.models_dir, model_cp)),
            str(get_existing_cp_path(self.models_dir, voices_cp)),
        )
        self._pipeline = pipeline
        return pipeline
