"""Local text-to-speech: turn a line of dialogue into a wav the timeline can use."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from _routes._errors import HTTPError
from api_types import (
    ModelCheckpointID,
    SpeechEngine,
    SpeechVoice,
    SpeechVoicesResponse,
    SynthesizeSpeechRequest,
    SynthesizeSpeechResponse,
    TtsEngineId,
)
from handlers.base import StateHandlerBase
from runtime_config.model_download_specs import get_existing_cp_path, is_cp_downloaded
from services.interfaces import KokoroTtsLoader, PocketTtsLoader, TtsPipeline, TtsVoice
from services.tts_pipeline.loudness import SPEECH_TARGET_LUFS, level_speech
from services.tts_pipeline.pcm_wav import read_mono_pcm16, write_mono_pcm16
from state.app_state_types import AppState

if TYPE_CHECKING:
    from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)

# Pocket TTS by default: named voices, men and women, in the user's language. Kokoro
# stays as the lighter engine and for the languages Pocket has no pack for yet.
TTS_DEFAULT_ENGINE: TtsEngineId = "pocket-tts"
POCKET_TTS_LANGUAGE = "french_24l"

# Speech is an input to generation, not a render, so it lands in a subdirectory of the
# outputs dir. The external-generations poll only iterdirs the top level and only accepts
# video/image suffixes, so wavs here are never mistaken for finished clips.
_SPEECH_SUBDIR = "speech"


@dataclass(frozen=True)
class _Engine:
    id: TtsEngineId
    label: str
    # All of these must be on disk; every loader raises on a missing file rather than
    # degrading.
    cp_ids: tuple[ModelCheckpointID, ...]
    supports_speed: bool
    # Both take the effective models dir. Listing never loads a model: the panel calls it
    # on every open, and a Pocket load is a second and several hundred MB of RAM.
    list_voices: Callable[[Path], list[TtsVoice]]
    load: Callable[[Path], TtsPipeline]


class TtsHandler(StateHandlerBase):
    """Synthesizes speech on the CPU.

    Holds no GPU slot: both engines run on the CPU, so a voiceover can be written while
    a render is running. Loaded engines are cached for the process -- reloading costs
    seconds and the weights are small enough that keeping them resident is cheaper than
    the churn.
    """

    def __init__(
        self,
        state: AppState,
        lock: RLock,
        tts_pipeline_class: type[KokoroTtsLoader],
        pocket_tts_pipeline_class: type[PocketTtsLoader],
        config: "RuntimeConfig",
    ) -> None:
        super().__init__(state, lock, config)
        self._pipelines: dict[TtsEngineId, TtsPipeline] = {}

        pocket_cp: ModelCheckpointID = "pocket-tts-fr"
        kokoro_model_cp: ModelCheckpointID = "kokoro-82m-onnx"
        kokoro_voices_cp: ModelCheckpointID = "kokoro-82m-voices"

        def pocket_pack(models_dir: Path) -> str:
            return str(get_existing_cp_path(models_dir, pocket_cp))

        self._engines: tuple[_Engine, ...] = (
            _Engine(
                id="pocket-tts",
                label="Pocket TTS (Kyutai)",
                cp_ids=(pocket_cp,),
                supports_speed=False,
                list_voices=lambda md: pocket_tts_pipeline_class.list_voices(
                    pocket_pack(md), POCKET_TTS_LANGUAGE
                ),
                load=lambda md: pocket_tts_pipeline_class.create(pocket_pack(md), POCKET_TTS_LANGUAGE),
            ),
            _Engine(
                id="kokoro",
                label="Kokoro",
                cp_ids=(kokoro_model_cp, kokoro_voices_cp),
                supports_speed=True,
                list_voices=lambda md: tts_pipeline_class.list_voices(
                    str(get_existing_cp_path(md, kokoro_voices_cp))
                ),
                load=lambda md: tts_pipeline_class.create(
                    str(get_existing_cp_path(md, kokoro_model_cp)),
                    str(get_existing_cp_path(md, kokoro_voices_cp)),
                ),
            ),
        )

    def voices(self) -> SpeechVoicesResponse:
        """Every installed engine's voices, plus each engine's install state.

        A missing engine is not an error: the UI uses this to decide between offering
        its voices and offering its download.
        """
        models_dir = self.models_dir
        voices: list[SpeechVoice] = []
        engines: list[SpeechEngine] = []
        for engine in self._engines:
            available = self._is_downloaded(engine)
            engines.append(
                SpeechEngine(
                    id=engine.id,
                    label=engine.label,
                    available=available,
                    default=engine.id == TTS_DEFAULT_ENGINE,
                    cp_ids=list(engine.cp_ids),
                    supports_speed=engine.supports_speed,
                )
            )
            if available:
                voices.extend(
                    SpeechVoice(id=v.id, language=v.language, engine=engine.id)
                    for v in engine.list_voices(models_dir)
                )
        default_ready = any(e.available for e in engines if e.default)
        return SpeechVoicesResponse(
            voices=voices,
            available=default_ready,
            default_engine=TTS_DEFAULT_ENGINE,
            engines=engines,
        )

    def synthesize(self, req: SynthesizeSpeechRequest) -> SynthesizeSpeechResponse:
        engine = self._engine(req.engine)
        if not self._is_downloaded(engine):
            raise HTTPError(409, f"TTS_MODEL_NOT_DOWNLOADED: {engine.id}")

        pipeline = self._load(engine)
        if req.voice not in {v.id for v in pipeline.voices()}:
            raise HTTPError(400, f"Unknown voice for {engine.id}: {req.voice}")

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
        self._level(Path(speech.path))

        return SynthesizeSpeechResponse(
            audio_path=speech.path,
            duration=speech.duration,
            sample_rate=speech.sample_rate,
            voice=req.voice,
            engine=engine.id,
        )

    @staticmethod
    def _level(path: Path) -> None:
        """Bring the written line to the delivery loudness.

        Engine-agnostic on purpose: voices come out at wildly different levels (Pocket's
        French pack spans -18 to -41 LUFS), and a voiceover assembled from several of
        them, or a talking shot conditioned on a near-silent line, needs them alike.
        Silence is left alone.
        """
        waveform, sample_rate = read_mono_pcm16(path)
        levelled = level_speech(waveform, sample_rate)
        if levelled.input_lufs is None:
            return
        write_mono_pcm16(path, levelled.waveform, sample_rate)
        logger.info(
            "[tts] %s: %.1f LUFS %+.1f dB -> target %.1f LUFS",
            path.name,
            levelled.input_lufs,
            levelled.gain_db,
            SPEECH_TARGET_LUFS,
        )

    def _engine(self, engine_id: TtsEngineId) -> _Engine:
        for engine in self._engines:
            if engine.id == engine_id:
                return engine
        raise HTTPError(400, f"Unknown speech engine: {engine_id}")

    def _is_downloaded(self, engine: _Engine) -> bool:
        return all(is_cp_downloaded(self.models_dir, cp_id) for cp_id in engine.cp_ids)

    def _load(self, engine: _Engine) -> TtsPipeline:
        # Cached without the lock held across the load: it is CPU-only and idempotent, so
        # two racing callers cost one wasted construction rather than a corrupt state.
        cached = self._pipelines.get(engine.id)
        if cached is not None:
            return cached
        pipeline = engine.load(self.models_dir)
        self._pipelines[engine.id] = pipeline
        return pipeline
