"""Kyutai Pocket TTS: named voices per language pack, run on the CPU through torch.

Torch-based, unlike Kokoro, and that is fine here: pocket-tts asks only for torch>=2.5
with no upper bound, so the torch LTX already ships satisfies it and no other package
moves. It loads on the CPU by default and stays there, so it never contends with a
render for the GPU slot.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from services.tts_pipeline.pcm_wav import write_mono_pcm16
from services.tts_pipeline.tts_pipeline import SynthesizedSpeech, TtsVoice

logger = logging.getLogger(__name__)

# Language packs keyed by the identifier load_model() takes, with the code the UI groups
# voices on. Only the French pack is wired today; another is one checkpoint spec away.
PACK_LANGUAGES: dict[str, str] = {"french_24l": "fr-fr"}

_DEFAULT_SAMPLE_RATE = 24000


def _import_pocket_tts() -> tuple[Any, Path]:
    """Import pocket_tts without letting it pin torch to a single thread.

    ``pocket_tts.models.tts_model`` calls ``torch.set_num_threads(1)`` at import time -- a
    process-wide setting, in a process where torch also does CPU-side work for LTX. The
    value is captured and restored around the import. Pocket then synthesizes with the
    process thread count rather than the one core it configured for itself.
    """
    before = torch.get_num_threads()
    try:
        from pocket_tts import TTSModel
        from pocket_tts.utils.config import CONFIGS_DIR

        return cast(Any, TTSModel), Path(cast(Any, CONFIGS_DIR))
    finally:
        if torch.get_num_threads() != before:
            torch.set_num_threads(before)


def _pack_language_dir(pack_dir: Path, language: str) -> Path:
    # The checkpoint is a filtered snapshot, so it keeps the repo's own layout under it.
    return pack_dir / "languages" / language


def _write_local_config(pack_dir: Path, language: str, configs_dir: Path) -> Path:
    """Derive a config that points at the pack on disk instead of hf:// URLs.

    The packaged YAML names weights and tokenizer as ``hf://`` locations, which the
    library would fetch into its own cache on first use. This install already holds the
    same files inside the models dir, so both weight keys and the tokenizer key are
    rewritten to them; everything else in the config is kept verbatim.
    """
    lang_dir = _pack_language_dir(pack_dir, language)
    weights = lang_dir / "model.safetensors"
    tokenizer = lang_dir / "tokenizer.model"
    for required in (weights, tokenizer):
        if not required.is_file():
            raise FileNotFoundError(f"Pocket TTS pack is missing {required}")
    rewritten: list[str] = []
    for line in (configs_dir / f"{language}.yaml").read_text(encoding="utf-8").splitlines():
        key = line.strip().split(":", 1)[0]
        indent = line[: len(line) - len(line.lstrip())]
        if key in ("weights_path", "weights_path_without_voice_cloning"):
            rewritten.append(f'{indent}{key}: "{weights.resolve().as_posix()}"')
        elif key == "tokenizer_path":
            rewritten.append(f'{indent}{key}: "{tokenizer.resolve().as_posix()}"')
        else:
            rewritten.append(line)
    target = pack_dir / f"{language}.local.yaml"
    target.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return target


def list_pack_voices(pack_dir: str, language: str) -> list[TtsVoice]:
    """Voice names are the embedding files; listing them loads no model."""
    code = PACK_LANGUAGES[language]
    embeddings = _pack_language_dir(Path(pack_dir), language) / "embeddings"
    return [TtsVoice(id=p.stem, language=code) for p in sorted(embeddings.glob("*.safetensors"))]


class PocketTtsPipeline:
    """One loaded language pack. Construct via :meth:`create`."""

    def __init__(self, model: Any, pack_dir: Path, language: str, sample_rate: int) -> None:
        self._model = model
        self._pack_dir = pack_dir
        self._language = language
        self._sample_rate = sample_rate
        # A voice state is a few dozen MB and takes about a second to build; a voiceover
        # session reuses the same voice line after line.
        self._voice_states: dict[str, Any] = {}

    @staticmethod
    def list_voices(pack_dir: str, language: str) -> list[TtsVoice]:
        return list_pack_voices(pack_dir, language)

    @staticmethod
    def create(pack_dir: str, language: str) -> "PocketTtsPipeline":
        if language not in PACK_LANGUAGES:
            raise ValueError(f"Unknown Pocket TTS language pack: {language}")
        tts_model_cls, configs_dir = _import_pocket_tts()
        pack = Path(pack_dir)
        config = _write_local_config(pack, language, configs_dir)
        model = tts_model_cls.load_model(config=str(config))
        sample_rate = int(getattr(model, "sample_rate", _DEFAULT_SAMPLE_RATE))
        logger.info("[tts] Pocket TTS %s loaded from %s", language, pack.name)
        return PocketTtsPipeline(model, pack, language, sample_rate)

    def voices(self) -> list[TtsVoice]:
        return list_pack_voices(str(self._pack_dir), self._language)

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str,
        speed: float,
    ) -> SynthesizedSpeech:
        # Pocket has no rate control; `speed` is accepted for protocol parity and ignored.
        # The engine advertises supports_speed=False so the UI does not offer it.
        del speed
        state = self._voice_states.get(voice)
        if state is None:
            embedding = (
                _pack_language_dir(self._pack_dir, self._language) / "embeddings" / f"{voice}.safetensors"
            )
            if not embedding.is_file():
                raise ValueError(f"Unknown voice: {voice}")
            state = self._model.get_state_for_audio_prompt(str(embedding))
            self._voice_states[voice] = state
        audio = self._model.generate_audio(state, text)
        waveform = np.asarray(audio.detach().cpu().float().numpy(), dtype=np.float32).reshape(-1)
        duration = float(len(waveform)) / float(self._sample_rate)
        write_mono_pcm16(Path(output_path), waveform, self._sample_rate)
        logger.info(
            "[tts] pocket %s/%s %.2fs -> %s", self._language, voice, duration, Path(output_path).name
        )
        return SynthesizedSpeech(path=output_path, duration=duration, sample_rate=self._sample_rate)
