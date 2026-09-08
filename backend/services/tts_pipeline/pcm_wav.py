"""16-bit PCM WAV writing shared by the TTS engines."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np


def write_mono_pcm16(path: Path, waveform: "np.ndarray[Any, Any]", sample_rate: int) -> None:
    """Write mono 16-bit PCM.

    Clips rather than normalizes: scaling each clip to its own peak would make loudness
    drift between lines of the same voiceover.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
