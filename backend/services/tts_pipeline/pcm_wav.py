"""16-bit PCM WAV reading and writing shared by the TTS engines."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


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


def read_mono_pcm16(path: Path) -> tuple[NDArray[np.float64], int]:
    """Read back what ``write_mono_pcm16`` wrote: samples in [-1, 1] and the rate."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(
                f"{path.name} is not mono 16-bit PCM "
                f"({handle.getnchannels()} channels, {8 * handle.getsampwidth()}-bit)"
            )
        sample_rate = handle.getframerate()
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    return pcm.astype(np.float64) / 32767.0, sample_rate
