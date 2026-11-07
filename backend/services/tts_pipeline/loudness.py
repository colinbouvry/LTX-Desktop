"""Loudness of a speech clip, and levelling it, after ITU-R BS.1770-4.

An engine writes a voice at whatever level it was trained at. Across Pocket's French
pack that spans -18 to -41 LUFS, so one line of a voiceover is inaudible next to the
next, and audio-to-video is conditioned on a signal it barely hears -- the mouth hardly
moves. Every synthesis is brought to one integrated loudness before it is written.

Pure numpy: the K-weighting is applied in the frequency domain, which is exact for the
mean square the measurement needs and has no per-sample loop.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

# Where a spoken line sits: a delivery level for dialogue stems, with the ceiling the
# encoder downstream will not clip.
SPEECH_TARGET_LUFS = -18.0
SPEECH_PEAK_CEILING_DBTP = -1.5

_ABSOLUTE_GATE_LUFS = -70.0
_RELATIVE_GATE_LU = -10.0
_BLOCK_SECONDS = 0.400
_HOP_SECONDS = 0.100
# Cancels the K-weighting's gain at 997 Hz so a full-scale sine there reads -3.01 LKFS.
_OFFSET_LU = -0.691
# The recommendation prints its filters for 48 kHz. Evaluating that design at each
# bin's physical frequency reads the same at any clip rate; redesigning for 24 kHz
# speech would warp the shelf by 0.3 dB at 1 kHz.
_DESIGN_RATE = 48000

Waveform = NDArray[np.float64]


class LevelledSpeech(NamedTuple):
    waveform: Waveform
    # None when the input gated out entirely (silence): it is returned untouched.
    input_lufs: float | None
    gain_db: float


def _biquad_response(
    b: tuple[float, float, float], a: tuple[float, float, float], w: NDArray[np.float64]
) -> NDArray[np.complex128]:
    z1 = np.exp(-1j * w).astype(np.complex128)
    z2 = z1 * z1
    return np.asarray((b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2), dtype=np.complex128)


def _k_weighting_response(freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
    """The two BS.1770-4 stages, the recommendation's own 48 kHz coefficients."""
    w = 2.0 * np.pi * freqs / _DESIGN_RATE
    # Stage 1: high shelf, +4 dB above ~1.7 kHz (head-related emphasis).
    shelf = _biquad_response(
        (1.53512485958697, -2.69169618940638, 1.19839281085285),
        (1.0, -1.69065929318241, 0.73248077421585),
        w,
    )
    # Stage 2: high-pass at ~38 Hz (the RLB weighting).
    high_pass = _biquad_response(
        (1.0, -2.0, 1.0),
        (1.0, -1.99004745483398, 0.99007225036621),
        w,
    )
    return shelf * high_pass


def _k_weight(waveform: Waveform, sample_rate: int) -> Waveform:
    # Zero padding keeps the circular convolution's wrap-around out of the signal.
    pad = int(0.5 * sample_rate)
    padded = np.concatenate([waveform, np.zeros(pad)])
    spectrum = np.fft.rfft(padded)
    freqs = np.fft.rfftfreq(padded.shape[0], d=1.0 / sample_rate).astype(np.float64)
    filtered = np.fft.irfft(spectrum * _k_weighting_response(freqs), n=padded.shape[0])
    return filtered[: waveform.shape[0]]


def _block_mean_squares(weighted: Waveform, sample_rate: int) -> NDArray[np.float64]:
    block = int(_BLOCK_SECONDS * sample_rate)
    hop = int(_HOP_SECONDS * sample_rate)
    if weighted.shape[0] <= block:
        # Shorter than one gating block: the whole clip is the block.
        return np.array([float(np.mean(weighted * weighted))])
    windows = np.lib.stride_tricks.sliding_window_view(weighted, block)[::hop]
    return np.mean(windows * windows, axis=1)


def _to_lufs(mean_square: float) -> float:
    if mean_square <= 0.0:
        return -math.inf
    return _OFFSET_LU + 10.0 * math.log10(mean_square)


def measure_loudness_lufs(waveform: Waveform, sample_rate: int) -> float | None:
    """Integrated loudness of a mono clip, gated as BS.1770-4 prescribes.

    None when nothing passes the absolute gate -- silence has no loudness.
    """
    if waveform.ndim != 1:
        raise ValueError(f"Expected a mono waveform, got shape {waveform.shape}")
    if waveform.shape[0] == 0:
        return None
    blocks = _block_mean_squares(_k_weight(waveform, sample_rate), sample_rate)
    block_lufs = np.array([_to_lufs(float(z)) for z in blocks])
    above_absolute = blocks[block_lufs > _ABSOLUTE_GATE_LUFS]
    if above_absolute.shape[0] == 0:
        return None
    relative_gate = _to_lufs(float(np.mean(above_absolute))) + _RELATIVE_GATE_LU
    kept = blocks[(block_lufs > _ABSOLUTE_GATE_LUFS) & (block_lufs > relative_gate)]
    if kept.shape[0] == 0:
        return None
    return _to_lufs(float(np.mean(kept)))


def true_peak_dbtp(waveform: Waveform) -> float:
    """Peak after 4x oversampling, the way a true-peak meter reads it."""
    n = waveform.shape[0]
    if n == 0:
        return -math.inf
    oversampled = np.fft.irfft(np.fft.rfft(waveform), n=4 * n) * 4.0
    peak = float(max(np.max(np.abs(oversampled)), np.max(np.abs(waveform))))
    return 20.0 * math.log10(peak) if peak > 0.0 else -math.inf


def level_speech(
    waveform: Waveform,
    sample_rate: int,
    *,
    target_lufs: float = SPEECH_TARGET_LUFS,
    ceiling_dbtp: float = SPEECH_PEAK_CEILING_DBTP,
) -> LevelledSpeech:
    """Scale a clip to the target loudness, never past the peak ceiling.

    One gain for the whole clip: a limiter or compressor would change the voice, and
    it is the relative level between lines that the voiceover needs fixed. A clip too
    peaky to reach the target lands below it rather than clipped.
    """
    loudness = measure_loudness_lufs(waveform, sample_rate)
    if loudness is None:
        return LevelledSpeech(waveform, None, 0.0)
    gain_db = min(target_lufs - loudness, ceiling_dbtp - true_peak_dbtp(waveform))
    return LevelledSpeech(waveform * (10.0 ** (gain_db / 20.0)), loudness, gain_db)
