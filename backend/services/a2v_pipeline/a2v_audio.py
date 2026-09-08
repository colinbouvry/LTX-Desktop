"""Shape the conditioning audio to what the audio VAE encoder accepts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ltx_core.types import Audio


def match_audio_channels(audio: "Audio", channels: int) -> "Audio":
    """Return ``audio`` with exactly ``channels`` channels, upmixing mono by duplication.

    The LTX audio VAE was trained on stereo: its first conv takes ``in_channels`` (2)
    spectrogram planes, and ``decode_audio_from_file`` keeps whatever channel count the
    file has. A mono wav -- a synthesized voiceover line, a phone voice memo -- therefore
    reached that conv as a single plane and failed there with a shape error, well after
    the request had been accepted and the GPU slot taken.

    Dual-mono is what an ``ffmpeg -ac 2`` upmix produces and what the model renders
    correctly from, so mono is duplicated rather than resampled or mixed. The same
    waveform is later trimmed and muxed into the output, and that path asserts stereo
    too, so this has to happen once, right after decoding, not inside the encoder call.

    Anything else that does not already match is refused here with a message that names
    the problem, instead of surfacing as a conv2d weight mismatch.
    """
    waveform = audio.waveform
    if waveform.dim() != 3:
        raise ValueError(
            f"Conditioning audio must be shaped (batch, channels, samples); got {tuple(waveform.shape)}"
        )
    have = int(waveform.shape[1])
    if have == channels:
        return audio
    if have == 1:
        # repeat(), not expand(): the result also feeds the output muxer, which hands the
        # samples to an encoder that does not tolerate a stride-0 channel axis. A few
        # seconds of speech is not worth the risk of a silent copy going wrong there.
        return replace(audio, waveform=waveform.repeat(1, channels, 1))
    raise ValueError(
        f"Conditioning audio has {have} channels; the audio VAE takes {channels}. "
        "Downmix the file to mono or stereo before using it for audio-to-video."
    )
