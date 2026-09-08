"""Shape the conditioning audio to what the audio VAE encoder accepts."""

from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path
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


def prepare_conditioning_audio(audio_path: str, out_dir: Path, *, min_duration: float) -> str:
    """Path to a copy of ``audio_path`` shaped for a pipeline that decodes the file itself.

    The library's two-stage A2V reads ``audio_path`` on its own, encodes it, and truncates
    the audio latent to the clip's length -- but never pads it, so speech shorter than the
    clip fails inside the sampler on a latent-shape assertion. Its encoder also takes two
    channels. Both are settled here, on disk, since :func:`match_audio_channels` cannot
    reach a tensor the library decodes: mono is duplicated to dual-mono and anything
    shorter than ``min_duration`` seconds is padded with silence. PCM 16-bit at the source
    rate, nothing resampled. Returns the original path when neither applies.
    """
    import torch
    from ltx_pipelines.utils.media_io import decode_audio_from_file

    decoded = decode_audio_from_file(audio_path, torch.device("cpu"))
    if decoded is None:
        raise ValueError(f"Audio file contains no audio stream: {audio_path}")
    rate = int(decoded.sampling_rate)
    waveform = decoded.waveform
    changed = False
    if int(waveform.shape[1]) == 1:
        waveform = match_audio_channels(decoded, 2).waveform
        changed = True
    needed = int(round(min_duration * rate))
    if int(waveform.shape[-1]) < needed:
        waveform = torch.nn.functional.pad(waveform, (0, needed - int(waveform.shape[-1])))
        changed = True
    if not changed:
        return audio_path
    # (channels, samples) -> interleaved (samples, channels), as the WAV container wants it.
    pcm = (waveform[0].clamp(-1.0, 1.0) * 32767.0).to(torch.int16).transpose(0, 1).contiguous().numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{Path(audio_path).stem}.conditioning.wav"
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(int(waveform.shape[1]))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return str(target)


def trim_audio_to_clip(audio: "Audio", num_frames: int, frame_rate: float) -> "Audio":
    """Cut a returned soundtrack to the clip it accompanies.

    The two-stage pipeline muxes whatever it decoded, and what it decoded is the padded
    conditioning copy, so the file would otherwise run on past the last frame over a
    frozen picture. Same trim the distilled path applies.
    """
    max_samples = round(num_frames / frame_rate * audio.sampling_rate)
    if int(audio.waveform.shape[-1]) <= max_samples:
        return audio
    return replace(audio, waveform=audio.waveform[..., :max_samples])
