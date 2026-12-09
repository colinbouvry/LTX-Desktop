"""A2V conditioning audio is shaped to the encoder's channel count before encoding.

Found by running a synthesized (mono) voiceover through audio-to-video: the request was
accepted, the GPU slot taken, and the audio VAE's first conv then failed on a one-plane
spectrogram. The same file upmixed to dual-mono rendered correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from ltx_core.types import Audio

from inference.a2v_pipeline.a2v_audio import match_audio_channels


def _audio(channels: int, samples: int = 2400) -> Audio:
    # A ramp rather than zeros, so a channel that was copied can be told from one that
    # was merely allocated.
    ramp = torch.linspace(-1.0, 1.0, samples).repeat(1, channels, 1)
    return Audio(waveform=ramp, sampling_rate=24000)


class TestMatchAudioChannels:
    def test_mono_is_duplicated_to_the_requested_count(self):
        mono = _audio(1)

        out = match_audio_channels(mono, 2)

        assert tuple(out.waveform.shape) == (1, 2, 2400)
        assert torch.equal(out.waveform[0, 0], mono.waveform[0, 0])
        assert torch.equal(out.waveform[0, 1], mono.waveform[0, 0])
        assert out.sampling_rate == mono.sampling_rate

    def test_matching_audio_passes_through_untouched(self):
        stereo = _audio(2)

        assert match_audio_channels(stereo, 2) is stereo

    def test_upmix_keeps_dtype(self):
        mono = Audio(waveform=torch.zeros(1, 1, 100, dtype=torch.bfloat16), sampling_rate=16000)

        assert match_audio_channels(mono, 2).waveform.dtype == torch.bfloat16

    def test_refuses_a_channel_count_it_cannot_reconcile(self):
        with pytest.raises(ValueError, match="3 channels"):
            match_audio_channels(_audio(3), 2)

    def test_refuses_an_unbatched_waveform(self):
        flat = Audio(waveform=torch.zeros(1, 100), sampling_rate=16000)

        with pytest.raises(ValueError, match="batch, channels, samples"):
            match_audio_channels(flat, 2)


class TestPrepareConditioningAudio:
    """The two-stage A2V decodes the file itself and pads nothing, so the file is shaped first."""

    @staticmethod
    def _write_wav(path: Path, channels: int, seconds: float = 0.25, rate: int = 24000) -> None:
        import wave

        frames = int(seconds * rate)
        ramp = (torch.linspace(-0.5, 0.5, frames) * 32767).to(torch.int16)
        pcm = ramp.repeat(channels, 1).transpose(0, 1).contiguous().numpy().tobytes()
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(channels)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(pcm)

    @staticmethod
    def _describe(path: Path) -> tuple[int, int, int]:
        import wave

        with wave.open(str(path), "rb") as handle:
            return handle.getnchannels(), handle.getframerate(), handle.getnframes()

    def test_mono_becomes_dual_mono(self, tmp_path: Path):
        from inference.a2v_pipeline.a2v_audio import prepare_conditioning_audio

        source = tmp_path / "line.wav"
        self._write_wav(source, channels=1)

        result = Path(prepare_conditioning_audio(str(source), tmp_path / "scratch", min_duration=0.1))

        assert result != source and result.parent == tmp_path / "scratch"
        assert self._describe(result) == (2, 24000, int(0.25 * 24000))

    def test_short_speech_is_padded_with_silence_to_the_clip_length(self, tmp_path: Path):
        from inference.a2v_pipeline.a2v_audio import prepare_conditioning_audio

        source = tmp_path / "short.wav"
        self._write_wav(source, channels=2, seconds=0.25)

        result = Path(prepare_conditioning_audio(str(source), tmp_path / "scratch", min_duration=1.0))

        channels, rate, frames = self._describe(result)
        assert (channels, rate) == (2, 24000)
        # Padded to the requested length: the sampler asserts on a short audio latent and
        # only truncates a long one.
        assert frames == 24000

    def test_stereo_long_enough_is_returned_untouched(self, tmp_path: Path):
        from inference.a2v_pipeline.a2v_audio import prepare_conditioning_audio

        source = tmp_path / "stereo.wav"
        self._write_wav(source, channels=2, seconds=1.0)

        assert prepare_conditioning_audio(str(source), tmp_path / "scratch", min_duration=0.5) == str(source)
        assert not (tmp_path / "scratch").exists()


class TestTrimAudioToClip:
    def test_padded_soundtrack_is_cut_to_the_clip(self):
        from inference.a2v_pipeline.a2v_audio import trim_audio_to_clip

        # 8.54 s of audio for a 193-frame clip at 24 fps (8.04 s), as the padded copy is.
        audio = Audio(waveform=torch.zeros(2, int(8.54 * 24000)), sampling_rate=24000)

        trimmed = trim_audio_to_clip(audio, num_frames=193, frame_rate=24.0)

        assert trimmed.waveform.shape == (2, round(193 / 24.0 * 24000))

    def test_shorter_soundtrack_is_left_alone(self):
        from inference.a2v_pipeline.a2v_audio import trim_audio_to_clip

        audio = Audio(waveform=torch.zeros(2, 24000), sampling_rate=24000)

        assert trim_audio_to_clip(audio, num_frames=193, frame_rate=24.0) is audio
