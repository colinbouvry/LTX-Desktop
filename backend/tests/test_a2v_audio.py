"""A2V conditioning audio is shaped to the encoder's channel count before encoding.

Found by running a synthesized (mono) voiceover through audio-to-video: the request was
accepted, the GPU slot taken, and the audio VAE's first conv then failed on a one-plane
spectrogram. The same file upmixed to dual-mono rendered correctly.
"""

from __future__ import annotations

import pytest
import torch
from ltx_core.types import Audio

from services.a2v_pipeline.a2v_audio import match_audio_channels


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
