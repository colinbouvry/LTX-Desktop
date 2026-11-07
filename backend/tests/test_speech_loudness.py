"""Every synthesized line is levelled to one loudness before it is handed back."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from services.tts_pipeline.loudness import (
    SPEECH_PEAK_CEILING_DBTP,
    SPEECH_TARGET_LUFS,
    level_speech,
    measure_loudness_lufs,
    true_peak_dbtp,
)
from services.tts_pipeline.pcm_wav import read_mono_pcm16

RATE = 24000


def sine(level_dbfs: float, seconds: float = 3.0, hz: float = 997.0) -> np.ndarray:
    amplitude = math.sqrt(2.0) * 10.0 ** (level_dbfs / 20.0)
    t = np.arange(int(seconds * RATE)) / RATE
    return amplitude * np.sin(2.0 * math.pi * hz * t)


class TestMeasure:
    def test_reads_the_bs1770_reference_tone(self):
        # The recommendation's calibration point: a full-scale 997 Hz sine is -3.01 LKFS.
        full_scale = np.sin(2.0 * math.pi * 997.0 * np.arange(3 * RATE) / RATE)

        assert measure_loudness_lufs(full_scale, RATE) == pytest.approx(-3.01, abs=0.1)

    def test_tracks_level(self):
        quiet = measure_loudness_lufs(sine(-40.0), RATE)
        loud = measure_loudness_lufs(sine(-20.0), RATE)

        assert quiet is not None and loud is not None
        assert loud - quiet == pytest.approx(20.0, abs=0.1)

    def test_silence_has_no_loudness(self):
        assert measure_loudness_lufs(np.zeros(2 * RATE), RATE) is None
        assert measure_loudness_lufs(np.zeros(0), RATE) is None

    def test_gates_out_the_silence_around_a_line(self):
        # Integrated loudness is of the speech, not averaged down by the pauses: a line
        # padded with silence reads the same as the line alone.
        line = sine(-25.0, seconds=6.0)
        padded = np.concatenate([np.zeros(RATE), line, np.zeros(2 * RATE)])

        alone = measure_loudness_lufs(line, RATE)
        assert alone is not None
        # Ungated, the pauses would read it 3 dB quieter. The blocks straddling the
        # line's edges still count, so a small drift remains.
        assert measure_loudness_lufs(padded, RATE) == pytest.approx(alone, abs=0.3)

    def test_measures_a_clip_shorter_than_a_gating_block(self):
        assert measure_loudness_lufs(sine(-20.0, seconds=0.2), RATE) == pytest.approx(-20.0, abs=0.5)

    def test_refuses_stereo(self):
        with pytest.raises(ValueError, match="mono"):
            measure_loudness_lufs(np.zeros((2, RATE)), RATE)


class TestLevel:
    def test_brings_a_quiet_line_to_the_target(self):
        levelled = level_speech(sine(-40.0), RATE)

        assert levelled.input_lufs == pytest.approx(-40.0, abs=0.1)
        assert levelled.gain_db == pytest.approx(SPEECH_TARGET_LUFS + 40.0, abs=0.1)
        assert measure_loudness_lufs(levelled.waveform, RATE) == pytest.approx(SPEECH_TARGET_LUFS, abs=0.1)

    def test_brings_a_loud_line_down(self):
        levelled = level_speech(sine(-6.0), RATE)

        assert levelled.gain_db < 0
        assert measure_loudness_lufs(levelled.waveform, RATE) == pytest.approx(SPEECH_TARGET_LUFS, abs=0.1)

    def test_stops_at_the_peak_ceiling(self):
        # A quiet line with one loud click: reaching the target would push the click
        # past full scale. The line lands under the target instead of clipping -- a
        # limiter would work, but it would change the voice.
        peaky = sine(-40.0)
        peaky[RATE] = 0.5

        levelled = level_speech(peaky, RATE)

        assert true_peak_dbtp(levelled.waveform) <= SPEECH_PEAK_CEILING_DBTP + 0.05
        loudness = measure_loudness_lufs(levelled.waveform, RATE)
        assert loudness is not None and loudness < SPEECH_TARGET_LUFS - 3

    def test_leaves_silence_alone(self):
        silence = np.zeros(RATE)

        levelled = level_speech(silence, RATE)

        assert levelled.input_lufs is None
        assert levelled.gain_db == 0.0
        assert levelled.waveform is silence


class TestThroughTheHandler:
    @pytest.fixture
    def _installed_pocket(self, create_fake_pocket_tts_files):
        create_fake_pocket_tts_files()

    def test_synthesized_line_is_at_the_target(self, client, _installed_pocket, fake_services):
        # Pocket's voices come out anywhere between -18 and -41 LUFS; a line from a
        # quiet one must sound as loud as a line from a loud one.
        fake_services.pocket_tts_pipeline.tone_dbfs = -38.0

        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Bertrand. Ton chiffre, il vient d'où ?", "voice": "eve"},
        )

        assert response.status_code == 200
        body = response.json()
        waveform, rate = read_mono_pcm16(Path(body["audio_path"]))
        assert rate == body["sample_rate"]
        assert measure_loudness_lufs(waveform, rate) == pytest.approx(SPEECH_TARGET_LUFS, abs=0.2)
        assert len(waveform) / rate == pytest.approx(body["duration"], abs=0.05)

    def test_a_silent_result_stays_a_valid_file(self, client, _installed_pocket, fake_services):
        fake_services.pocket_tts_pipeline.tone_dbfs = None

        response = client.post("/api/speech/synthesize", json={"text": "Une réplique.", "voice": "eve"})

        waveform, _ = read_mono_pcm16(Path(response.json()["audio_path"]))
        assert not np.any(waveform)
