"""/api/speech synthesizes a voiceover line locally, on the CPU."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest


@pytest.fixture
def _installed_tts(create_fake_tts_files):
    create_fake_tts_files()


class TestSpeechVoices:
    def test_reports_unavailable_before_the_model_is_downloaded(self, client):
        response = client.get("/api/speech/voices")

        assert response.status_code == 200
        body = response.json()
        # Not an error: the UI uses this to offer the download instead of the voices.
        assert body["available"] is False
        assert body["voices"] == []

    def test_lists_voices_with_their_language(self, client, _installed_tts):
        response = client.get("/api/speech/voices")

        assert response.status_code == 200
        body = response.json()
        assert body["available"] is True
        languages = {v["id"]: v["language"] for v in body["voices"]}
        # The language comes from the voice name's first letter, so a French voice must
        # never be offered as English -- feeding French text to an "a" voice phonemizes
        # it as English and yields fluent nonsense rather than an error.
        assert languages["ff_siwis"] == "fr-fr"
        assert languages["af_heart"] == "en-us"
        assert languages["bf_emma"] == "en-gb"


class TestSynthesize:
    def test_writes_a_wav_and_reports_its_real_duration(self, client, _installed_tts):
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "She turns, and the light catches her face.", "voice": "af_heart"},
        )

        assert response.status_code == 200
        body = response.json()
        path = Path(body["audio_path"])
        assert path.is_file()
        assert path.suffix == ".wav"
        assert body["duration"] > 0
        assert body["sample_rate"] == 24000

        # A2V picks a frame count from this duration, so it has to describe the file
        # that was actually written rather than an estimate made before writing it.
        with wave.open(str(path), "rb") as handle:
            on_disk = handle.getnframes() / handle.getframerate()
        assert on_disk == pytest.approx(body["duration"], abs=0.05)

    def test_keeps_speech_out_of_the_outputs_scan(self, client, _installed_tts, test_state):
        response = client.post(
            "/api/speech/synthesize", json={"text": "A line of dialogue.", "voice": "af_heart"}
        )

        path = Path(response.json()["audio_path"])
        # Speech is an input to generation, not a render. The external-generations poll
        # iterdirs the top level of the outputs dir, so a wav sitting directly in it
        # would be offered to the user as a finished clip.
        assert path.parent == test_state.config.outputs_dir / "speech"

    def test_passes_the_voice_and_speed_to_the_pipeline(
        self, client, _installed_tts, fake_services
    ):
        client.post(
            "/api/speech/synthesize",
            json={"text": "Faster, please.", "voice": "am_puck", "speed": 1.5},
        )

        call = fake_services.tts_pipeline.synthesized[-1]
        assert call["voice"] == "am_puck"
        assert call["speed"] == 1.5

    def test_resolves_both_model_files(self, client, _installed_tts, fake_services):
        client.post(
            "/api/speech/synthesize", json={"text": "Anything.", "voice": "af_heart"}
        )

        model_path, voices_path = fake_services.tts_pipeline.create_calls[-1]
        # The voices bundle is as required as the model: the real loader raises on a
        # missing one rather than falling back to a default voice.
        assert model_path.endswith("kokoro-v1.0.onnx")
        assert voices_path.endswith("voices-v1.0.bin")

    def test_loads_the_model_once_across_requests(self, client, _installed_tts, fake_services):
        for _ in range(3):
            client.post(
                "/api/speech/synthesize", json={"text": "Again.", "voice": "af_heart"}
            )

        assert len(fake_services.tts_pipeline.create_calls) == 1

    def test_rejects_an_unknown_voice(self, client, _installed_tts):
        response = client.post(
            "/api/speech/synthesize", json={"text": "Hello.", "voice": "not_a_voice"}
        )

        assert response.status_code == 400

    def test_rejects_empty_text(self, client, _installed_tts):
        response = client.post(
            "/api/speech/synthesize", json={"text": "", "voice": "af_heart"}
        )

        assert response.status_code == 422

    def test_refuses_before_the_model_is_downloaded(self, client):
        response = client.post(
            "/api/speech/synthesize", json={"text": "Hello.", "voice": "af_heart"}
        )

        assert response.status_code == 409


class TestDescribeSpeechCheckpoints:
    """The speech panel sizes its download button from /api/models/describe."""

    _CP_IDS = ["kokoro-82m-onnx", "kokoro-82m-voices"]

    def test_describes_both_files_before_download(self, client):
        response = client.post("/api/models/describe", json={"cp_ids": self._CP_IDS})

        assert response.status_code == 200
        by_id = {cp["cp_id"]: cp for cp in response.json()["checkpoints"]}
        assert set(by_id) == set(self._CP_IDS)
        # Neither file is part of an LTX generation, so the role walk must fall through
        # to "support" rather than raise on an id it has never seen.
        assert {cp["role"] for cp in by_id.values()} == {"support"}
        assert all(cp["downloaded"] is False for cp in by_id.values())
        # Sizes come from the specs so the UI never hardcodes a number that drifts.
        assert by_id["kokoro-82m-onnx"]["size_bytes"] == 325_532_387
        assert by_id["kokoro-82m-voices"]["size_bytes"] == 28_214_398

    def test_reports_downloaded_once_installed(self, client, _installed_tts):
        response = client.post("/api/models/describe", json={"cp_ids": self._CP_IDS})

        assert all(cp["downloaded"] is True for cp in response.json()["checkpoints"])
