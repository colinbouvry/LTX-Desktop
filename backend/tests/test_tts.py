"""/api/speech synthesizes a voiceover line locally, on the CPU, with one of two engines."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest


@pytest.fixture
def _installed_kokoro(create_fake_tts_files):
    create_fake_tts_files()


@pytest.fixture
def _installed_pocket(create_fake_pocket_tts_files):
    create_fake_pocket_tts_files()


class TestSpeechVoices:
    def test_reports_nothing_installed(self, client):
        response = client.get("/api/speech/voices")

        assert response.status_code == 200
        body = response.json()
        # Not an error: the UI uses this to offer downloads instead of voices.
        assert body["available"] is False
        assert body["voices"] == []
        assert body["default_engine"] == "pocket-tts"
        engines = {e["id"]: e for e in body["engines"]}
        assert set(engines) == {"pocket-tts", "kokoro"}
        assert all(e["available"] is False for e in engines.values())
        assert engines["pocket-tts"]["default"] is True
        assert engines["kokoro"]["default"] is False

    def test_each_engine_says_what_to_download(self, client):
        engines = {e["id"]: e for e in client.get("/api/speech/voices").json()["engines"]}

        # The panel hands these straight to /api/models/download, so they must be the
        # complete set: a partial install loads nothing.
        assert engines["pocket-tts"]["cp_ids"] == ["pocket-tts-fr"]
        assert engines["kokoro"]["cp_ids"] == ["kokoro-82m-onnx", "kokoro-82m-voices"]

    def test_kokoro_alone_does_not_make_the_default_ready(self, client, _installed_kokoro):
        body = client.get("/api/speech/voices").json()

        # Kokoro's voices are usable, but "available" answers for the default engine.
        assert body["available"] is False
        assert {v["engine"] for v in body["voices"]} == {"kokoro"}
        languages = {v["id"]: v["language"] for v in body["voices"]}
        # The language comes from the voice name's first letter, so a French voice must
        # never be offered as English -- feeding French text to an "a" voice phonemizes
        # it as English and yields fluent nonsense rather than an error.
        assert languages["ff_siwis"] == "fr-fr"
        assert languages["af_heart"] == "en-us"
        assert languages["bf_emma"] == "en-gb"

    def test_lists_both_engines_once_installed(self, client, _installed_kokoro, _installed_pocket):
        body = client.get("/api/speech/voices").json()

        assert body["available"] is True
        by_engine: dict[str, set[str]] = {}
        for v in body["voices"]:
            by_engine.setdefault(v["engine"], set()).add(v["id"])
        assert by_engine["pocket-tts"] == {"estelle", "eve", "george", "paul"}
        assert "af_heart" in by_engine["kokoro"]
        assert all(v["language"] == "fr-fr" for v in body["voices"] if v["engine"] == "pocket-tts")
        engines = {e["id"]: e for e in body["engines"]}
        # Pocket has no rate control; the panel hides the speed selector for it.
        assert engines["pocket-tts"]["supports_speed"] is False
        assert engines["kokoro"]["supports_speed"] is True

    def test_listing_voices_loads_no_engine(self, client, _installed_pocket, fake_services):
        client.get("/api/speech/voices")

        # The panel lists voices on every open; a Pocket load is a second and several
        # hundred MB, so listing must come from the pack's file names alone.
        assert fake_services.pocket_tts_pipeline.list_calls
        assert fake_services.pocket_tts_pipeline.create_calls == []


class TestSynthesize:
    def test_defaults_to_pocket_tts(self, client, _installed_pocket, fake_services):
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Bonjour, je m'appelle Estelle.", "voice": "estelle"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["engine"] == "pocket-tts"
        assert fake_services.pocket_tts_pipeline.synthesized[-1]["voice"] == "estelle"
        assert fake_services.tts_pipeline.synthesized == []

    def test_writes_a_wav_and_reports_its_real_duration(self, client, _installed_pocket):
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Tu aurais dû me le dire avant qu'on vienne ici.", "voice": "paul"},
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

    def test_keeps_speech_out_of_the_outputs_scan(self, client, _installed_pocket, test_state):
        response = client.post(
            "/api/speech/synthesize", json={"text": "Une réplique.", "voice": "eve"}
        )

        path = Path(response.json()["audio_path"])
        # Speech is an input to generation, not a render. The external-generations poll
        # iterdirs the top level of the outputs dir, so a wav sitting directly in it
        # would be offered to the user as a finished clip.
        assert path.parent == test_state.config.outputs_dir / "speech"

    def test_kokoro_on_request(self, client, _installed_kokoro, _installed_pocket, fake_services):
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Faster, please.", "voice": "am_puck", "speed": 1.5, "engine": "kokoro"},
        )

        assert response.status_code == 200
        assert response.json()["engine"] == "kokoro"
        call = fake_services.tts_pipeline.synthesized[-1]
        assert call["voice"] == "am_puck"
        assert call["speed"] == 1.5

    def test_resolves_the_pocket_pack_and_language(self, client, _installed_pocket, fake_services):
        client.post("/api/speech/synthesize", json={"text": "Bonjour.", "voice": "estelle"})

        pack_dir, language = fake_services.pocket_tts_pipeline.create_calls[-1]
        assert pack_dir.endswith("pocket-tts-fr")
        assert language == "french_24l"

    def test_resolves_both_kokoro_files(self, client, _installed_kokoro, fake_services):
        client.post(
            "/api/speech/synthesize",
            json={"text": "Anything.", "voice": "af_heart", "engine": "kokoro"},
        )

        model_path, voices_path = fake_services.tts_pipeline.create_calls[-1]
        # The voices file is as required as the model: the real loader raises on a
        # missing one rather than falling back to a default voice.
        assert model_path.endswith("kokoro-v1.0.onnx")
        assert voices_path.endswith("voices-v1.0.bin")

    def test_loads_each_engine_once_across_requests(
        self, client, _installed_kokoro, _installed_pocket, fake_services
    ):
        for _ in range(3):
            client.post("/api/speech/synthesize", json={"text": "Encore.", "voice": "estelle"})
            client.post(
                "/api/speech/synthesize",
                json={"text": "Again.", "voice": "af_heart", "engine": "kokoro"},
            )

        assert len(fake_services.pocket_tts_pipeline.create_calls) == 1
        assert len(fake_services.tts_pipeline.create_calls) == 1

    def test_rejects_a_voice_from_the_other_engine(self, client, _installed_kokoro, _installed_pocket):
        response = client.post(
            "/api/speech/synthesize", json={"text": "Hello.", "voice": "af_heart"}
        )

        # af_heart is a Kokoro voice; the default engine is Pocket.
        assert response.status_code == 400

    def test_rejects_empty_text(self, client, _installed_pocket):
        response = client.post(
            "/api/speech/synthesize", json={"text": "", "voice": "estelle"}
        )

        assert response.status_code == 422

    def test_refuses_an_engine_that_is_not_downloaded(self, client, _installed_kokoro):
        # Kokoro is installed, but the request goes to the default engine, which is not.
        response = client.post(
            "/api/speech/synthesize", json={"text": "Bonjour.", "voice": "estelle"}
        )

        assert response.status_code == 409


class TestDescribeSpeechCheckpoints:
    """The speech panel sizes its download buttons from /api/models/describe."""

    _CP_IDS = ["pocket-tts-fr", "kokoro-82m-onnx", "kokoro-82m-voices"]

    def test_describes_every_speech_file_before_download(self, client):
        response = client.post("/api/models/describe", json={"cp_ids": self._CP_IDS})

        assert response.status_code == 200
        by_id = {cp["cp_id"]: cp for cp in response.json()["checkpoints"]}
        assert set(by_id) == set(self._CP_IDS)
        # None of these is part of an LTX generation, so the role walk must fall through
        # to "support" rather than raise on an id it has never seen.
        assert {cp["role"] for cp in by_id.values()} == {"support"}
        assert all(cp["downloaded"] is False for cp in by_id.values())
        # Sizes come from the specs so the UI never hardcodes a number that drifts.
        assert by_id["pocket-tts-fr"]["size_bytes"] == 1_336_317_921
        assert by_id["kokoro-82m-onnx"]["size_bytes"] == 325_532_387
        assert by_id["kokoro-82m-voices"]["size_bytes"] == 28_214_398

    def test_reports_downloaded_once_installed(self, client, _installed_kokoro, _installed_pocket):
        response = client.post("/api/models/describe", json={"cp_ids": self._CP_IDS})

        assert all(cp["downloaded"] is True for cp in response.json()["checkpoints"])


class TestPocketPackDownload:
    def test_snapshot_is_filtered_to_the_french_pack(self, client, fake_services):
        # The repo also holds five other languages, some 5 GB a French install has no
        # use for; the snapshot must carry the pack's patterns down to the downloader.
        response = client.post(
            "/api/models/download", json={"type": "download", "cp_ids": ["pocket-tts-fr"]}
        )

        assert response.status_code == 200
        snapshots = [c for c in fake_services.model_downloader.calls if c["kind"] == "snapshot"]
        assert snapshots, "expected a snapshot download for the folder checkpoint"
        assert snapshots[-1]["repo_id"] == "kyutai/pocket-tts-without-voice-cloning"
        assert snapshots[-1]["allow_patterns"] == [
            "languages/french_24l/*",
            "languages/french_24l/embeddings/*",
        ]
