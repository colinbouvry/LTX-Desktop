"""POST /api/hdr/convert turns a finished SDR clip into an HDR master."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import _IC_LORA_MODEL_ID


@pytest.fixture(autouse=True)
def _installed_models(create_fake_model_files, create_fake_hdr_files):
    # The HDR adapter only runs on an IC-LoRA-capable generation.
    create_fake_model_files(model_id=_IC_LORA_MODEL_ID)
    create_fake_hdr_files()


def _source_video(tmp_path: Path) -> Path:
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fake video")
    return path


class TestHdrConvert:
    def test_converts_and_returns_both_outputs(self, client, tmp_path, fake_services):
        source = _source_video(tmp_path)

        response = client.post("/api/hdr/convert", json={"video_path": str(source)})

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "complete"
        assert Path(body["video_path"]).is_file()
        # EXR frames sit beside the master; the client needs the directory to offer them.
        assert body["exr_dir"].endswith("_exr")

    def test_passes_the_source_dimensions_through(self, client, tmp_path, fake_services):
        source = _source_video(tmp_path)

        client.post("/api/hdr/convert", json={"video_path": str(source), "seed": 7})

        conversion = fake_services.hdr_pipeline.conversions[-1]
        assert conversion["source_path"] == str(source)
        assert conversion["seed"] == 7
        # Conversion must keep the clip's own size and length: it re-renders the same
        # footage, so resampling it would be a different operation.
        assert conversion["num_frames"] > 0
        assert conversion["width"] > 0 and conversion["height"] > 0

    def test_loads_both_adapter_files(self, client, tmp_path, fake_services):
        """The scene embeddings are as required as the LoRA, and easy to forget."""
        client.post("/api/hdr/convert", json={"video_path": str(_source_video(tmp_path))})

        created = fake_services.hdr_pipeline.conversions[0]
        assert created["hdr_lora_path"].endswith("ltx-2.3-22b-ic-lora-hdr-0.9.safetensors")
        assert created["scene_embeddings_path"].endswith("hdr-scene-emb.safetensors")

    def test_records_provenance_so_the_result_reaches_a_project(self, client, tmp_path, fake_services):
        response = client.post("/api/hdr/convert", json={"video_path": str(_source_video(tmp_path))})

        sidecar = Path(response.json()["video_path"] + ".gen.json")
        assert sidecar.is_file()
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        assert recorded["model"] == "ltx-2.3-22b-ic-lora-hdr"
        assert recorded["prompt"].startswith("HDR conversion of")

    def test_runs_on_an_ic_lora_capable_model_not_the_active_one(
        self, client, test_state, tmp_path, create_fake_model_files
    ):
        """A 2.3 adapter on a 2.5 transformer loads fine and then decodes to NaN.

        The encoder turns that into a black clip carrying correct HDR tags, so nothing
        downstream reports a failure. Pinning the base model is the only guard.
        """
        create_fake_model_files(model_id="ltx-2.5-22b-distilled")
        test_state.state.app_settings.active_ltx_model_id = "ltx-2.5-22b-distilled"

        client.post("/api/hdr/convert", json={"video_path": str(_source_video(tmp_path))})

        assert test_state.state.gpu_slot is not None
        assert test_state.state.gpu_slot.active_pipeline.ltx_model_id == _IC_LORA_MODEL_ID

    def test_rejects_conversion_without_an_ic_lora_capable_model(
        self, client, test_state, tmp_path, monkeypatch
    ):
        import runtime_config.model_download_specs as specs

        monkeypatch.setattr(specs, "resolve_ic_lora_capable_ltx_model_id", lambda _: None)

        response = client.post("/api/hdr/convert", json={"video_path": str(_source_video(tmp_path))})

        assert response.status_code == 409

    def test_missing_source_is_rejected(self, client, tmp_path):
        response = client.post("/api/hdr/convert", json={"video_path": str(tmp_path / "nope.mp4")})

        assert response.status_code == 400

    def test_rejects_out_of_range_conditioning_strength(self, client, tmp_path):
        source = _source_video(tmp_path)

        assert client.post(
            "/api/hdr/convert", json={"video_path": str(source), "conditioning_strength": 2.5}
        ).status_code == 422
