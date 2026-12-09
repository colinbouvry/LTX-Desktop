"""Storyboard effects Home does not list: outpainting (widen the frame) and a new camera angle."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from api_types import (
    IcLoraControl,
    IcLoraGenerateCancelledResponse,
    IcLoraSettings,
    IcLoraVideoRecipeStoredParams,
    LoraEntry,
    OutpaintShare,
    PreprocessingStep,
    VideoAssetMetadata,
    VideoMeta,
)
from handlers.base import resolve_models_dir
from inference.interrupt import GenerationCancelledError
from runtime_config.model_download_specs import resolve_ic_lora_path
from services.features.ic_lora_recipes import get_ic_lora_recipe
from services.features.video.ic_lora_recipe import IcLoraRecipeExecutor
from services.generation_queue.types import OutputAllocation, OutputPlan
from services.records import AssetRecord, GenerationRecord
from tests.fakes.generation import FakeJobSession
from tests.http_error_assertions import assert_http_error
from tests.lora_catalog_helpers import add_ic_lora, download_spec

_WEIGHTS = "x.safetensors"


def _mp4(path: Path, *, width: int = 64, height: int = 32) -> Path:
    writer = imageio.get_writer(str(path), fps=8, codec="libx264", macro_block_size=None)
    for _ in range(8):
        writer.append_data(np.zeros((height, width, 3), dtype=np.uint8))
    writer.close()
    return path


def _install(fake_services, test_state, ic_lora_id: str, **overrides: object) -> None:
    add_ic_lora(
        fake_services,
        id=ic_lora_id,
        download=download_spec(_WEIGHTS),
        default_settings=IcLoraSettings(
            skip_stage_2=True, resolution_factor=1.0, audio_mode="source"
        ),
        **overrides,
    )
    models_dir = resolve_models_dir(test_state.state, test_state.config)
    weights = resolve_ic_lora_path(models_dir, ic_lora_id, _WEIGHTS)
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"weights")


def _install_outpainting(fake_services, test_state) -> None:
    _install(
        fake_services,
        test_state,
        "outpainting",
        allows_empty_prompt=True,
        preprocessing=[PreprocessingStep(utility="outpaint_canvas")],
        controls=[IcLoraControl(id="outpaint_pads", label="Canvas", kind="position_canvas")],
    )


def _create(client, recipe_id: str, video_id: str, **params: object):
    return client.post(
        f"/api/generations/ic-lora-recipes/{recipe_id}",
        json={
            "params": {"prompt": "", "model": "ltx-2.5-fast", "resolution": "540p", **params},
            "inputs": {"video": {"assetId": video_id}},
        },
    )


def test_outpainting_create_needs_room_at_a_local_cell_and_stores_it(
    client, test_state, fake_services, create_fake_model_files, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install_outpainting(fake_services, test_state)
    _install(fake_services, test_state, "deblur")
    video = client.post("/api/assets", json={"path": str(_mp4(tmp_path / "clip.mp4"))}).json()

    for room in (None, {"left": 0, "right": 0, "top": 0, "bottom": 0}):
        extra = {} if room is None else {"outpaint": room}
        assert_http_error(
            _create(client, "outpainting", video["id"], **extra),
            status_code=422,
            code="INVALID_GENERATION_SPEC",
            message="Outpainting needs room on at least one side.",
        )
    room = {"left": 0.15, "right": 0.15, "top": 0.0, "bottom": 0.0}
    # Refused either way: by the high-res setting when it is off, by outpainting when it is on.
    assert _create(client, "outpainting", video["id"], outpaint=room, resolution="2160p").status_code == 422
    assert_http_error(
        _create(client, "deblur", video["id"], prompt="sharp", outpaint=room),
        status_code=422,
        code="INVALID_GENERATION_SPEC",
        message="'deblur' takes no outpaint room.",
    )

    created = _create(client, "outpainting", video["id"], outpaint=room)
    assert created.status_code == 200, created.text
    assert created.json()["spec"]["params"]["outpaint"] == room


class _RecordingGenerator:
    """Keeps the request the run sends, and the size of the clip it is given."""

    def __init__(self, ic_lora) -> None:
        self._ic_lora = ic_lora
        self.request: object = None
        self.clip_size: tuple[int, int] | None = None

    def recipe_run_frames(self, **kwargs: object):
        return self._ic_lora.recipe_run_frames(**kwargs)

    def generate_local_reserved(self, request: object, **_kwargs: object) -> object:
        self.request = request
        frame = imageio.get_reader(str(getattr(request, "input_path"))).get_data(0)
        self.clip_size = (frame.shape[1], frame.shape[0])
        return IcLoraGenerateCancelledResponse(status="cancelled")


def test_outpainting_run_keeps_the_whole_clip_and_sizes_the_run_for_the_wider_canvas(
    test_state, fake_services, create_fake_model_files, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install_outpainting(fake_services, test_state)
    # 2:1. A plain recipe would crop it to the nearest ratio; outpainting must not.
    source = _mp4(tmp_path / "wide.mp4", width=64, height=32)
    asset = AssetRecord(
        id="clip",
        media_kind="video",
        origin="uploaded",
        path=str(source),
        mime_type="video/mp4",
        name="wide.mp4",
        metadata=VideoAssetMetadata(
            mediaType="video",
            metadata=VideoMeta(
                width=64,
                height=32,
                durationMs=1000,
                sizeBytes=source.stat().st_size,
                audioStreamCount=0,
                fps=8,
            ),
        ),
        created_at=0,
    )
    params = IcLoraVideoRecipeStoredParams(
        prompt="",
        model="ltx-2.5-fast",
        resolution="540p",
        audioMode="off",
        fps=8,
        loras=[LoraEntry(ref="", scale=1.0, catalogId="outpainting")],
        outpaint=OutpaintShare(left=0.25, right=0.25),
    )
    generation = GenerationRecord(
        id="gen",
        feature="outpainting",
        contract_version=1,
        status="running",
        spec={
            "params": params.model_dump(mode="json"),
            "inputs": {"video": {"assetId": asset.id}},
        },
        created_at=0,
        queued_at=0,
        attempt_count=1,
        started_at=0,
        outputs=(),
    )
    generator = _RecordingGenerator(test_state.ic_lora)

    class _Clip:
        def get_asset(self, asset_id: str) -> AssetRecord | None:
            return asset if asset_id == asset.id else None

    executor = IcLoraRecipeExecutor(
        generator,
        _Clip(),
        lambda: test_state.config.default_models_dir,
        catalog_id="outpainting",
    )
    output = OutputAllocation(
        plan=OutputPlan(slot="output", media_kind="video", mime_type="video/mp4", name="output.mp4"),
        asset_id="out",
        dest_path=str(tmp_path / "output.mp4"),
    )
    try:
        executor.execute(generation, (output,), FakeJobSession())
    except GenerationCancelledError:
        pass
    else:
        raise AssertionError("the reserved call did not return")

    request = generator.request
    assert generator.clip_size == (64, 32)
    pads = getattr(request, "outpaint_pads")
    # A quarter of the 64 px width on each side, in the clip's own pixels.
    assert (pads.left, pads.right, pads.top, pads.bottom) == (16, 16, 0, 0)
    # The canvas is 96x32 (3:1): the run takes the closest ratio, 21:9, not the clip's 2:1.
    resolution = getattr(request, "resolution")
    assert resolution.width / resolution.height > 2.2


def test_camera_angle_runs_through_the_queue_but_is_not_on_home(
    client, test_state, fake_services, create_fake_model_files, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install(fake_services, test_state, "crossview-prompt")
    recipe = get_ic_lora_recipe("crossview-prompt")
    assert recipe is not None and recipe.listed is False
    video = client.post("/api/assets", json={"path": str(_mp4(tmp_path / "clip.mp4"))}).json()

    prompt = "crossview. new camera angle: to the right, same height, closer."
    created = _create(
        client, "crossview-prompt", video["id"], prompt=prompt, promptProvenance="enhanced"
    )
    assert created.status_code == 200, created.text
    assert created.json()["spec"]["params"]["prompt"] == prompt
