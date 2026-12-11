"""Tool behaviour against a real (fake) backend over a real socket."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ltx_desktop_mcp import server
from ltx_desktop_mcp import storyboard_project as project
from tests.fake_backend import FakeBackend, FakeState


@pytest.fixture(autouse=True)
def _reset_active_generation():
    """Tools keep the in-flight render in a module global; don't leak it between tests."""
    server._active = None
    yield
    if server._active is not None and not server._active.task.done():
        server._active.task.cancel()
    server._active = None


async def _call(name: str, **arguments: object) -> str:
    """Return what the caller sees: the tool's text, or a raised ToolError's message.

    The SDK turns a ToolError into an error result carrying its message, so both paths
    end up in front of the agent and both are worth asserting on.
    """
    try:
        result = await server.mcp.call_tool(name, arguments)
    except ToolError as exc:
        return str(exc)
    return result.content[0].text


@pytest.fixture
def backend(monkeypatch):
    state = FakeState()
    with FakeBackend(state) as running:
        monkeypatch.setenv("LTX_BACKEND_URL", running.url)
        monkeypatch.delenv("LTX_AUTH_TOKEN", raising=False)
        yield running


@pytest.mark.anyio
async def test_generate_returns_before_the_render_finishes(backend):
    """The POST blocks for the whole render, so the tool must not wait on it."""
    backend.state.generate_delay_seconds = 30.0

    started = asyncio.get_running_loop().time()
    text = await _call("ltx_generate_video", prompt="a buoy on calm water")
    elapsed = asyncio.get_running_loop().time() - started

    assert elapsed < 5.0, "ltx_generate_video blocked on the render"
    assert "started" in text.lower()
    assert server._active is not None and not server._active.task.done()


@pytest.mark.anyio
async def test_progress_reports_the_output_path_once_complete(backend):
    backend.state.generate_delay_seconds = 0.0
    await _call("ltx_generate_video", prompt="a buoy", resolution="540p")
    await asyncio.wait_for(server._active.task, timeout=10)

    text = await _call("ltx_generation_progress", response_format="json")
    assert json.loads(text)["video_path"] == backend.state.video_path


@pytest.mark.anyio
async def test_progress_surfaces_a_failed_render(backend):
    """A failed POST is only visible through the task; /progress would still say idle."""
    backend.state.generate_error = (400, "INVALID_LOCAL_RESOLUTION")
    await _call("ltx_generate_video", prompt="a buoy", resolution="2160p")
    with pytest.raises(Exception):
        await asyncio.wait_for(server._active.task, timeout=10)

    text = await _call("ltx_generation_progress")
    assert "failed" in text.lower()
    # The backend sends a bare code; the client must attach something actionable.
    assert "ltx_list_models" in text


@pytest.mark.anyio
async def test_generate_refuses_while_the_desktop_app_is_rendering(backend):
    """One GPU slot: a render started elsewhere must not be clobbered."""
    backend.state.status = "running"
    text = await _call("ltx_generate_video", prompt="a buoy")
    assert "already generating" in text.lower()
    assert server._active is None


@pytest.mark.anyio
async def test_generate_rejects_auto_duration_with_audio(backend):
    text = await _call(
        "ltx_generate_video", prompt="someone speaking", duration_seconds=None, audio_path="a.wav"
    )
    assert "audio" in text.lower()
    assert backend.state.generate_calls == []


@pytest.mark.anyio
async def test_generate_forwards_settings_with_backend_field_names(backend):
    await _call(
        "ltx_generate_video",
        prompt="a buoy",
        resolution="1080p",
        aspect_ratio="21:9",
        duration_seconds=10,
        fps=25,
        seed=42,
    )
    await asyncio.wait_for(server._active.task, timeout=10)

    sent = backend.state.generate_calls[0]
    assert sent["aspectRatio"] == "21:9"
    assert sent["resolution"] == "1080p"
    assert sent["duration"] == 10
    assert sent["fps"] == 25
    assert sent["seed"] == 42
    # Absent optionals must stay absent rather than being sent as null.
    assert "imagePath" not in sent and "audioPath" not in sent


@pytest.mark.anyio
async def test_list_models_collapses_identical_rows(backend):
    """Unlocked envelopes repeat one duration list across every pair; don't restate it."""
    text = await _call("ltx_list_models")
    rows = [line for line in text.splitlines() if line.startswith("- ")]
    assert len(rows) == 1, text
    assert "540p, 720p, 1080p" in rows[0]
    assert "24, 30 fps" in rows[0]


@pytest.mark.anyio
async def test_list_loras_filters_to_downloaded(backend):
    backend.state.loras = [
        {"downloaded": True, "lora": {"name": "Cinematic"}},
        {"downloaded": False, "lora": {"name": "Not here"}},
    ]
    assert "Cinematic" in await _call("ltx_list_loras")
    assert "Not here" not in await _call("ltx_list_loras")
    assert "Not here" in await _call("ltx_list_loras", downloaded_only=False)


@pytest.mark.anyio
async def test_cancel_reports_when_nothing_is_running(backend):
    assert "no generation" in (await _call("ltx_cancel_generation")).lower()


@pytest.mark.anyio
async def test_unreachable_backend_explains_how_to_start_one(monkeypatch):
    # Port 1 is reserved and never listening.
    monkeypatch.setenv("LTX_BACKEND_URL", "http://127.0.0.1:1")
    text = await _call("ltx_backend_status")
    assert "cannot reach" in text.lower()
    assert "ltx2_server.py" in text


@pytest.mark.anyio
async def test_token_mismatch_explains_the_electron_session_token(monkeypatch):
    state = FakeState(require_token="expected")
    with FakeBackend(state) as running:
        monkeypatch.setenv("LTX_BACKEND_URL", running.url)
        monkeypatch.setenv("LTX_AUTH_TOKEN", "wrong")
        text = await _call("ltx_generation_progress")
        assert "401" in text or "LTX_AUTH_TOKEN" in text


@pytest.mark.anyio
async def test_storyboard_image_adds_the_photos_then_queues_one_ingredients_still(backend):
    text = await _call(
        "ltx_storyboard_image",
        ingredient_image_paths=[r"C:\elise\face.png", r"C:\elise\profile.png"],
        shot="She waves from the balcony",
        ingredients_description="Elise: a woman with freckles.",
        style="Warm evening light",
    )
    assert "gen-1" in text
    assert backend.state.ingested == [r"C:\elise\face.png", r"C:\elise\profile.png"]
    route, body = backend.state.queued[0]
    assert route == "/api/generations/ic-lora-recipes/ingredients"
    assert body["inputs"]["images"] == [{"assetId": "asset-1"}, {"assetId": "asset-2"}]
    params = body["params"]
    assert params["output"] == "still"
    assert params["model"] == "ltx-2.5-fast"
    # Both Ingredients files are on disk: the backend needs to be told which one.
    assert params["variantId"] == "ltx-2.5__ingredients"
    assert params["prompt"] == (
        "Reference sheet: Elise: a woman with freckles. Generated video: She waves from the "
        "balcony Warm evening light The character's face is clearly visible."
    )


@pytest.mark.anyio
async def test_storyboard_image_leaves_out_the_face_when_the_shot_hides_it(backend):
    await _call(
        "ltx_storyboard_image",
        ingredient_image_paths=[r"C:\elise\face.png"],
        shot="She walks away down the pier",
        ingredients_description="Elise: a woman with freckles.",
        style="Grey dawn",
        show_face=False,
    )
    _, body = backend.state.queued[0]
    assert body["params"]["prompt"] == (
        "Reference sheet: Elise: a woman with freckles. Generated video: She walks away down "
        "the pier Grey dawn"
    )


@pytest.mark.anyio
async def test_storyboard_image_without_photos_is_text_to_image_in_the_film_frame(backend):
    await _call(
        "ltx_storyboard_image",
        ingredient_image_paths=[],
        shot="The lighthouse in the storm",
        ingredients_description="Elise: a woman with freckles.",
        style="Night, heavy rain",
        aspect_ratio="16:9",
        resolution="720p",
    )
    assert backend.state.ingested == []
    route, body = backend.state.queued[0]
    assert route == "/api/generations/text-to-image"
    # Shot and style only, and no provider: the app's setting picks the image model.
    assert body == {
        "contract_version": 1,
        "params": {"prompt": "The lighthouse in the storm Night, heavy rain", "width": 1280, "height": 720},
    }


_EXAMPLE = json.loads(
    (Path(__file__).parents[2] / "shared" / "fixtures" / "storyboard-manifest-example.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.anyio
async def test_storyboard_load_sends_the_doc_the_manifest_makes(backend, tmp_path):
    for ingredient in _EXAMPLE["manifest"]["ingredients"]:
        for photo in ingredient["photos"]:
            (tmp_path / photo).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / photo).write_bytes(b"png")
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(_EXAMPLE["manifest"]), encoding="utf-8")

    text = await _call("ltx_storyboard_load", manifest_path=str(manifest_path))

    assert backend.state.inbox == {"title": "Le Gardien du Phare", "doc": _EXAMPLE["doc"], "mode": "replace"}
    assert len(backend.state.ingested) == 2
    # 7 s is not a storyboard length: the nearest, the longer of two, and said so.
    assert "Shot 02: 7 s -> 8 s" in text


@pytest.mark.anyio
async def test_storyboard_load_brings_the_runs_already_made(backend, tmp_path):
    """Images, the approval, the clip and a running effect from the state file reach the app."""
    for ingredient in _EXAMPLE["manifest"]["ingredients"]:
        for photo in ingredient["photos"]:
            (tmp_path / photo).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / photo).write_bytes(b"png")
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(_EXAMPLE["manifest"]), encoding="utf-8")
    state_path = tmp_path / "ingredients.state.json"
    state_path.write_text(json.dumps(_EXAMPLE["state"]), encoding="utf-8")
    backend.state.generations["gen-retake-03"] = {"id": "gen-retake-03", "status": "running", "outputs": []}

    text = await _call("ltx_storyboard_load", manifest_path=str(manifest_path))

    assert backend.state.inbox == {"title": "Le Gardien du Phare", "doc": _EXAMPLE["doc_with_runs"], "mode": "replace"}
    # The approved image is the image's output: added once.
    assert backend.state.ingested[2:] == ["C:/outputs/02.png", "C:/outputs/03.png", "C:/outputs/03.mp4"]
    assert "2 images (1 approved), 1 clips, 1 effect runs" in text
    # The state file was brought up to date from the queue.
    retake = json.loads(state_path.read_text(encoding="utf-8"))["03"]["effects"][0]
    assert retake["status"] == "running"


@pytest.mark.anyio
async def test_storyboard_load_names_the_asset_a_run_made_not_a_copy(backend, tmp_path):
    """The app shows a generation's own output: adding the file again would make a copy."""
    manifest = {**_EXAMPLE["manifest"], "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    state_path = tmp_path / "ingredients.state.json"
    state_path.write_text(json.dumps({"02": {"image": {"generation_id": "gen-02"}}}), encoding="utf-8")
    backend.state.generations["gen-02"] = {
        "id": "gen-02",
        "status": "succeeded",
        "outputs": [{"id": "made-02", "path": "C:/assets/made-02.png"}],
    }

    await _call("ltx_storyboard_load", manifest_path=str(manifest_path))

    assert backend.state.inbox["doc"]["shots"][0]["still"] == {"generationId": "gen-02", "assetId": "made-02"}
    assert backend.state.ingested == []
    image = json.loads(state_path.read_text(encoding="utf-8"))["02"]["image"]
    assert (image["output"], image["asset_id"]) == ("C:/assets/made-02.png", "made-02")


@pytest.mark.anyio
async def test_storyboard_clip_starts_on_the_image_asset_at_the_shot_resolution(backend, tmp_path):
    """The approved image is the image run's own asset (no copy), and the shot's 1080p wins."""
    manifest = {**_EXAMPLE["manifest"], "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    image = {"generation_id": "gen-03", "output": "C:/assets/made-03.png", "asset_id": "made-03"}
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({"03": {"image": image, "approved_image": "C:/assets/made-03.png"}}), encoding="utf-8"
    )

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="03")

    assert "03: clip queued" in text
    assert backend.state.ingested == []
    route, body = backend.state.queued[0]
    assert route == "/api/generations/image-to-video"
    assert body["inputs"]["startFrame"] == {"assetId": "made-03"}
    assert body["params"]["resolution"] == "1080p"


@pytest.mark.anyio
async def test_storyboard_clip_from_the_ingredients_sends_their_photos_then_the_image(backend, tmp_path):
    """clip_from_ingredients makes an Ingredients clip: the photos, the image last, as a video."""
    for ingredient in _EXAMPLE["manifest"]["ingredients"]:
        for photo in ingredient["photos"]:
            (tmp_path / photo).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / photo).write_bytes(b"png")
    shots = [{**shot, "clip_from_ingredients": shot["id"] == "03"} for shot in _EXAMPLE["manifest"]["shots"]]
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps({**_EXAMPLE["manifest"], "shots": shots}), encoding="utf-8")
    image = {"generation_id": "gen-03", "output": "C:/assets/made-03.png", "asset_id": "made-03"}
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({"03": {"image": image, "approved_image": "C:/assets/made-03.png"}}), encoding="utf-8"
    )

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="03")

    assert "03: clip queued from the ingredients" in text
    route, body = backend.state.queued[0]
    assert route == "/api/generations/ic-lora-recipes/ingredients"
    panels = [image["assetId"] for image in body["inputs"]["images"]]
    assert len(panels) >= 2 and panels[-1] == "made-03"
    assert body["params"]["output"] == "video"
    assert body["params"]["duration"] == 5
    assert "He climbs down slowly." in body["params"]["prompt"]


@pytest.mark.anyio
async def test_storyboard_clip_runs_on_the_shot_model_or_the_film_model(backend, tmp_path):
    shots = [{**shot, "clip_model": "ltx-2.5-pro"} if shot["id"] == "03" else shot for shot in _EXAMPLE["manifest"]["shots"]]
    manifest = {
        **_EXAMPLE["manifest"],
        "clip_model": "ltx-2.3-fast",
        "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]],
        "shots": shots,
    }
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    image = lambda shot_id: {"generation_id": f"gen-{shot_id}", "output": f"C:/assets/{shot_id}.png", "asset_id": shot_id}
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({sid: {"image": image(sid), "approved_image": f"C:/assets/{sid}.png"} for sid in ("02", "03")}),
        encoding="utf-8",
    )

    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="02,03")

    models = [body["params"]["model"] for _route, body in backend.state.queued]
    assert models == ["ltx-2.3-fast", "ltx-2.5-pro"]


@pytest.mark.anyio
async def test_storyboard_2160p_makes_the_clip_at_2160p_and_the_image_at_1080p(backend, tmp_path):
    manifest = {
        **_EXAMPLE["manifest"],
        "resolution": "2160p",
        "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]],
    }
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    image = {"generation_id": "gen-02", "output": "C:/assets/02.png", "asset_id": "02"}
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({"02": {"image": image, "approved_image": "C:/assets/02.png"}}), encoding="utf-8"
    )

    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="02")
    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="images", shots="03", force=True)

    (_clip_route, clip), (_image_route, still) = backend.state.queued
    assert clip["params"]["resolution"] == "2160p"
    # Text-to-image at 1080p: 1920x1080 in 16:9.
    assert (still["params"]["width"], still["params"]["height"]) == (1920, 1088)


def test_storyboard_clip_from_the_ingredients_needs_the_fast_model(tmp_path):
    shots = [{**shot, "clip_from_ingredients": True, "clip_model": "ltx-2.5-pro"} for shot in _EXAMPLE["manifest"]["shots"]]
    with pytest.raises(project.ManifestError, match="only on ltx-2.5-fast"):
        project.parse_manifest({**_EXAMPLE["manifest"], "shots": shots}, tmp_path / "ingredients.json")


def test_storyboard_pro_clips_stop_at_1080p(tmp_path):
    """The app renders 1440p and 4K in windows, and only the Fast models do; Pro failed there in the queue."""
    manifest = {**_EXAMPLE["manifest"], "clip_model": "ltx-2.5-pro", "resolution": "2160p"}
    with pytest.raises(project.ManifestError, match="1080p at most"):
        project.parse_manifest(manifest, tmp_path / "ingredients.json")
    with pytest.raises(project.ManifestError, match="Fast model for 1088p"):
        project.parse_manifest({**manifest, "resolution": "1088p"}, tmp_path / "ingredients.json")
    shots = [{**shot, "clip_from_ingredients": False} for shot in _EXAMPLE["manifest"]["shots"]]
    shots[0] = {**shots[0], "resolution": "1080p"}
    manifest = {**manifest, "resolution": "1080p", "shots": shots}
    assert project.parse_manifest(manifest, tmp_path / "ingredients.json").clip_model == "ltx-2.5-pro"


@pytest.mark.anyio
async def test_storyboard_load_update_sends_the_runs_for_the_open_storyboard(backend, tmp_path):
    manifest = {**_EXAMPLE["manifest"], "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    text = await _call("ltx_storyboard_load", manifest_path=str(manifest_path), mode="update")

    assert backend.state.inbox["mode"] == "update"
    assert "adds them to its shots" in text


@pytest.mark.anyio
async def test_storyboard_load_leaves_out_failed_runs(backend, tmp_path):
    manifest = {**_EXAMPLE["manifest"], "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({"02": {"image": {"generation_id": "gen-failed"}}}), encoding="utf-8"
    )
    backend.state.generations["gen-failed"] = {"id": "gen-failed", "status": "failed", "outputs": []}

    await _call("ltx_storyboard_load", manifest_path=str(manifest_path))

    shot = backend.state.inbox["doc"]["shots"][0]
    assert (shot["still"], shot["approved"], shot["video"]) == (None, False, None)


@pytest.mark.anyio
async def test_storyboard_effect_sends_each_step_to_its_route(backend):
    await _call("ltx_storyboard_effect", video_path="clip.mp4", effect="extend-start", seconds=6, text="She walks in.")
    await _call("ltx_storyboard_effect", video_path="clip.mp4", effect="retake", seconds=3, start_seconds=1.5)
    await _call("ltx_storyboard_effect", video_path="clip.mp4", effect="camera-angle", azimuth="to the left", distance="closer")
    await _call("ltx_storyboard_effect", video_path="clip.mp4", effect="outpaint", room_left=0.25, room_right=0.0)
    await _call("ltx_storyboard_effect", video_path="clip.mp4", effect="upscale-4k", scene="A street")

    routes = [route for route, _ in backend.state.queued]
    assert routes == [
        "/api/generations/extend",
        "/api/generations/retake",
        "/api/generations/ic-lora-recipes/crossview-prompt",
        "/api/generations/ic-lora-recipes/outpainting",
        "/api/generations/ic-lora-recipes/refine-details",
    ]
    extend, retake, angle, widen, upscale = (body["params"] for _, body in backend.state.queued)
    assert (extend["mode"], extend["duration"], extend["prompt"]) == ("start", 6, "She walks in.")
    assert (retake["startTime"], retake["duration"]) == (1.5, 3)
    assert angle["prompt"] == "crossview. new camera angle: to the left, same height, closer."
    assert widen["outpaint"] == {"left": 0.25, "right": 0.0, "top": 0.0, "bottom": 0.0}
    assert upscale["resolution"] == "2160p"


@pytest.mark.anyio
async def test_outpaint_without_room_is_refused_before_anything_is_queued(backend):
    text = await _call(
        "ltx_storyboard_effect", video_path="clip.mp4", effect="outpaint", room_left=0.0, room_right=0.0
    )
    assert "room" in text.lower()
    assert backend.state.queued == [] and backend.state.ingested == []


@pytest.mark.anyio
async def test_take_views_takes_frames_along_the_turn_and_returns_their_paths(backend):
    text = await _call("ltx_storyboard_take_views", video_path="turn.mp4", views=3)
    assert backend.state.frames == [("asset-1", 1.67), ("asset-1", 3.33), ("asset-1", None)]
    assert "1.png" in text and "3.png" in text


@pytest.mark.anyio
async def test_queue_status_reports_outputs_and_errors(backend):
    backend.state.generations = {
        "ok": {"id": "ok", "feature": "image-to-video", "status": "succeeded",
               "outputs": [{"id": "a", "path": r"C:\out\clip.mp4"}]},
        "bad": {"id": "bad", "feature": "outpainting", "status": "failed",
                "error_code": "EXECUTOR_FAILED", "outputs": []},
    }
    text = await _call("ltx_queue_status", generation_ids=["ok", "bad"], response_format="json")
    rows = {row["generation_id"]: row for row in json.loads(text)}
    assert rows["ok"]["status"] == "succeeded"
    assert rows["ok"]["outputs"] == [r"C:\out\clip.mp4"]
    assert rows["bad"]["error"] == "EXECUTOR_FAILED"


def test_storyboard_1088p_is_a_clip_resolution_with_a_1080p_image(tmp_path):
    """1088p is the 4K first pass alone: the clip asks for 1088p, the image stays 1080p."""
    shots = [{**shot, "clip_from_ingredients": False} for shot in _EXAMPLE["manifest"]["shots"]]
    manifest = project.parse_manifest(
        {**_EXAMPLE["manifest"], "resolution": "1088p", "clip_model": "ltx-2.5-fast", "shots": shots},
        tmp_path / "ingredients.json",
    )
    shot = manifest.shots[0]
    assert project.shot_resolution(manifest, shot) == "1088p"
    assert project.shot_image_resolution(manifest, shot) == "1080p"


@pytest.mark.anyio
async def test_storyboard_load_brings_the_finished_clip_of_the_current_clip(backend, tmp_path):
    """The finishing step's file of a shot's clip goes to the app as its finished version, once."""
    for ingredient in _EXAMPLE["manifest"]["ingredients"]:
        for photo in ingredient["photos"]:
            (tmp_path / photo).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / photo).write_bytes(b"png")
    manifest = {**_EXAMPLE["manifest"], "shots": [{**shot, "effects": []} for shot in _EXAMPLE["manifest"]["shots"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    state = {key: {k: v for k, v in entry.items() if k != "effects"} for key, entry in _EXAMPLE["state"].items()}
    (tmp_path / "ingredients.state.json").write_text(json.dumps(state), encoding="utf-8")
    final = tmp_path / "03_3840x2176_24fps.mp4"
    final.write_bytes(b"mp4")
    finishing = {"03": {"status": "succeeded", "source": state["03"]["clip"]["output"], "output": str(final)}}
    (tmp_path / "ingredients.finish.json").write_text(json.dumps(finishing), encoding="utf-8")

    text = await _call("ltx_storyboard_load", manifest_path=str(manifest_path), mode="update")

    shots = {shot["id"]: shot for shot in backend.state.inbox["doc"]["shots"]}
    assert shots["02"]["finished"] is None
    assert shots["03"]["finished"]["fromAssetId"] == shots["03"]["video"]["assetId"]
    assert str(final) in backend.state.ingested and "1 finished clips" in text
    # Sent again: the file is not added a second time.
    count = backend.state.ingested.count(str(final))
    await _call("ltx_storyboard_load", manifest_path=str(manifest_path), mode="update")
    assert backend.state.ingested.count(str(final)) == count
    # Made from another clip than the current one: not sent.
    finishing["03"]["source"] = "C:/outputs/old.mp4"
    (tmp_path / "ingredients.finish.json").write_text(json.dumps(finishing), encoding="utf-8")
    await _call("ltx_storyboard_load", manifest_path=str(manifest_path), mode="update")
    assert {shot["id"]: shot for shot in backend.state.inbox["doc"]["shots"]}["03"]["finished"] is None
