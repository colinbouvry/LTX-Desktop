"""Nano Banana 4K images: made from a shot's photos and words, or from its approved image."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ltx_desktop_mcp import nano_banana
from ltx_desktop_mcp import storyboard_project as project
from tests.test_tools import _EXAMPLE, _call, _reset_active_generation, backend  # noqa: F401 (fixtures)


@pytest.fixture
def gemini(monkeypatch):
    """Gemini and ffmpeg stand-ins: what was asked, and a PNG back."""
    asked: list[dict] = []

    async def generate(references, prompt, aspect_ratio):
        asked.append({"references": [Path(p) for p in references], "prompt": prompt, "aspect_ratio": aspect_ratio})
        return b"png"

    monkeypatch.setattr(nano_banana, "generate", generate)
    monkeypatch.setattr(nano_banana, "fit", lambda raw, dest, aspect: Path(shutil.copyfile(raw, dest)))
    return asked


def _film(tmp_path: Path, **extra) -> Path:
    for ingredient in _EXAMPLE["manifest"]["ingredients"]:
        for photo in ingredient["photos"]:
            (tmp_path / photo).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / photo).write_bytes(b"png")
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps({**_EXAMPLE["manifest"], **extra}), encoding="utf-8")
    return manifest_path


def test_the_key_comes_from_the_environment_then_claude_desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert nano_banana.api_key() == "from-env"
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    with pytest.raises(nano_banana.NanoBananaError, match="No Gemini key"):
        nano_banana.api_key()
    config = tmp_path / "Claude" / "claude_desktop_config.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"mcpServers": {"nano-banana": {"env": {"GEMINI_API_KEY": "from-claude"}}}}))
    assert nano_banana.api_key() == "from-claude"


@pytest.mark.anyio
async def test_images_with_nano_banana_are_made_from_the_photos_and_recorded(backend, gemini, tmp_path):
    manifest_path = _film(tmp_path, image_engine="nano-banana-4k")

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="images", shots="03")

    assert "03: image made by Nano Banana 4K" in text
    assert backend.state.queued == []
    image = json.loads((tmp_path / "ingredients.state.json").read_text(encoding="utf-8"))["03"]["image"]
    assert image["engine"] == "nano-banana-4k" and image["generation_id"] is None
    assert Path(image["output"]).parent == tmp_path / "ingredients.images"
    assert image["asset_id"] and image["output"] in backend.state.ingested
    assert gemini[0]["references"] and all(ref.parent.parent == tmp_path / "ingredients" for ref in gemini[0]["references"])
    assert "keep their faces and clothes exactly" in gemini[0]["prompt"]
    # Done is done, unless forced.
    again = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="images", shots="03")
    assert "already done" in again and len(gemini) == 1


@pytest.mark.anyio
async def test_the_approved_image_in_4k_starts_the_clip_while_it_stays_approved(backend, gemini, tmp_path):
    manifest_path = _film(tmp_path)
    approved = tmp_path / "made-03.png"
    approved.write_bytes(b"png")
    image = {"generation_id": "gen-03", "output": str(approved), "asset_id": "made-03"}
    state_file = tmp_path / "ingredients.state.json"
    state_file.write_text(json.dumps({"03": {"image": image, "approved_image": str(approved)}}), encoding="utf-8")

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="image4k", shots="03")

    assert "03: 4K image made" in text
    asked = gemini[0]
    assert asked["references"][0] == approved and "keep EXACTLY its framing" in asked["prompt"]
    four_k = json.loads(state_file.read_text(encoding="utf-8"))["03"]["image_4k"]
    assert four_k["from"] == str(approved)

    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="03")
    _route, body = backend.state.queued[-1]
    assert body["inputs"]["startFrame"]["assetId"] == four_k["asset_id"]

    # Another image approved: the clip starts from it again, not from the old 4K one.
    state = json.loads(state_file.read_text(encoding="utf-8"))
    other = tmp_path / "other-03.png"
    other.write_bytes(b"png")
    state["03"]["approved_image"] = str(other)
    state_file.write_text(json.dumps(state), encoding="utf-8")
    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="03", force=True)
    _route, body = backend.state.queued[-1]
    assert body["inputs"]["startFrame"]["assetId"] != four_k["asset_id"]


def test_a_nano_banana_image_reaches_the_app_without_a_generation(tmp_path):
    manifest = project.parse_manifest(
        {**_EXAMPLE["manifest"], "image_engine": "nano-banana-4k"}, tmp_path / "ingredients.json"
    )
    shot = manifest.shots[0]
    assert project.shot_image_engine(manifest, shot) == "nano-banana-4k"
    entry = {"image": {"engine": "nano-banana-4k", "generation_id": None, "output": "C:/x/03_4k.png", "asset_id": "a"}}
    runs = project.shot_runs(shot, entry, {"C:/x/03_4k.png": "a"})
    assert runs["still"] == {"generationId": None, "assetId": "a"}


@pytest.mark.anyio
async def test_face_to_camera_remakes_the_image_with_the_face_turned_to_the_camera(backend, gemini, tmp_path):
    manifest_path = _film(tmp_path)
    approved = tmp_path / "made-03.png"
    approved.write_bytes(b"png")
    state_file = tmp_path / "ingredients.state.json"
    image = {"generation_id": "gen-03", "output": str(approved), "asset_id": "made-03"}
    state_file.write_text(json.dumps({"03": {"image": image, "approved_image": str(approved)}}), encoding="utf-8")
    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="image4k", shots="03")
    plain = json.loads(state_file.read_text(encoding="utf-8"))["03"]["image_4k"]
    assert plain["variant"] == "plain"

    # The option turned on: the plain 4K image no longer starts the clip, and image4k makes the new one.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shots"] = [{**shot, "face_to_camera": shot["id"] == "03"} for shot in manifest["shots"]]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    collected = await _call("ltx_storyboard_collect", manifest_path=str(manifest_path))
    assert "made before face_to_camera or match_face changed" in collected
    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="clips", shots="03")
    _route, body = backend.state.queued[-1]
    assert body["inputs"]["startFrame"]["assetId"] != plain["asset_id"]

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="image4k", shots="03")

    assert "4K image made (face turned to the camera)" in text
    asked = gemini[-1]
    assert asked["references"][0] == approved and len(asked["references"]) > 1
    assert "three-quarters toward the camera" in asked["prompt"] and "must match them exactly" in asked["prompt"]
    assert "keep EXACTLY its framing" not in asked["prompt"]
    face = json.loads(state_file.read_text(encoding="utf-8"))["03"]["image_4k"]
    assert face["variant"] == "face_to_camera" and Path(face["output"]).name.startswith("03_4k_face_from_")
    again = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="image4k", shots="03")
    assert "already done" in again


def test_face_to_camera_must_be_true_or_false(tmp_path):
    shots = [{**_EXAMPLE["manifest"]["shots"][0], "face_to_camera": "yes"}]
    with pytest.raises(project.ManifestError, match="face_to_camera"):
        project.parse_manifest({**_EXAMPLE["manifest"], "shots": shots}, tmp_path / "ingredients.json")


@pytest.mark.anyio
async def test_match_face_gives_the_person_the_photos_face_and_keeps_the_rest(backend, gemini, tmp_path):
    shots = [{**shot, "match_face": shot["id"] == "03"} for shot in _EXAMPLE["manifest"]["shots"]]
    manifest_path = _film(tmp_path, shots=shots)
    approved = tmp_path / "made-03.png"
    approved.write_bytes(b"png")
    state_file = tmp_path / "ingredients.state.json"
    image = {"generation_id": "gen-03", "output": str(approved), "asset_id": "made-03"}
    # A 4K image made before, with no variant recorded: plain, so out of date now.
    old = {"from": str(approved), "output": str(tmp_path / "old.png"), "asset_id": "old-4k"}
    state_file.write_text(
        json.dumps({"03": {"image": image, "approved_image": str(approved), "image_4k": old}}), encoding="utf-8"
    )

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="image4k", shots="03")

    assert "4K image made (face matched to the photos)" in text
    asked = gemini[-1]
    assert asked["references"][0] == approved and len(asked["references"]) > 1
    assert "face of the man in the next images" in asked["prompt"] and "expression and gaze" in asked["prompt"]
    assert "three-quarters toward the camera" not in asked["prompt"]
    assert "do not add or remove any object" in asked["prompt"] and "Scene:" not in asked["prompt"]
    made = json.loads(state_file.read_text(encoding="utf-8"))["03"]["image_4k"]
    assert made["variant"] == "match_face" and Path(made["output"]).name.startswith("03_4k_match_from_")
    collected = await _call("ltx_storyboard_collect", manifest_path=str(manifest_path))
    assert "(face matched to the photos)" in collected


def test_match_face_needs_photos_of_the_face(tmp_path):
    base = _EXAMPLE["manifest"]["shots"][0]
    with pytest.raises(project.ManifestError, match="match_face' must be true or false"):
        project.parse_manifest(
            {**_EXAMPLE["manifest"], "shots": [{**base, "match_face": 1}]}, tmp_path / "ingredients.json"
        )
    with pytest.raises(project.ManifestError, match="needs an ingredient with photos"):
        project.parse_manifest(
            {**_EXAMPLE["manifest"], "shots": [{**base, "ingredients": ["cave"], "match_face": True}]},
            tmp_path / "ingredients.json",
        )
    shot = project.parse_manifest(
        {**_EXAMPLE["manifest"], "shots": [{**base, "match_face": True, "face_to_camera": True}]},
        tmp_path / "ingredients.json",
    ).shots[0]
    # Turning the face to the camera already matches it to the photos.
    assert project.image_4k_variant(shot) == "face_to_camera"


def test_the_storyboard_shows_the_current_4k_image_of_the_approved_one(tmp_path):
    manifest = project.parse_manifest(_EXAMPLE["manifest"], tmp_path / "ingredients.json")
    shot = manifest.shots[0]
    image = {"generation_id": "gen", "status": "succeeded", "output": "C:/x/a.png", "asset_id": "a"}
    four_k = {"from": "C:/x/a.png", "output": "C:/x/a_4k.png", "asset_id": "a4k", "variant": "plain"}
    entry = {"image": image, "approved_image": "C:/x/a.png", "image_4k": four_k}
    state = {shot.id: entry}
    assert "C:/x/a_4k.png" in project.run_paths(manifest, state)
    assets = project.run_output_assets(state)
    assert project.shot_runs(shot, entry, assets)["still"] == {"generationId": None, "assetId": "a4k"}
    # Made with another face option than the shot asks for now: the approved image again.
    entry["image_4k"] = {**four_k, "variant": "match_face"}
    assert project.shot_runs(shot, entry, assets)["still"]["assetId"] == "a"
