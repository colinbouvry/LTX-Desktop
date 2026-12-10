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
