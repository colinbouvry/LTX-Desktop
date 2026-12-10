"""4K shot images from Nano Banana (Gemini's image model), outside LTX Desktop.

Two uses, both sending reference images and a prompt to the Gemini API:

- remaster: the shot's approved image again at 4K, same framing and light, with photographic
  detail (the face photos of its ingredients keep the face). The clip then starts from it.
- direct: the shot's image from its ingredients' photos and its words, at 4K.

The key is GEMINI_API_KEY, else the one Claude Desktop gives its "nano-banana" server
(%APPDATA%/Claude/claude_desktop_config.json). It is never written anywhere else or shown.
Each 4K image costs about 0.24 USD (Gemini 3 Pro Image) and takes 30 to 60 s.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from . import storyboard_project as project

DEFAULT_MODEL = "gemini-3-pro-image-preview"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"
# The model keeps up to five people; more references than this blur the faces.
MAX_FACE_PHOTOS = 3
MAX_REFERENCES = 10
# The 16:9 4K canvas of a 2160p clip (its two passes sit on a 64 px grid).
CLIP_CANVAS_16_9 = (3840, 2176)
TIMEOUT_SECONDS = 600


class NanoBananaError(Exception):
    """No key, or the API refused or sent no image."""


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    config = Path(os.environ.get("APPDATA", ""), "Claude", "claude_desktop_config.json")
    try:
        servers = json.loads(config.read_text(encoding="utf-8")).get("mcpServers") or {}
        key = str(((servers.get("nano-banana") or {}).get("env") or {}).get("GEMINI_API_KEY") or "").strip()
    except (OSError, ValueError):
        key = ""
    if not key:
        raise NanoBananaError(
            "No Gemini key: set GEMINI_API_KEY, or give Claude Desktop's nano-banana server one."
        )
    return key


def model_name() -> str:
    return os.environ.get("LTX_NANO_BANANA_MODEL", "").strip() or DEFAULT_MODEL


def images_dir(manifest_path: Path) -> Path:
    """Where the 4K images of a film go: <name>.images/ next to its manifest."""
    return manifest_path.with_name(f"{manifest_path.stem}.images")


def _who(manifest: project.Manifest, shot: project.Shot) -> str:
    return " ".join(
        f"{item.name or item.id}: {item.description}".strip()
        for item in project.shot_ingredients(manifest, shot)
    )


def face_photos(manifest: project.Manifest, shot: project.Shot) -> list[Path]:
    """The ingredients' face photos (named with "visage" or "face"), else their first photos."""
    photos = project.shot_photos(manifest, shot)
    faces = [photo for photo in photos if any(word in photo.name.lower() for word in ("visage", "face"))]
    return (faces or photos)[:MAX_FACE_PHOTOS]


def remaster_prompt(manifest: project.Manifest, shot: project.Shot) -> str:
    variant = project.image_4k_variant(shot)
    if variant == "face_to_camera":
        return face_to_camera_prompt(manifest, shot)
    if variant == "match_face":
        return match_face_prompt(manifest, shot)
    scene = " ".join(part for part in (shot.description, shot.image_details) if part)
    return (
        "Remake the FIRST image as the same photograph at 4K resolution. It is a frame of a film: "
        "keep EXACTLY its framing and crop, camera angle, poses, gaze directions, expressions, "
        "lighting, colours and shadows. Do not brighten it, do not change its colours, do not "
        "widen the shot, do not add or remove any object or person. "
        + (f"The next images are reference photos of the people in it: keep their faces. {_who(manifest, shot)} " if project.shot_photos(manifest, shot) else "")
        + f"Scene: {scene} "
        "Only add real photographic detail: natural skin texture with pores and fine wrinkles, "
        "individual hairs, fabric fibres, sharp drops and edges, subtle 35mm film grain, as shot "
        "on ARRI Alexa 65. No text, no watermark, no border."
    )


def face_to_camera_prompt(manifest: project.Manifest, shot: project.Shot) -> str:
    """The remake with one change: the face turned toward the camera, the rest kept."""
    scene = " ".join(part for part in (shot.description, shot.image_details) if part)
    faces = (
        "The next images are reference photos of this person: the face must match them exactly "
        f"(face shape, nose, eyes, hair, beard). {_who(manifest, shot)} "
        if project.shot_photos(manifest, shot)
        else ""
    )
    return (
        "Remake the FIRST image as the same 4K film frame, with one change: the main person has "
        "lifted their head and turned it three-quarters toward the camera, so their whole face is "
        "clearly visible and lit by the light already in the scene, the eyes looking just past the "
        "lens. Keep everything else exactly: the camera angle, framing and crop, the body's pose "
        "and hands, everything they hold, their clothes, every object and its place, and the "
        "lighting, colours and shadows. Do not brighten it, do not widen the shot. "
        f"{faces}Scene: {scene} "
        "Real photographic detail: natural skin texture with pores and fine wrinkles, individual "
        "hairs, fabric fibres, subtle 35mm film grain, as shot on ARRI Alexa 65. No text, no "
        "watermark, no border."
    )


def match_face_prompt(manifest: project.Manifest, shot: project.Shot) -> str:
    """The remake with the face of the reference photos on the person, all the rest kept.

    No scene text: told what the shot should hold, the model adds what the image lacks and
    reframes it (a radio and lantern added, a close-up widened, on shots 16 and 18).
    """
    return (
        "Remake the FIRST image as the same 4K film frame, with one change: the main person must "
        "have the face of the man in the next images, the reference photos. Match them exactly: "
        "the face shape, nose, eyes and their colour, eyebrows, hair, beard length and colour, and "
        f"age. {_who(manifest, shot)} Keep everything else of the FIRST image exactly: the head's "
        "angle and position, the expression and gaze, the body's pose and hands, everything they "
        "hold, their clothes, the camera angle, framing and crop, every object and its place, and "
        "the light falling on the face, the colours and shadows. Do not brighten it, do not widen "
        "the shot, do not add or remove any object. "
        "Real photographic detail: natural skin texture with pores and fine wrinkles, individual "
        "hairs, fabric fibres, subtle 35mm film grain, as shot on ARRI Alexa 65. No text, no "
        "watermark, no border."
    )


def direct_prompt(manifest: project.Manifest, shot: project.Shot) -> str:
    scene = " ".join(part for part in (shot.description, shot.image_details) if part)
    face = " The faces are clearly visible." if shot.show_face else ""
    people = (
        f"The reference photos show who is in it, keep their faces and clothes exactly: {_who(manifest, shot)} "
        if project.shot_photos(manifest, shot)
        else ""
    )
    negative = f" Avoid: {shot.negative_prompt}." if shot.negative_prompt else ""
    return (
        f"A single frame of a film, {manifest.aspect_ratio}, full frame, 4K photograph. {people}"
        f"Shot: {scene}{face} Style: {manifest.style} "
        "Natural skin texture with pores and fine wrinkles, individual hairs, fabric fibres, real "
        "photographic detail, subtle 35mm film grain, as shot on ARRI Alexa 65. One continuous "
        f"image: no panels, no split screen, no text, no watermark, no border, no black bars.{negative}"
    )


def _part(path: Path) -> dict[str, Any]:
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(path.read_bytes()).decode()}}


async def generate(references: list[Path], prompt: str, aspect_ratio: str) -> bytes:
    """One 4K image from the references (in order) and the prompt; the PNG bytes."""
    body = {
        "contents": [{"parts": [*[_part(path) for path in references[:MAX_REFERENCES]], {"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio, "imageSize": "4K"},
        },
    }
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as http:
        response = await http.post(
            f"{API_BASE}/models/{model_name()}:generateContent",
            headers={"x-goog-api-key": api_key()},
            json=body,
        )
    if response.status_code != 200:
        raise NanoBananaError(f"Gemini refused ({response.status_code}): {response.text[:300]}")
    try:
        candidate = response.json()["candidates"][0]
        parts = candidate["content"]["parts"]
    except (KeyError, IndexError, ValueError) as exc:
        raise NanoBananaError(f"Gemini sent no image ({response.text[:300]})") from exc
    for part in parts:
        data = part.get("inlineData") or part.get("inline_data")
        if data:
            return base64.b64decode(data["data"])
    reason = candidate.get("finishReason") or "no image part"
    raise NanoBananaError(f"Gemini sent no image ({reason}).")


def fit(raw: Path, dest: Path, aspect_ratio: str) -> Path:
    """The image on the 4K clip canvas (16:9: 3840x2176, centre crop); others are kept as made."""
    if aspect_ratio != "16:9":
        shutil.copyfile(raw, dest)
        return dest
    width, height = CLIP_CANVAS_16_9
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise NanoBananaError("ffmpeg is not on the PATH: it fits the 4K image to the clip.")
    scale = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
    subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw), "-vf", scale, str(dest)],
        check=True,
    )
    return dest


async def make_image(
    manifest: project.Manifest, shot: project.Shot, *, approved: Path | None
) -> Path:
    """The shot's 4K image in <name>.images/: a remaster of ``approved``, or made from scratch."""
    folder = images_dir(manifest.path)
    folder.mkdir(parents=True, exist_ok=True)
    if approved is not None:
        references = [approved, *face_photos(manifest, shot)]
        prompt = remaster_prompt(manifest, shot)
        suffix = {"face_to_camera": "_face", "match_face": "_match"}.get(project.image_4k_variant(shot), "")
        name = f"{shot.id}_4k{suffix}_from_{approved.stem[:8]}"
    else:
        references = list(project.shot_photos(manifest, shot))
        prompt = direct_prompt(manifest, shot)
        made = [path for path in folder.glob(f"{shot.id}_4k_*.png") if not path.stem.endswith("_raw")]
        name = f"{shot.id}_4k_{len(made) + 1:02d}"
    png = await generate(references, prompt, manifest.aspect_ratio)
    raw = folder / f"{name}_raw.png"
    raw.write_bytes(png)
    return fit(raw, folder / f"{name}.png", manifest.aspect_ratio)
