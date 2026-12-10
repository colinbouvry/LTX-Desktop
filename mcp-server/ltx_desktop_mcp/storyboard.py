"""Request bodies of the Storyboard tools, the same ones the app's Storyboard screen sends.

Kept in step with frontend/ltx-io/screens/Storyboard/storyboardRequests.ts and
storyboardModel.ts: the prompts, the still settings and the effect routes are the ones
tested there on the GPU. Pure, so the tests check them without a backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from .models import StoryboardLora

# The only model with the Ingredients IC-LoRA; the effects run on it too.
STORYBOARD_MODEL = "ltx-2.5-fast"
DEFAULT_IMAGE_STRENGTH = 1.35
TURNAROUND_SECONDS = 5
MAX_INGREDIENT_IMAGES = 10
MAX_IMAGE_LORAS = 3
MAX_CLIP_LORAS = 4

Effect = Literal[
    "extend-end",
    "extend-start",
    "retake",
    "camera-angle",
    "outpaint",
    "clean-plate",
    "water-simulation",
    "day-to-night",
    "colorization",
    "restore",
    "deblur",
    "decompression",
    "refine-details",
    "upscale-4k",
]

EXTEND_SECONDS = (2, 20)
RETAKE_SECONDS = (2, 10)

_STILL_NEGATIVE = (
    "split screen grid, reference sheet panels visible, blurry, motion blur, distorted face"
)
_TURNAROUND_NEGATIVE = (
    "camera movement, zoom, cut, extra people, distorted face, morphing, blurry"
)
_DEFAULT_CHARACTER = "The main character, as shown in the reference images."

# The IC-LoRA recipe of each effect. Extend and Retake run on the base model instead.
EFFECT_RECIPE_ID: dict[str, str] = {
    "camera-angle": "crossview-prompt",
    "outpaint": "outpainting",
    "clean-plate": "clean-plate",
    "water-simulation": "water-simulation",
    "day-to-night": "day-to-night",
    "colorization": "colorization",
    "restore": "restore",
    "deblur": "deblur",
    "decompression": "decompression",
    "refine-details": "refine-details",
    "upscale-4k": "refine-details",
}

# What each effect is told on top of the scene.
_EFFECT_SUFFIX: dict[str, str] = {
    "upscale-4k": "Sharp photographic detail, crisp faces and clothing texture, natural grain, 4K.",
    "refine-details": "Sharp photographic detail, crisp faces and clothing texture, natural grain.",
    "restore": "Clean, restored footage with natural color and detail.",
    "deblur": "Sharp, in-focus footage.",
    "decompression": "Clean footage without compression artifacts.",
    "colorization": "Natural, realistic color.",
    "day-to-night": (
        "At night, cool moonlight and warm practical lights. Only the lighting changes from "
        "day to night; identical composition, framing, camera movement and motion."
    ),
    "clean-plate": "The same scene with no people and no vehicles anywhere in the frame.",
}
_WATER_DEFAULT = "Light rain falls, with puddles forming and small splashes on the ground."


def _join(*parts: str | None) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


def _clamp(value: float, bounds: tuple[int, int]) -> float:
    return min(bounds[1], max(bounds[0], value))


def variant_id_for(catalog_id: str, variant_ids: Sequence[str]) -> str | None:
    """The catalog file to run with the storyboard model, as the app's icLoraVariantId.

    The backend needs the id once one of several files is downloaded; an entry with a single
    file (outpainting, crossview) takes none.
    """
    family = STORYBOARD_MODEL.removesuffix("-fast")
    wanted = f"{family}__{catalog_id}"
    return wanted if len(variant_ids) > 1 and wanted in variant_ids else None


def lora_choice(lora: StoryboardLora) -> dict[str, Any]:
    """The backend's LoraChoice of a shot LoRA (the app's loraChoice)."""
    key = "catalogId" if lora.source == "catalog" else "customLoraId"
    return {key: lora.id, "scale": lora.scale}


def lora_triggers(loras: Sequence[StoryboardLora], prompt: str) -> str:
    """The LoRAs' trigger words the prompt does not already hold (the app's loraTriggers)."""
    lower = prompt.lower()
    return _join(*(lora.trigger for lora in loras if lora.trigger.strip().lower() not in lower))


def image_loras(loras: Sequence[StoryboardLora]) -> list[StoryboardLora]:
    """The LoRAs that also shape the shot's image (the app's imageLoras)."""
    return [lora for lora in loras if lora.on_image][:MAX_IMAGE_LORAS]


def still_prompt(
    ingredients: str,
    shot: str,
    style: str = "",
    show_face: bool = True,
    loras: Sequence[StoryboardLora] = (),
) -> str:
    """The Ingredients prompt of a shot's image, in the recipe's two-part format.

    show_face=False leaves out the face sentence, for a shot seen from behind.
    """
    character = ingredients.strip() or _DEFAULT_CHARACTER
    base = _join(shot, style)
    scene = _join(base, lora_triggers(image_loras(loras), base))
    face = " The character's face is clearly visible." if show_face else ""
    return f"Reference sheet: {character} Generated video: {scene}{face}"


_RESOLUTION_SHORT_SIDE = {"540p": 540, "720p": 720, "1080p": 1080}
IMAGE_MIN_SIDE = 256
IMAGE_MAX_SIDE = 2048
IMAGE_SIDE_GRID = 16


def _grid(value: float) -> int:
    snapped = round(value / IMAGE_SIDE_GRID) * IMAGE_SIDE_GRID
    return int(min(IMAGE_MAX_SIDE, max(IMAGE_MIN_SIDE, snapped)))


def text_image_size(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    """Width and height of a text-to-image still in the film's frame (16:9 at 720p: 1280x720).

    The resolution sets the short side; a side past the backend's limit scales both down.
    """
    ratio_w, ratio_h = (int(part) for part in aspect_ratio.split(":"))
    short = _RESOLUTION_SHORT_SIDE[resolution]
    width, height = (short * ratio_w / ratio_h, short) if ratio_w >= ratio_h else (short, short * ratio_h / ratio_w)
    shrink = min(1.0, IMAGE_MAX_SIDE / max(width, height))
    return _grid(width * shrink), _grid(height * shrink)


def text_image_body(
    *, shot: str, style: str, aspect_ratio: str, resolution: str, seed: int | None
) -> dict[str, Any]:
    """The image of a shot with no ingredient photos: plain text-to-image, shot and style only.

    No provider: the app's setting picks the image model.
    """
    width, height = text_image_size(aspect_ratio, resolution)
    params: dict[str, Any] = {"prompt": _join(shot, style), "width": width, "height": height}
    if seed is not None:
        params["seed"] = seed
    return {"contract_version": 1, "params": params}


def still_body(
    image_asset_ids: list[str],
    *,
    ingredients: str,
    shot: str,
    style: str,
    aspect_ratio: str,
    resolution: str,
    strength: float,
    seed: int | None,
    negative_prompt: str | None,
    show_face: bool = True,
    loras: Sequence[StoryboardLora] = (),
) -> dict[str, Any]:
    """One image of a shot, with the ingredients' photos: a short silent run, one frame kept."""
    params: dict[str, Any] = {
        "prompt": still_prompt(ingredients, shot, style, show_face, loras),
        "negativePrompt": ", ".join(p for p in (_STILL_NEGATIVE, (negative_prompt or "").strip()) if p),
        "model": STORYBOARD_MODEL,
        "aspectRatio": aspect_ratio,
        "resolution": resolution,
        # The backend stores a still as its own short run whatever this says.
        "duration": 3,
        "fps": 24,
        "audioMode": "off",
        "scale": strength,
        "lipSyncModel": "fast",
        "output": "still",
        "extraLoras": [lora_choice(lora) for lora in image_loras(loras)],
        "promptProvenance": "typed",
    }
    if seed is not None:
        params["seed"] = seed
    return {
        "contract_version": 1,
        "inputs": {"images": [{"assetId": asset_id} for asset_id in image_asset_ids]},
        "params": params,
    }


def turnaround_prompt(subject: str) -> str:
    """Turns the subject from facing the camera to its profile, spread over the whole clip.

    Asked for plainly ("slowly turn"), the model reaches the profile in under two seconds
    and the later views are all profiles. Pacing the turn over the shot spreads the angles.
    """
    who = subject.strip().rstrip(". ") or "The subject"
    return (
        f"{who}. They turn their head and shoulders very slowly and steadily, and the turn "
        "lasts the whole shot: at the start they face the camera, halfway through they are at "
        "a three-quarter view, and only at the very end do they reach a full side profile. "
        "The camera does not move. Same face, same clothes, neutral expression. The background "
        "and the lighting stay the same."
    )


def turnaround_times(views: int, duration_seconds: float = TURNAROUND_SECONDS) -> list[float | None]:
    """Where the views are taken: evenly after the start (the photo itself), the last on the final frame."""
    count = max(1, int(views))
    return [
        None if index == count - 1 else round((index + 1) * duration_seconds / count, 2)
        for index in range(count)
    ]


def image_to_video_body(
    start_asset_id: str,
    *,
    prompt: str,
    end_asset_id: str | None,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    fps: int,
    camera_motion: str,
    model: str,
    seed: int | None,
    negative_prompt: str,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "prompt": prompt,
        "negativePrompt": negative_prompt,
        "model": model,
        "aspectRatio": aspect_ratio,
        "resolution": resolution,
        "duration": duration,
        "fps": fps,
        "cameraMotion": camera_motion,
        "promptProvenance": "typed",
        "passShape": "auto",
    }
    if seed is not None:
        params["seed"] = seed
    return {
        "contract_version": 1,
        "inputs": {
            "startFrame": {"assetId": start_asset_id},
            "endFrame": {"assetId": end_asset_id} if end_asset_id else None,
        },
        "params": params,
    }


def clip_request(
    start_asset_id: str,
    *,
    action: str,
    style: str,
    loras: Sequence[StoryboardLora] = (),
    voice_asset_id: str | None = None,
    end_asset_id: str | None = None,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    fps: int,
    camera_motion: str,
    model: str,
    seed: int | None,
    negative_prompt: str,
) -> tuple[str, dict[str, Any]]:
    """The route and body of a shot's clip, as the app's toClipRequest.

    A voice makes an audio-to-video clip (its length is the voice's; no LoRA, no end image).
    LoRAs make a multi-LoRA clip. Otherwise it is a plain image-to-video clip.
    """
    base = _join(action, style)
    prompt = _join(base, lora_triggers(loras, base))
    body = image_to_video_body(
        start_asset_id,
        prompt=prompt,
        end_asset_id=end_asset_id,
        duration=duration,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        fps=fps,
        camera_motion=camera_motion,
        model=model,
        seed=seed,
        negative_prompt=negative_prompt,
    )
    if voice_asset_id is not None:
        params = {key: value for key, value in body["params"].items() if key != "duration"}
        return "/api/generations/audio-to-video", {
            "contract_version": 1,
            "inputs": {"audio": {"assetId": voice_asset_id}, "startFrame": {"assetId": start_asset_id}},
            "params": params,
        }
    if loras:
        body["params"]["loras"] = [lora_choice(lora) for lora in loras[:MAX_CLIP_LORAS]]
        return "/api/generations/multi-lora", body
    return "/api/generations/image-to-video", body


def turnaround_body(image_asset_id: str, *, subject: str, resolution: str) -> dict[str, Any]:
    """The clip the views are taken from. It keeps the photo's shape, so the views match it."""
    return image_to_video_body(
        image_asset_id,
        prompt=turnaround_prompt(subject),
        end_asset_id=None,
        duration=TURNAROUND_SECONDS,
        resolution=resolution,
        aspect_ratio="auto",
        fps=24,
        camera_motion="static",
        model=STORYBOARD_MODEL,
        seed=None,
        negative_prompt=_TURNAROUND_NEGATIVE,
    )


def effect_request(
    effect: str,
    video_asset_id: str,
    *,
    scene: str = "",
    style: str = "",
    text: str = "",
    seconds: float | None = None,
    start_seconds: float = 0.0,
    angle: tuple[str, str, str] = ("to the right", "same height", "same distance"),
    room: dict[str, float] | None = None,
    resolution: str = "720p",
    negative_prompt: str = "",
) -> tuple[str, dict[str, Any]]:
    """The route and body of one effect on a clip: ``("/api/generations/...", body)``."""
    inputs = {"video": {"assetId": video_asset_id}}
    text = text.strip()
    if effect in ("extend-end", "extend-start"):
        return "/api/generations/extend", {
            "contract_version": 1,
            "inputs": inputs,
            "params": {
                "prompt": _join(text or scene, style),
                "negativePrompt": negative_prompt,
                "model": STORYBOARD_MODEL,
                "duration": _clamp(seconds if seconds is not None else 4, EXTEND_SECONDS),
                "mode": "end" if effect == "extend-end" else "start",
                "contextMode": "long",
                "promptProvenance": "typed",
            },
        }
    if effect == "retake":
        return "/api/generations/retake", {
            "contract_version": 1,
            "inputs": inputs,
            "params": {
                "prompt": _join(text or scene, style),
                "negativePrompt": negative_prompt,
                "model": STORYBOARD_MODEL,
                "startTime": max(0.0, start_seconds),
                "duration": _clamp(seconds if seconds is not None else 2, RETAKE_SECONDS),
                "mode": "replace_audio_and_video",
                "contextMode": "long",
                "promptProvenance": "typed",
            },
        }
    recipe_id = EFFECT_RECIPE_ID.get(effect)
    if recipe_id is None:
        raise ValueError(f"Unknown effect: {effect}")
    params: dict[str, Any] = {
        "negativePrompt": negative_prompt,
        "model": STORYBOARD_MODEL,
        "resolution": "2160p" if effect == "upscale-4k" else resolution,
        "promptProvenance": "typed",
    }
    if effect == "camera-angle":
        azimuth, elevation, distance = angle
        # The adapter knows only this phrase: an automatic rewrite would break it.
        params["prompt"] = f"crossview. new camera angle: {azimuth}, {elevation}, {distance}."
        params["promptProvenance"] = "enhanced"
    elif effect == "outpaint":
        # Empty is fine: the model continues the scene into the new room.
        params["prompt"] = _join(text, style) if text else ""
        params["outpaint"] = room or {"left": 0.15, "right": 0.15, "top": 0.0, "bottom": 0.0}
    elif effect == "water-simulation":
        params["prompt"] = _join(text or _WATER_DEFAULT, style)
    else:
        params["prompt"] = _join(scene, style, _EFFECT_SUFFIX[effect], text)
    return f"/api/generations/ic-lora-recipes/{recipe_id}", {
        "contract_version": 1,
        "inputs": inputs,
        "params": params,
    }
