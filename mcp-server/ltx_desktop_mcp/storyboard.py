"""Request bodies of the Storyboard tools, the same ones the app's Storyboard screen sends.

Kept in step with frontend/ltx-io/screens/Storyboard/storyboardRequests.ts and
storyboardModel.ts: the prompts, the still settings and the effect routes are the ones
tested there on the GPU. Pure, so the tests check them without a backend.
"""

from __future__ import annotations

from typing import Any, Literal

# The only model with the Ingredients IC-LoRA; the effects run on it too.
STORYBOARD_MODEL = "ltx-2.5-fast"
DEFAULT_IMAGE_STRENGTH = 1.35
TURNAROUND_SECONDS = 5
MAX_INGREDIENT_IMAGES = 10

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


def still_prompt(ingredients: str, shot: str, style: str = "") -> str:
    """The Ingredients prompt of a shot's image, in the recipe's two-part format."""
    character = ingredients.strip() or _DEFAULT_CHARACTER
    return (
        f"Reference sheet: {character} Generated video: {_join(shot, style)} "
        "The character's face is clearly visible."
    )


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
) -> dict[str, Any]:
    """One image of a shot, with the ingredients' photos: a short silent run, one frame kept."""
    params: dict[str, Any] = {
        "prompt": still_prompt(ingredients, shot, style),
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
