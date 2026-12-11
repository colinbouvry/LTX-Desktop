"""A film on disk: its manifest (the ingredients and the shots) and its state file.

The manifest is the film's ``ingredients.json`` with a ``shots`` list added::

    {
      "film": "Le Gardien du Phare",
      "style": "Cinematic, stormy Breton coast, 1920s",
      "aspect_ratio": "16:9",
      "resolution": "720p",
      "clip_model": "ltx-2.5-fast",
      "image_engine": "ltx",
      "ingredients": [
        {"id": "gardien", "name": "Le gardien", "description": "A weathered...",
         "photos": ["ingredients/gardien/01-visage-face.png"], "shots": ["03", "05"]}
      ],
      "shots": [
        {"id": "03", "description": "He climbs the stairs", "duration": 5,
         "ingredients": ["gardien"], "image_details": "", "motion": "", "negative_prompt": "",
         "camera_motion": "none", "show_face": false, "clip_from_ingredients": false,
         "clip_model": "ltx-2.5-pro", "face_to_camera": false, "match_face": false,
         "effects": [{"effect": "upscale-4k"}]}
      ]
    }

Photos are relative to the manifest's folder. A shot without an ``ingredients`` list takes
the ingredients whose own ``shots`` list names it. The state file, ``<name>.state.json``
next to the manifest, records each shot's runs::

    {"03": {"image": {"generation_id": "...", "output": "C:/...png"},
            "approved_image": "C:/...png",
            "clip": {"generation_id": "...", "output": null},
            "effects": [{"effect": "upscale-4k", "generation_id": "...", "output": null}]}}

The prompts are the app's: see storyboardModel.ts (stillPrompt, videoPrompt,
sheetDescription) and storyboard.py (still_prompt, clip_request).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from . import storyboard

SHOT_DURATIONS = (3, 4, 5, 6, 8, 10)
DEFAULT_SHOT_SECONDS = 5
ASPECT_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:2", "4:5", "21:9")
# 1440p and 2160p are for clips (their first pass runs at half the size, so they hold real
# detail); images and IC-LoRA runs stay at 1080p, the most they take.
# 1088p is the 4K first pass alone (1920x1088, Fast only): 4K-run detail, to upscale afterwards.
RESOLUTIONS = ("540p", "720p", "1080p", "1088p", "1440p", "2160p")
IMAGE_RESOLUTIONS = ("540p", "720p", "1080p")
CAMERA_MOTIONS = (
    "none", "static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down",
    "focus_shift",
)
# The models a clip can run on, as the app's shot.clipModel. Pro is sharper and much slower,
# and only the Fast 2.5 model runs a clip from the ingredients.
CLIP_MODELS = ("ltx-2.5-fast", "ltx-2.3-fast", "ltx-2.5-pro")
PRO_CLIP_MODEL = CLIP_MODELS[2]
# What makes a shot's image: LTX Desktop's Ingredients (1080p at most), or Nano Banana at 4K
# (Gemini, outside the app; see nano_banana.py).
IMAGE_ENGINES = ("ltx", "nano-banana-4k")
NANO_ENGINE = "nano-banana-4k"
# The settings an effect step of the manifest can carry, as ltx_storyboard_effect names them.
EFFECT_SETTINGS = (
    "text", "scene", "seconds", "start_seconds", "azimuth", "elevation", "distance",
    "room_left", "room_right", "room_top", "room_bottom", "resolution", "negative_prompt",
)


class ManifestError(ValueError):
    """The manifest cannot be read as a film; the message says what to fix."""


@dataclass(frozen=True)
class Ingredient:
    id: str
    name: str
    description: str
    photos: tuple[Path, ...]


@dataclass(frozen=True)
class Shot:
    id: str
    description: str
    duration: int
    asked_duration: float
    ingredient_ids: tuple[str, ...]
    image_details: str
    motion: str
    negative_prompt: str
    camera_motion: str
    show_face: bool
    # The 4K remake of its approved image (step image4k) turns the person's face three-quarters
    # toward the camera: a clip invents a face its first frame hides.
    face_to_camera: bool
    # The 4K remake gives the person the face of the ingredients' photos, pose and light kept:
    # for an approved image whose face is someone else's.
    match_face: bool
    # The clip is an Ingredients run (the photos and the image guide every frame), not image-to-video.
    clip_from_ingredients: bool
    # The shot's own resolution (the app's shot.resolution); None keeps the film's.
    resolution: str | None
    # The model its clip runs on; None keeps the film's.
    clip_model: str | None
    # What makes its image; None keeps the film's.
    image_engine: str | None
    effects: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Manifest:
    path: Path
    title: str
    style: str
    aspect_ratio: str
    resolution: str
    clip_model: str
    image_engine: str
    ingredients: tuple[Ingredient, ...]
    shots: tuple[Shot, ...]

    def ingredient(self, ingredient_id: str) -> Ingredient:
        return next(item for item in self.ingredients if item.id == ingredient_id)


def nearest_duration(seconds: float) -> int:
    """The storyboard length closest to ``seconds``; between two, the longer one (7 gives 8)."""
    return min(SHOT_DURATIONS, key=lambda allowed: (abs(allowed - seconds), -allowed))


def _text(raw: dict[str, Any], key: str, where: str, default: str = "") -> str:
    value = raw.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ManifestError(f"{where}: '{key}' must be text.")
    return value.strip()


def _choice(raw: dict[str, Any], key: str, allowed: tuple[str, ...], default: str, where: str) -> str:
    value = raw.get(key, default)
    if value not in allowed:
        raise ManifestError(f"{where}: '{key}' must be one of {', '.join(allowed)} (got {value!r}).")
    return str(value)


def _ingredient(raw: Any, folder: Path, index: int) -> Ingredient:
    if not isinstance(raw, dict) or not raw.get("id"):
        raise ManifestError(f"Ingredient {index + 1} needs an 'id'.")
    where = f"Ingredient '{raw['id']}'"
    photos = raw.get("photos") or []
    if not isinstance(photos, list) or not all(isinstance(photo, str) for photo in photos):
        raise ManifestError(f"{where}: 'photos' must be a list of paths.")
    return Ingredient(
        id=str(raw["id"]),
        name=_text(raw, "name", where),
        description=_text(raw, "description", where),
        photos=tuple((folder / photo).resolve() for photo in photos),
    )


def _effects(raw: Any, where: str) -> tuple[dict[str, Any], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ManifestError(f"{where}: 'effects' must be a list.")
    effects = []
    allowed = get_args(storyboard.Effect)
    for step in raw:
        step = {"effect": step} if isinstance(step, str) else step
        if not isinstance(step, dict) or step.get("effect") not in allowed:
            raise ManifestError(f"{where}: each effect needs an 'effect' among {', '.join(allowed)}.")
        unknown = set(step) - {"effect", *EFFECT_SETTINGS}
        if unknown:
            raise ManifestError(f"{where}: effect '{step['effect']}' has unknown settings {sorted(unknown)}.")
        effects.append(dict(step))
    return tuple(effects)


def _shot(raw: Any, index: int, ingredients: tuple[Ingredient, ...], listed: dict[str, list[str]]) -> Shot:
    if not isinstance(raw, dict) or raw.get("id") in (None, ""):
        raise ManifestError(f"Shot {index + 1} needs an 'id'.")
    shot_id = str(raw["id"])
    where = f"Shot '{shot_id}'"
    description = _text(raw, "description", where)
    if not description:
        raise ManifestError(f"{where} needs a 'description'.")
    asked = raw.get("duration", DEFAULT_SHOT_SECONDS)
    if isinstance(asked, bool) or not isinstance(asked, (int, float)) or asked <= 0:
        raise ManifestError(f"{where}: 'duration' must be a number of seconds.")
    if "ingredients" in raw:
        ids = raw["ingredients"] or []
        if not isinstance(ids, list):
            raise ManifestError(f"{where}: 'ingredients' must be a list of ingredient ids.")
        ingredient_ids = tuple(str(item) for item in ids)
    else:
        ingredient_ids = tuple(listed.get(shot_id, []))
    known = {item.id for item in ingredients}
    missing = [item for item in ingredient_ids if item not in known]
    if missing:
        raise ManifestError(f"{where}: unknown ingredients {missing}.")
    show_face = raw.get("show_face", True)
    if not isinstance(show_face, bool):
        raise ManifestError(f"{where}: 'show_face' must be true or false.")
    face_to_camera = raw.get("face_to_camera", False)
    if not isinstance(face_to_camera, bool):
        raise ManifestError(f"{where}: 'face_to_camera' must be true or false.")
    match_face = raw.get("match_face", False)
    if not isinstance(match_face, bool):
        raise ManifestError(f"{where}: 'match_face' must be true or false.")
    if match_face and not any(item.photos for item in ingredients if item.id in ingredient_ids):
        raise ManifestError(f"{where}: 'match_face' needs an ingredient with photos of the face.")
    clip_from_ingredients = raw.get("clip_from_ingredients", False)
    if not isinstance(clip_from_ingredients, bool):
        raise ManifestError(f"{where}: 'clip_from_ingredients' must be true or false.")
    clip_model = None if raw.get("clip_model") is None else _choice(raw, "clip_model", CLIP_MODELS, "", where)
    return Shot(
        id=shot_id,
        description=description,
        duration=nearest_duration(float(asked)),
        asked_duration=float(asked),
        ingredient_ids=ingredient_ids,
        image_details=_text(raw, "image_details", where),
        motion=_text(raw, "motion", where),
        negative_prompt=_text(raw, "negative_prompt", where),
        camera_motion=_choice(raw, "camera_motion", CAMERA_MOTIONS, "none", where),
        show_face=show_face,
        face_to_camera=face_to_camera,
        match_face=match_face,
        clip_from_ingredients=clip_from_ingredients,
        resolution=None if raw.get("resolution") is None else _choice(raw, "resolution", RESOLUTIONS, "", where),
        clip_model=clip_model,
        image_engine=None
        if raw.get("image_engine") is None
        else _choice(raw, "image_engine", IMAGE_ENGINES, "", where),
        effects=_effects(raw.get("effects"), where),
    )


def parse_manifest(raw: Any, path: Path) -> Manifest:
    if not isinstance(raw, dict):
        raise ManifestError("The manifest must be a JSON object.")
    folder = path.parent
    raw_ingredients = raw.get("ingredients") or []
    if not isinstance(raw_ingredients, list):
        raise ManifestError("'ingredients' must be a list.")
    ingredients = tuple(_ingredient(item, folder, index) for index, item in enumerate(raw_ingredients))
    if len({item.id for item in ingredients}) != len(ingredients):
        raise ManifestError("Two ingredients share an id.")
    # The shots each ingredient lists, kept in the manifest's ingredient order.
    listed: dict[str, list[str]] = {}
    for item in raw_ingredients:
        for shot_id in item.get("shots") or []:
            listed.setdefault(str(shot_id), []).append(str(item["id"]))
    raw_shots = raw.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ManifestError("The manifest needs a 'shots' list with at least one shot.")
    shots = tuple(_shot(item, index, ingredients, listed) for index, item in enumerate(raw_shots))
    if len({shot.id for shot in shots}) != len(shots):
        raise ManifestError("Two shots share an id.")
    clip_model = _choice(raw, "clip_model", CLIP_MODELS, CLIP_MODELS[0], "The manifest")
    resolution = _choice(raw, "resolution", RESOLUTIONS, "720p", "The manifest")
    for shot in shots:
        model = shot.clip_model or clip_model
        if shot.clip_from_ingredients and model != CLIP_MODELS[0]:
            raise ManifestError(f"Shot {shot.id}: a clip from the ingredients runs only on {CLIP_MODELS[0]}.")
        if model == PRO_CLIP_MODEL and (shot.resolution or resolution) not in IMAGE_RESOLUTIONS:
            # 1088p returns the first pass of the 4K canvas and 1440p and 4K render in windows:
            # the local app does both on the distilled (Fast) models only.
            raise ManifestError(
                f"Shot {shot.id}: {PRO_CLIP_MODEL} runs at 1080p at most; use a Fast model for 1088p, 1440p or 4K."
            )
    title = _text(raw, "film", "The manifest") or _text(raw, "title", "The manifest") or path.stem
    return Manifest(
        path=path,
        title=title,
        style=_text(raw, "style", "The manifest"),
        aspect_ratio=_choice(raw, "aspect_ratio", ASPECT_RATIOS, "16:9", "The manifest"),
        resolution=resolution,
        clip_model=clip_model,
        image_engine=_choice(raw, "image_engine", IMAGE_ENGINES, IMAGE_ENGINES[0], "The manifest"),
        ingredients=ingredients,
        shots=shots,
    )


def load_manifest(path: str | Path) -> Manifest:
    manifest_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"No manifest at {manifest_path}.") from exc
    except (OSError, ValueError) as exc:
        raise ManifestError(f"Could not read {manifest_path}: {exc}") from exc
    return parse_manifest(raw, manifest_path)


def rounded_durations(manifest: Manifest) -> list[str]:
    """One line per shot whose length was changed to one the storyboard allows."""
    return [
        f"Shot {shot.id}: {shot.asked_duration:g} s -> {shot.duration} s"
        for shot in manifest.shots
        if shot.asked_duration != shot.duration
    ]


def missing_photos(manifest: Manifest) -> list[Path]:
    return [photo for item in manifest.ingredients for photo in item.photos if not photo.is_file()]


def all_photos(manifest: Manifest) -> list[Path]:
    seen: dict[Path, None] = {}
    for item in manifest.ingredients:
        for photo in item.photos:
            seen.setdefault(photo, None)
    return list(seen)


def shot_ingredients(manifest: Manifest, shot: Shot) -> list[Ingredient]:
    return [manifest.ingredient(ingredient_id) for ingredient_id in shot.ingredient_ids]


def shot_photos(manifest: Manifest, shot: Shot) -> list[Path]:
    """The Ingredients photos of a shot's image, at most ten, as the app's shotImages."""
    seen: dict[Path, None] = {}
    for item in shot_ingredients(manifest, shot):
        for photo in item.photos:
            seen.setdefault(photo, None)
    return list(seen)[: storyboard.MAX_INGREDIENT_IMAGES]


def sheet_description(manifest: Manifest, shot: Shot) -> str:
    """Who or what the photos show, as the app's sheetDescription: "Name: description." each."""
    parts = []
    for item in shot_ingredients(manifest, shot):
        if not item.photos:
            continue
        if item.name and item.description:
            parts.append(f"{item.name}: {item.description.rstrip('. ')}.")
        elif item.name or item.description:
            parts.append(f"{(item.name or item.description).rstrip('. ')}.")
    return " ".join(parts)


def shot_resolution(manifest: Manifest, shot: Shot) -> str:
    """The resolution a shot's clip runs at (the app's shot.resolution ?? doc.resolution)."""
    return shot.resolution or manifest.resolution


def image_resolution(resolution: str) -> str:
    """The resolution an image or IC-LoRA run of a clip at ``resolution`` uses: at most 1080p."""
    return resolution if resolution in IMAGE_RESOLUTIONS else "1080p"


def shot_image_resolution(manifest: Manifest, shot: Shot) -> str:
    """The resolution of a shot's image and its IC-LoRA runs (the app's imageResolution)."""
    return image_resolution(shot_resolution(manifest, shot))


def image_4k_variant(shot: Shot) -> str:
    """How the 4K remake treats the face: "face_to_camera" (which also matches it), "match_face", or "plain"."""
    if shot.face_to_camera:
        return "face_to_camera"
    return "match_face" if shot.match_face else "plain"


def image_4k_current(shot: Shot, entry: Any) -> bool:
    """The 4K image is of the approved image, made with the face option the shot asks for now."""
    entry = entry if isinstance(entry, dict) else {}
    done = entry.get("image_4k") or {}
    return (
        bool(done.get("output"))
        and done.get("from") == str(entry.get("approved_image"))
        and done.get("variant", "plain") == image_4k_variant(shot)
    )


def shot_image_engine(manifest: Manifest, shot: Shot) -> str:
    """What makes a shot's image: "ltx" or "nano-banana-4k"."""
    return shot.image_engine or manifest.image_engine


def shot_clip_model(manifest: Manifest, shot: Shot) -> str:
    """The model a shot's clip runs on (the app's shot.clipModel)."""
    return shot.clip_model or manifest.clip_model


def image_scene(shot: Shot) -> str:
    """The image's words before the style: the shot, then its image-only details."""
    return " ".join(part for part in (shot.description, shot.image_details) if part)


# A recorded run in one of these states gave nothing the app can show or wait for.
_UNUSABLE = ("failed", "cancelled", "missing")
# The app's default lengths of a new effect step (storyboardModel.ts newEffectStep).
EXTEND_DEFAULT_SECONDS = 4
RETAKE_DEFAULT_SECONDS = 2


def _usable(job: Any) -> bool:
    # A Nano Banana image is no LTX generation: a file and its asset, made outside the queue.
    made = bool(job.get("generation_id")) or (job.get("engine") == NANO_ENGINE and bool(job.get("output"))) if isinstance(job, dict) else False
    return isinstance(job, dict) and made and job.get("status") not in _UNUSABLE


def _output(job: Any) -> str | None:
    return str(job["output"]) if _usable(job) and job.get("output") else None


def run_paths(manifest: Manifest, state: dict[str, Any]) -> list[str]:
    """The files of the film's runs the app needs as assets, in shot order, each once."""
    seen: dict[str, None] = {}
    for shot in manifest.shots:
        entry = state.get(shot.id)
        if not isinstance(entry, dict):
            continue
        candidates = [_output(entry.get("image")), entry.get("approved_image"), _output(entry.get("clip"))]
        if image_4k_current(shot, entry):
            candidates.append(entry["image_4k"]["output"])
        candidates += [_output(job) for job in entry.get("effects") or []]
        for path in candidates:
            if path:
                seen.setdefault(str(path), None)
    return list(seen)


def run_output_assets(state: dict[str, Any]) -> dict[str, str]:
    """The asset id of each finished run's output, by its path (as _refresh records them)."""
    found: dict[str, str] = {}
    for entry in state.values():
        if not isinstance(entry, dict):
            continue
        for job in [entry.get("image"), entry.get("clip"), *(entry.get("effects") or [])]:
            output = _output(job)
            if output and job.get("asset_id"):
                found[output] = str(job["asset_id"])
        four_k = entry.get("image_4k")
        if isinstance(four_k, dict) and four_k.get("output") and four_k.get("asset_id"):
            found[str(four_k["output"])] = str(four_k["asset_id"])
    return found


def effect_step(step: dict[str, Any]) -> dict[str, Any]:
    """The app's effect step (StoryboardEffectStep) of a manifest effect, not run yet."""
    effect = step["effect"]
    default_seconds = RETAKE_DEFAULT_SECONDS if effect == "retake" else EXTEND_DEFAULT_SECONDS
    return {
        "effectId": effect,
        "text": str(step.get("text", "")),
        "seconds": float(step.get("seconds", default_seconds)),
        "start": float(step.get("start_seconds", 0.0)),
        "angle": {
            "azimuth": step.get("azimuth", "to the right"),
            "elevation": step.get("elevation", "same height"),
            "distance": step.get("distance", "same distance"),
        },
        "room": {
            side: float(step.get(f"room_{side}", default))
            for side, default in (("left", 0.15), ("right", 0.15), ("top", 0.0), ("bottom", 0.0))
        },
        "job": None,
    }


def shot_runs(
    shot: Shot, entry: Any, run_assets: dict[str, str], finished_output: str | None = None
) -> dict[str, Any]:
    """A shot's still, approval, clip, effect steps and finished clip in the app's terms.

    ``finished_output`` is the finishing step's file of the shot's final clip, when it has one.

    The still is the approved image when there is one (its 4K remake while that is current),
    else the last image run (still running or done). The clip only counts once an image is approved, and each effect run
    is kept while the chain holds: same effect at that place, made from the previous result.
    """
    entry = entry if isinstance(entry, dict) else {}
    image = entry.get("image")
    approved_path = entry.get("approved_image")
    still: dict[str, Any] | None = None
    if approved_path:
        from_image = _usable(image) and _output(image) == str(approved_path)
        still = {
            "generationId": image.get("generation_id") if from_image else None,
            "assetId": run_assets[str(approved_path)],
        }
        if image_4k_current(shot, entry):
            still = {"generationId": None, "assetId": run_assets[str(entry["image_4k"]["output"])]}
    elif _usable(image):
        output = _output(image)
        still = {"generationId": image.get("generation_id"), "assetId": run_assets[output] if output else None}

    video: dict[str, Any] | None = None
    clip = entry.get("clip")
    if approved_path and still is not None and _usable(clip):
        output = _output(clip)
        video = {
            "generationId": clip["generation_id"],
            "assetId": run_assets[output] if output else None,
            "fromStillAssetId": still["assetId"],
            "toStillAssetId": None,
        }

    effects = [effect_step(step) for step in shot.effects]
    source = video["assetId"] if video else None
    for step, job in zip(effects, entry.get("effects") or []):
        if source is None or not _usable(job) or job.get("effect") != step["effectId"]:
            break
        output = _output(job)
        step["job"] = {
            "generationId": job["generation_id"],
            "assetId": run_assets[output] if output else None,
            "fromAssetId": source,
        }
        source = step["job"]["assetId"]

    finished = None
    if source is not None and finished_output and finished_output in run_assets:
        finished = {"fromAssetId": source, "assetId": run_assets[finished_output]}
    return {"still": still, "approved": bool(approved_path), "video": video, "effects": effects, "finished": finished}


def storyboard_doc(
    manifest: Manifest,
    asset_ids: dict[Path, str],
    state: dict[str, Any] | None = None,
    run_assets: dict[str, str] | None = None,
    finished: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The app's StoryboardDoc (version 1) of the film, with the photos' asset ids.

    With the film's state file and the asset ids of its run files (run_paths), each shot
    also carries the images, approvals, clips and effect runs already made; ``finished``
    gives, by shot id, the finishing step's file of its clip (its asset in run_assets).
    """
    state = state or {}
    run_assets = run_assets or {}
    finished = finished or {}
    return {
        "version": 1,
        "ingredients": [
            {
                "id": item.id,
                "name": item.name,
                "description": item.description,
                "images": [{"assetId": asset_ids[photo]} for photo in item.photos],
            }
            for item in manifest.ingredients
        ],
        "style": manifest.style,
        "aspectRatio": manifest.aspect_ratio,
        "resolution": manifest.resolution,
        "projectId": None,
        "shots": [
            {
                "id": shot.id,
                "description": shot.description,
                "duration": shot.duration,
                "ingredientIds": list(shot.ingredient_ids),
                "imageDetails": shot.image_details,
                "motion": shot.motion,
                "negativePrompt": shot.negative_prompt,
                "cameraMotion": shot.camera_motion,
                "resolution": shot.resolution,
                "showFace": shot.show_face,
                "clipFromIngredients": shot.clip_from_ingredients,
                "clipModel": shot_clip_model(manifest, shot),
                **shot_runs(shot, state.get(shot.id), run_assets, finished.get(shot.id)),
            }
            for shot in manifest.shots
        ],
    }


def select_shots(manifest: Manifest, spec: str | None) -> list[Shot]:
    """The shots a spec names: "02-05" (a range, in manifest order), "03", "02,07", or all."""
    if spec is None or not spec.strip():
        return list(manifest.shots)
    order = [shot.id for shot in manifest.shots]
    chosen: set[str] = set()
    for part in (piece.strip() for piece in spec.split(",")):
        if not part:
            continue
        if part in order:
            chosen.add(part)
            continue
        first, dash, last = part.partition("-")
        if not dash or first.strip() not in order or last.strip() not in order:
            raise ManifestError(f"No shot or range '{part}' in the manifest (shots: {', '.join(order)}).")
        start, end = sorted((order.index(first.strip()), order.index(last.strip())))
        chosen.update(order[start : end + 1])
    return [shot for shot in manifest.shots if shot.id in chosen]


def state_path(manifest: Manifest) -> Path:
    return manifest.path.with_name(f"{manifest.path.stem}.state.json")


def read_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ManifestError(f"Could not read the state file {path}: {exc}") from exc
    if not isinstance(state, dict):
        raise ManifestError(f"The state file {path} must hold a JSON object.")
    return state


def write_state(path: Path, state: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def effect_arguments(step: dict[str, Any], manifest: Manifest, shot: Shot) -> dict[str, Any]:
    """storyboard.effect_request's keywords for one manifest effect step."""
    room = {
        side: float(step.get(f"room_{side}", default))
        for side, default in (("left", 0.15), ("right", 0.15), ("top", 0.0), ("bottom", 0.0))
    }
    seconds = step.get("seconds")
    return {
        "scene": step.get("scene") or shot.description,
        "style": manifest.style,
        "text": step.get("text", ""),
        "seconds": float(seconds) if seconds is not None else None,
        "start_seconds": float(step.get("start_seconds", 0.0)),
        "angle": (
            step.get("azimuth", "to the right"),
            step.get("elevation", "same height"),
            step.get("distance", "same distance"),
        ),
        "room": room,
        "resolution": step.get("resolution", shot_image_resolution(manifest, shot)),
        "negative_prompt": step.get("negative_prompt", shot.negative_prompt),
    }
