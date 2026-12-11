"""MCP server exposing LTX Desktop's local video generation.

The backend holds a single GPU slot and ``POST /api/generate`` blocks for the whole
render (minutes). Tools therefore start a generation in the background and return at
once; ``ltx_generation_progress`` reports on it.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field
from mcp.types import ToolAnnotations

from . import client, finish, media, nano_banana, storyboard
from . import storyboard_project as project
from .models import (
    AspectRatio,
    Azimuth,
    AudioPath,
    DurationSeconds,
    Fps,
    LoraStrength,
    ImagePath,
    NegativePrompt,
    Prompt,
    Distance,
    Elevation,
    Resolution,
    ResponseFormat,
    Seed,
    StoryboardLora,
)

mcp = MCPServer("ltx_desktop_mcp")


@dataclass
class _ActiveGeneration:
    """The in-flight render this server started, if any."""

    task: asyncio.Task[Any]
    summary: dict[str, Any] = field(default_factory=dict)


_active: _ActiveGeneration | None = None


def _render(payload: dict[str, Any], response_format: ResponseFormat, title: str) -> str:
    if response_format == "json":
        return json.dumps(payload, indent=2, ensure_ascii=False)
    lines = [f"## {title}"]
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"- **{key}**: {value}")
    return "\n".join(lines)


def _envelope_lines(table: dict[str, Any]) -> list[str]:
    """Render a resolution/fps/duration table, collapsing rows that repeat.

    Every (resolution, fps) pair usually carries the same duration list, so one line
    each restates it dozens of times for no added information. Group by what actually
    differs and print only that.
    """
    by_shape: dict[tuple[str, str], list[str]] = {}
    for resolution, detail in table.items():
        for fps, durations in (detail.get("fps_to_durations") or {}).items():
            key = (str(fps), ", ".join(str(d) for d in durations))
            by_shape.setdefault(key, []).append(str(resolution))

    merged: dict[tuple[str, str], list[str]] = {}
    for (fps, durations), resolutions in by_shape.items():
        merged.setdefault((durations, ", ".join(resolutions)), []).append(fps)

    return [
        f"- {resolutions} @ {', '.join(fps_list)} fps -> {durations}s"
        for (durations, resolutions), fps_list in merged.items()
    ]


async def _backend_is_busy() -> bool:
    """True when any generation is running, including one started by the desktop app."""
    progress = await client.request("GET", "/api/generation/progress")
    return bool(progress.get("status") == "running")


@mcp.tool(
    name="ltx_generate_video",
    title="Start an LTX video generation",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def ltx_generate_video(
    prompt: Prompt,
    resolution: Resolution = "720p",
    aspect_ratio: AspectRatio = "16:9",
    duration_seconds: DurationSeconds = 5,
    fps: Fps = 24,
    seed: Seed = None,
    negative_prompt: NegativePrompt = None,
    image_path: ImagePath = None,
    audio_path: AudioPath = None,
) -> str:
    """Start a local video generation and return immediately without waiting for it.

    Renders take minutes (a 1080p/10s clip measured ~5 minutes on an RTX 5090), so this
    tool only starts the work. Poll ltx_generation_progress for status and the output
    path. Supplying image_path makes it image-to-video; audio_path makes it
    audio-to-video, which synchronises motion (including lips) to the track.

    Only one generation can run at a time: the backend owns a single GPU slot, shared
    with the LTX Desktop app if it is open.

    Args:
        prompt: What to generate.
        resolution: Short-edge tier; cost grows with pixels x frames.
        aspect_ratio: Ratios beyond 16:9 and 9:16 are local-generation only, and
            delivered dimensions snap to the /64 grid the pipeline requires, so the
            real ratio can differ by up to ~2.5%.
        duration_seconds: Clip length, or null for model-chosen duration.
        fps: 24 and 48 land exactly on the VAE temporal grid; other rates round down
            slightly unless fps x duration is divisible by 8.
        seed: Fixed seed for reproducibility.
        negative_prompt: What to avoid.
        image_path: First-frame image, for image-to-video.
        audio_path: Audio track, for audio-to-video.

    Returns:
        Confirmation that the render started, with the settings in effect.
    """
    global _active

    if duration_seconds is None and audio_path:
        return (
            "Audio-to-video takes its length from the audio track. Give a "
            "duration_seconds, or drop audio_path."
        )
    if _active is not None and not _active.task.done():
        return (
            "A generation started by this server is still running. Poll "
            "ltx_generation_progress, or call ltx_cancel_generation to stop it."
        )
    if await _backend_is_busy():
        return (
            "The backend is already generating - most likely from the LTX Desktop "
            "window. It has one GPU slot; wait for it or cancel it there."
        )

    body: dict[str, Any] = {
        "prompt": prompt,
        "resolution": resolution,
        "aspectRatio": aspect_ratio,
        "duration": duration_seconds,
        "fps": fps,
        "model": "fast",
    }
    for key, value in (
        ("seed", seed),
        ("negativePrompt", negative_prompt),
        ("imagePath", image_path),
        ("audioPath", audio_path),
    ):
        if value is not None:
            body[key] = value

    mode = (
        "audio-to-video" if audio_path
        else "image-to-video" if image_path
        else "text-to-video"
    )
    summary = {
        "mode": mode,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "duration_seconds": duration_seconds,
        "fps": fps,
    }

    # Fire and keep the handle: the POST only returns once the render is finished.
    task = asyncio.create_task(
        client.request("POST", "/api/generate", json_body=body, long_running=True)
    )
    _active = _ActiveGeneration(task=task, summary=summary)

    return _render(
        {**summary, "started": True, "next_step": "Poll ltx_generation_progress."},
        "markdown",
        "Generation started",
    )


@mcp.tool(
    name="ltx_generation_progress",
    title="Check generation progress",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_generation_progress(response_format: ResponseFormat = "markdown") -> str:
    """Report on the current generation, including the output path once it finishes.

    Covers renders started by this server and by the LTX Desktop window. When a render
    this server started has failed, the backend error is surfaced here rather than lost.

    Args:
        response_format: "markdown" (default) or "json".

    Returns:
        Status, phase, percentage, step counter, and the video path when complete.
    """
    global _active

    # A failed background POST is only visible through its task, not through /progress.
    if _active is not None and _active.task.done():
        try:
            result = _active.task.result()
        except client.BackendError as exc:
            _active = None
            return f"The generation failed.\n\n{exc}"
        except asyncio.CancelledError:
            _active = None
            return "The generation was cancelled."
        _active = None
        if isinstance(result, dict) and result.get("video_path"):
            return _render(
                {"status": "complete", "video_path": result["video_path"]},
                response_format,
                "Generation complete",
            )

    progress = await client.request("GET", "/api/generation/progress")
    payload = {
        "status": progress.get("status"),
        "phase": progress.get("phase"),
        "progress_percent": progress.get("progress"),
        "step": progress.get("currentStep"),
        "total_steps": progress.get("totalSteps"),
        "cancellable": progress.get("cancellable"),
        "result": progress.get("result"),
    }
    return _render(payload, response_format, "Generation progress")


@mcp.tool(
    name="ltx_cancel_generation",
    title="Cancel the running generation",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_cancel_generation() -> str:
    """Cancel the generation in progress, discarding its work.

    Returns:
        Whether a generation was cancelled or none was running.
    """
    global _active
    result = await client.request("POST", "/api/generate/cancel")
    if _active is not None and not _active.task.done():
        _active.task.cancel()
    _active = None
    status = result.get("status", "unknown")
    if status == "no_active_generation":
        return "No generation was running."
    return f"Cancellation requested (status: {status})."


@mcp.tool(
    name="ltx_list_models",
    title="List models and their supported settings",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_list_models(response_format: ResponseFormat = "markdown") -> str:
    """List available models and the resolution/fps/duration combinations they accept.

    Call this before generating with unusual settings: the envelope is the authority on
    what the active local checkpoint allows, and rejected combinations return an error
    rather than being clamped.

    Args:
        response_format: "markdown" (default) or "json".

    Returns:
        Local and API model entries with their supported_resolutions_durations tables.
    """
    specs = await client.request("GET", "/api/generate/models-specs")
    if response_format == "json":
        return json.dumps(specs, indent=2, ensure_ascii=False)

    lines: list[str] = []
    for group in ("local_models", "api_models"):
        entries = specs.get(group) or []
        lines.append(f"## {group.replace('_', ' ')} ({len(entries)})")
        for item in entries:
            spec = item.get("spec", {})
            lines.append(f"\n### {spec.get('display_name', item.get('pipeline'))}")
            lines.extend(_envelope_lines(spec.get("supported_resolutions_durations") or {}))
    return "\n".join(lines) or "No models reported."


@mcp.tool(
    name="ltx_list_loras",
    title="List LoRAs",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_list_loras(
    downloaded_only: bool = True, response_format: ResponseFormat = "markdown"
) -> str:
    """List LoRA adapters known to the backend.

    LoRAs apply to local generation only; the API path ignores them.

    Args:
        downloaded_only: Keep only LoRAs whose weights are on disk (default true).
        response_format: "markdown" (default) or "json".

    Returns:
        The matching LoRAs with their identifiers and download state.
    """
    data = await client.request("GET", "/api/loras")
    items = data.get("loras") or []
    if downloaded_only:
        items = [entry for entry in items if entry.get("downloaded")]
    if response_format == "json":
        return json.dumps(items, indent=2, ensure_ascii=False)
    if not items:
        return "No LoRAs found." + (" Try downloaded_only=false." if downloaded_only else "")
    lines = [f"## LoRAs ({len(items)})"]
    for entry in items:
        lora = entry.get("lora") or {}
        name = lora.get("name") or lora.get("id") or "?"
        lines.append(f"- **{name}** (downloaded: {entry.get('downloaded')})")
    return "\n".join(lines)


@mcp.tool(
    name="ltx_backend_status",
    title="Report backend and GPU status",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_backend_status(response_format: ResponseFormat = "markdown") -> str:
    """Report whether the backend is reachable, and its GPU and generation mode.

    Use this first when anything fails: it distinguishes an unreachable backend from an
    API-only runtime policy, which silently rules out local generation and LoRAs.

    Args:
        response_format: "markdown" (default) or "json".

    Returns:
        Runtime policy and GPU details.
    """
    policy = await client.request("GET", "/api/runtime-policy")
    try:
        gpu = await client.request("GET", "/api/gpu-info")
    except client.BackendError:
        gpu = {}
    payload = {"backend_url": client.base_url(), "runtime_policy": policy, "gpu": gpu}
    return _render(payload, response_format, "Backend status")


@mcp.tool(
    name="ltx_extract_shots",
    title="Split a multi-shot video into one still per shot",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_extract_shots(
    video_path: str,
    scene_threshold: float = media.DEFAULT_SCENE_THRESHOLD,
    out_dir: str | None = None,
) -> str:
    """Recover each shot of a multi-shot generation as a separate still image.

    A multi-shot prompt yields one file containing several angles of the same place.
    This turns it into a usable scouting pass: one frame per shot, each ready to seed a
    longer continuous take via ltx_generate_video's image_path.

    Only hard cuts are found. Dissolves score below the threshold and are skipped on
    purpose -- a dissolve has no single representative frame.

    Args:
        video_path: Absolute path to the generated video.
        scene_threshold: Scene-change score counted as a cut (0-1). Lower finds more
            cuts and more false positives; raise it if gentle camera moves are split.
        out_dir: Where to write the stills. Defaults to a folder beside the video.

    Returns:
        One line per shot with its index, timestamp and image path.
    """
    try:
        shots = await asyncio.to_thread(
            media.extract_shot_frames, video_path, threshold=scene_threshold, out_dir=out_dir
        )
    except media.MediaError as exc:
        raise client.BackendError(str(exc)) from exc

    if len(shots) == 1:
        # A multi-shot render that holds one decor across its cuts scores low, because
        # consecutive shots genuinely look alike. Probing says whether the cuts are
        # there at all, instead of leaving a dead end at the default threshold.
        probed = await asyncio.to_thread(media.probe_thresholds, video_path, scene_threshold)
        if probed:
            found = ", ".join(f"{t} -> {n} cut(s)" for t, n in probed)
            return (
                f"No cut above {scene_threshold}, but lower thresholds find some: {found}.\n\n"
                "Shots that share a decor score low by design. Re-run with the lowest "
                "threshold that still gives the number of shots you wrote."
            )
        return (
            f"One shot only (no cut found down to {media.MIN_PROBE_THRESHOLD}). Opening "
            f"frame: {shots[0]['path']}\n\n"
            "The render is a single continuous take."
        )
    lines = [f"{len(shots)} shots:"]
    lines.extend(f"- shot {s['shot']} at {s['time_seconds']}s -> {s['path']}" for s in shots)
    return "\n".join(lines)


@mcp.tool(
    name="ltx_extract_last_frame",
    title="Extract a clip's final frame",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ltx_extract_last_frame(video_path: str, out_dir: str | None = None) -> str:
    """Take the final frame of a clip, to continue the shot in a new generation.

    Local 2.5 has no Extend, so a longer sequence is built by feeding this frame back in
    as ltx_generate_video's image_path. Expect drift: colour and sharpness degrade with
    each hand-off, usually visibly by the third or fourth link.

    Args:
        video_path: Absolute path to the clip to continue.
        out_dir: Where to write the still. Defaults to a folder beside the video.

    Returns:
        The path of the extracted frame.
    """
    try:
        path = await asyncio.to_thread(media.extract_last_frame, video_path, out_dir=out_dir)
    except media.MediaError as exc:
        raise client.BackendError(str(exc)) from exc
    return f"Final frame: {path}\n\nPass it as image_path to continue the shot."


@mcp.tool(
    name="ltx_crossview",
    title="Re-shoot a clip from another camera angle",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def ltx_crossview(
    video_path: str,
    azimuth: Azimuth = "to the right",
    elevation: Elevation = "same height",
    distance: Distance = "same distance",
    lora_strength: LoraStrength = 1.5,
) -> str:
    """Re-render an existing clip from a different viewpoint, keeping the same action.

    A virtual second camera: the subject, staging and moment stay put while the camera
    moves. Run it several times on one reference clip with different angles to build a
    multicam set of the same take, then cut between them.

    Unlike chaining, this does not advance time -- every angle covers the same moment,
    which is what makes the results intercuttable.

    Needs the "crossview-prompt" IC-LoRA downloaded (Settings > Browse IC-LoRAs).

    Args:
        video_path: Absolute path to the reference clip to re-shoot.
        azimuth: Horizontal move of the camera.
        elevation: Vertical move of the camera.
        distance: Whether the camera moves in or out.
        lora_strength: Adapter weight. 1.5 is the catalogue default; lower it if the
            re-render drifts from the reference, raise it if the angle barely changes.

    Returns:
        Confirmation that the render started, with the angle in effect.
    """
    global _active

    if _active is not None and not _active.task.done():
        return (
            "A generation started by this server is still running. Poll "
            "ltx_generation_progress, or call ltx_cancel_generation to stop it."
        )
    if await _backend_is_busy():
        return "The backend is already generating. It has one GPU slot; wait or cancel."

    # The adapter was trained on this exact phrasing; any paraphrase weakens it.
    prompt = f"crossview. new camera angle: {azimuth}, {elevation}, {distance}."

    body: dict[str, Any] = {
        "conditioning_type": "custom",
        "ic_lora_id": "crossview-prompt",
        # The handler reads input_path for the driving clip; video_path is a different
        # field and leaving this unset fails with "Input not found: None".
        "input_path": video_path,
        "prompt": prompt,
        "lora_strength": lora_strength,
        "skip_stage_2": True,
        # 0 is a sentinel meaning "source dimensions", not "no scaling". Multicam angles
        # are only intercuttable if every camera matches the reference, and the
        # catalogue's own 1.5 takes the 768-bucket branch instead: a 1024x576 reference
        # came back 576x256, a different size and a different aspect ratio.
        "resolution_factor": 0,
        "audio_mode": "source",
    }

    task = asyncio.create_task(
        client.request("POST", "/api/ic-lora/generate", json_body=body, long_running=True)
    )
    _active = _ActiveGeneration(task=task, summary={"prompt": prompt})

    return _render(
        {
            "reference": video_path,
            "angle": f"{azimuth}, {elevation}, {distance}",
            "prompt": prompt,
            "started": True,
            "next_step": "Poll ltx_generation_progress.",
        },
        "markdown",
        "CrossView started",
    )


# ---------------------------------------------------------------------------------------
# Storyboard: the app's queue, one shot at a time.
#
# These tools use the generation queue (POST /api/generations/...), not the single blocking
# slot above: each call queues a job and returns its id at once, jobs run one after another,
# and ltx_queue_status reports them, with their output paths once done. Files are passed by
# path; the tools add them to the app's assets first.
# ---------------------------------------------------------------------------------------

_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)


async def _asset_id(path: str) -> str:
    """The app asset of a file on this computer (ingesting it is idempotent per file)."""
    asset = await client.request("POST", "/api/assets", json_body={"path": path})
    return str(asset["id"])


async def _variant_id(catalog_id: str) -> str | None:
    """The IC-LoRA file the storyboard model runs with, from the backend's catalog."""
    listing = await client.request("GET", "/api/ic-loras")
    for entry in listing.get("ic_loras") or []:
        lora = entry.get("ic_lora") or {}
        if lora.get("id") == catalog_id:
            variants = (lora.get("download") or {}).get("variants") or []
            return storyboard.variant_id_for(catalog_id, [str(variant.get("id")) for variant in variants])
    return None


async def _with_variant(route: str, body: dict[str, Any]) -> dict[str, Any]:
    """An IC-LoRA recipe body with the catalog file to use, when the backend needs it.

    The storyboard's recipes (ingredients and the effects) share their catalog entry's id.
    """
    prefix = "/api/generations/ic-lora-recipes/"
    if route.startswith(prefix):
        variant = await _variant_id(route[len(prefix):])
        if variant:
            body["params"]["variantId"] = variant
    return body


async def _queue(route: str, body: dict[str, Any], what: str, next_step: str) -> str:
    generation = await client.request("POST", route, json_body=await _with_variant(route, body))
    return _render(
        {
            "generation_id": generation["id"],
            "status": generation.get("status"),
            "queued": what,
            "next_step": next_step,
        },
        "markdown",
        "Queued",
    )


_POLL = "Call ltx_queue_status with this generation_id; once it succeeded, it lists the output path."


@mcp.tool(name="ltx_storyboard_image", title="Make the image of a storyboard shot", annotations=_WRITE)
async def ltx_storyboard_image(
    ingredient_image_paths: list[str],
    shot: Prompt,
    ingredients_description: str = "",
    style: str = "",
    aspect_ratio: AspectRatio = "16:9",
    resolution: Literal["540p", "720p", "1080p"] = "720p",
    image_strength: Annotated[float, Field(ge=0.0, le=2.0)] = storyboard.DEFAULT_IMAGE_STRENGTH,
    seed: Seed = None,
    negative_prompt: NegativePrompt = None,
    show_face: bool = True,
    loras: list[StoryboardLora] | None = None,
) -> str:
    """Queue the image of one storyboard shot, with the same character, props or places in every shot.

    The Ingredients IC-LoRA reads photos of what the shot shows (a character from the front,
    three-quarter and profile works best) and makes one image of the scene. Approve it, then
    turn it into a clip with ltx_storyboard_clip. Make several shots with the same photos
    and description to keep the character the same across the film. With no photo (an
    establishing shot, a landscape), the image is plain text-to-image from shot and style.

    Args:
        ingredient_image_paths: 0 to 10 absolute paths of the ingredients' photos. Too few
            angles? ltx_storyboard_views makes more from one photo. None: text-to-image,
            where only shot, style, aspect_ratio, resolution and seed count.
        shot: What the shot shows, e.g. "She stands on the balcony and looks out over Paris".
        ingredients_description: Who or what is in the photos, e.g. "Elise: a woman in her
            thirties with freckles and dark wavy hair. The red car: a 1960s convertible."
        style: Style and setting shared by every shot, e.g. "Cinematic, warm evening light".
        aspect_ratio: The film's frame.
        resolution: 720p is a good balance; the clip can be upscaled later.
        image_strength: Ingredients strength. 1.35 keeps the face; lower it when a style
            LoRA must take over, raise it when the face drifts.
        seed: Fixed seed, to remake the same image.
        negative_prompt: What to avoid on top of the built-in list.
        show_face: False for a shot where the face is hidden (seen from behind, in shadow):
            the prompt then stops asking for a clearly visible face.
        loras: The shot's LoRAs; those with on_image (at most 3) shape the image, and their
            trigger words join the prompt. Give the same list to ltx_storyboard_clip.

    Returns:
        The generation id of the queued image.
    """
    if len(ingredient_image_paths) > storyboard.MAX_INGREDIENT_IMAGES:
        return f"Give at most {storyboard.MAX_INGREDIENT_IMAGES} ingredient photos."
    if not ingredient_image_paths:
        text_body = storyboard.text_image_body(
            shot=shot, style=style, aspect_ratio=aspect_ratio, resolution=resolution, seed=seed
        )
        return await _queue("/api/generations/text-to-image", text_body, "shot image (text only)", _POLL)
    asset_ids = [await _asset_id(path) for path in ingredient_image_paths]
    body = storyboard.still_body(
        asset_ids,
        ingredients=ingredients_description,
        shot=shot,
        style=style,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        strength=image_strength,
        seed=seed,
        negative_prompt=negative_prompt,
        show_face=show_face,
        loras=loras or [],
    )
    return await _queue("/api/generations/ic-lora-recipes/ingredients", body, "shot image", _POLL)


@mcp.tool(name="ltx_storyboard_views", title="Make more angles of an ingredient from one photo", annotations=_WRITE)
async def ltx_storyboard_views(
    image_path: str,
    subject: str = "",
    resolution: Literal["540p", "720p", "1080p"] = "720p",
) -> str:
    """Queue a short clip that turns a character from facing the camera to its profile.

    Step one of making three-quarter and profile views from a single front photo. When the
    clip has succeeded, call ltx_storyboard_take_views on its output path to get the views,
    then use them as ingredient photos in ltx_storyboard_image.

    Args:
        image_path: Absolute path of the photo, ideally facing the camera.
        subject: Who it is, e.g. "Elise, a woman in her thirties with freckles". Helps the
            model keep the face.
        resolution: Size of the clip, and so of the views.

    Returns:
        The generation id of the queued clip.
    """
    body = storyboard.turnaround_body(await _asset_id(image_path), subject=subject, resolution=resolution)
    return await _queue(
        "/api/generations/image-to-video",
        body,
        "turnaround clip",
        "Call ltx_queue_status with this generation_id; once it succeeded, pass its output "
        "path to ltx_storyboard_take_views.",
    )


@mcp.tool(
    name="ltx_storyboard_take_views",
    title="Take the views from a turnaround clip",
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    ),
)
async def ltx_storyboard_take_views(
    video_path: str, views: Annotated[int, Field(ge=1, le=6)] = 3
) -> str:
    """Take evenly spaced images along a turnaround clip: three-quarter views, then the profile.

    The clip's first frame is the photo it came from, so it is skipped; the last view is the
    final frame (the full profile).

    Args:
        video_path: Absolute path of the clip ltx_storyboard_views made.
        views: How many images to take.

    Returns:
        The paths of the images, in turning order.
    """
    asset_id = await _asset_id(video_path)
    paths: list[str] = []
    for at_sec in storyboard.turnaround_times(views):
        frame = await client.request(
            "POST", f"/api/assets/{asset_id}/extract-frame", json_body={"atSec": at_sec}
        )
        paths.append(str(frame["path"]))
    lines = [f"{len(paths)} views:"]
    lines.extend(f"- {path}" for path in paths)
    lines.append("\nAdd them to the ingredient photos of ltx_storyboard_image.")
    return "\n".join(lines)


@mcp.tool(name="ltx_storyboard_clip", title="Make the clip of a storyboard shot", annotations=_WRITE)
async def ltx_storyboard_clip(
    start_image_path: str,
    action: Prompt,
    duration_seconds: Annotated[int, Field(ge=2, le=20)] = 5,
    end_image_path: str | None = None,
    style: str = "",
    resolution: Literal["540p", "720p", "1080p"] = "720p",
    aspect_ratio: Literal["auto", "21:9", "16:9", "3:2", "4:3", "1:1", "4:5", "9:16"] = "auto",
    fps: Fps = 24,
    camera_motion: Literal[
        "none", "static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up",
        "jib_down", "focus_shift",
    ] = "none",
    model: Literal["ltx-2.5-fast", "ltx-2.3-fast"] = "ltx-2.5-fast",
    seed: Seed = None,
    negative_prompt: str = "",
    loras: list[StoryboardLora] | None = None,
    voice_path: str | None = None,
) -> str:
    """Queue the clip of a shot: it starts exactly on the shot's image.

    Give end_image_path (the next shot's image) for a seamless cut into the next shot.
    With loras it runs them stacked (at most 4); with voice_path the lips follow the voice
    and the clip lasts as long as it.

    Args:
        start_image_path: Absolute path of the shot's image (from ltx_storyboard_image).
        action: What happens in the shot, as one continuous take.
        duration_seconds: Length of the clip.
        end_image_path: Optional image the clip ends on.
        style: The film's style, the same words as for the images.
        resolution: Size of the clip.
        aspect_ratio: "auto" keeps the image's shape.
        fps: Frame rate.
        camera_motion: A camera move, or none.
        model: The LTX model.
        seed: Fixed seed, to remake the same clip.
        negative_prompt: What to avoid.
        loras: The shot's LoRAs (catalog or saved), the same list as for its image.
        voice_path: Absolute path of a voice track (.wav, .mp3...). Takes no LoRA and no end
            image; duration_seconds is then ignored.

    Returns:
        The generation id of the queued clip.
    """
    if voice_path and (loras or end_image_path):
        return "A clip with a voice takes no LoRA and no end image."
    start = await _asset_id(start_image_path)
    end = await _asset_id(end_image_path) if end_image_path else None
    voice = await _asset_id(voice_path) if voice_path else None
    route, body = storyboard.clip_request(
        start,
        action=action,
        style=style,
        loras=loras or [],
        voice_asset_id=voice,
        end_asset_id=end,
        duration=duration_seconds,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        fps=fps,
        camera_motion=camera_motion,
        model=model,
        seed=seed,
        negative_prompt=negative_prompt.strip(),
    )
    return await _queue(route, body, "shot clip", _POLL)


@mcp.tool(name="ltx_storyboard_effect", title="Run a film effect on a clip", annotations=_WRITE)
async def ltx_storyboard_effect(
    video_path: str,
    effect: storyboard.Effect,
    text: str = "",
    scene: str = "",
    style: str = "",
    seconds: Annotated[float | None, Field(ge=2, le=20)] = None,
    start_seconds: Annotated[float, Field(ge=0)] = 0.0,
    azimuth: Azimuth = "to the right",
    elevation: Elevation = "same height",
    distance: Distance = "same distance",
    room_left: Annotated[float, Field(ge=0.0, le=1.0)] = 0.15,
    room_right: Annotated[float, Field(ge=0.0, le=1.0)] = 0.15,
    room_top: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0,
    room_bottom: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0,
    resolution: Literal["540p", "720p", "1080p"] = "720p",
    negative_prompt: str = "",
) -> str:
    """Queue one post-production step on a clip. Chain them by running the next on this one's output.

    Effects:
    - extend-end / extend-start: add `seconds` (2-20) after or before; `text` says what happens.
    - retake: redo `seconds` (2-10) from `start_seconds`; `text` says what happens instead.
    - camera-angle: the same moment filmed from elsewhere (azimuth, elevation, distance).
      Small moves work best; chain two for a bigger one.
    - outpaint: widen the frame; room_* is the share added on each side (0.15 left and right
      turns 16:9 into about 21:9). `text` optionally says what fills the new room.
    - clean-plate: remove people and vehicles. water-simulation: rain, a river, splashes
      (`text` describes the water). day-to-night, colorization (`text`: the colors),
      restore, deblur, decompression, refine-details.
    - upscale-4k: refine to 2160p. Run it last: extend, retake and outpaint work up to 1080p.

    IC-LoRA effects need their adapter downloaded in LTX Desktop.

    Args:
        video_path: Absolute path of the clip.
        effect: Which step to run.
        text: The effect's own words (see above).
        scene: What the shot shows; the clean-up effects keep it, extend and retake use it
            when `text` is empty.
        style: The film's style.
        seconds: Extend: seconds added. Retake: seconds redone.
        start_seconds: Retake: where the part to redo starts.
        azimuth: Camera angle: side.
        elevation: Camera angle: height.
        distance: Camera angle: distance.
        room_left: Outpaint: share of the width added on the left.
        room_right: Outpaint: share of the width added on the right.
        room_top: Outpaint: share of the height added on top.
        room_bottom: Outpaint: share of the height added at the bottom.
        resolution: Size of the result (upscale-4k always makes 2160p).
        negative_prompt: What to avoid.

    Returns:
        The generation id of the queued step.
    """
    if effect == "outpaint" and max(room_left, room_right, room_top, room_bottom) <= 0:
        return "Outpaint needs room on at least one side."
    route, body = storyboard.effect_request(
        effect,
        await _asset_id(video_path),
        scene=scene,
        style=style,
        text=text,
        seconds=seconds,
        start_seconds=start_seconds,
        angle=(azimuth, elevation, distance),
        room={"left": room_left, "right": room_right, "top": room_top, "bottom": room_bottom},
        resolution=resolution,
        negative_prompt=negative_prompt.strip(),
    )
    return await _queue(route, body, effect, _POLL)


@mcp.tool(name="ltx_storyboard_load", title="Open a film's storyboard in LTX Desktop", annotations=_WRITE)
async def ltx_storyboard_load(manifest_path: str, mode: Literal["replace", "update"] = "replace") -> str:
    """Send a film's storyboard to the app's Storyboard screen, from its manifest.

    The manifest is the film's ingredients.json with a "shots" list (see the MCP README).
    Every photo is added to the app; the storyboard is left in the app's inbox and the
    Storyboard screen asks to open it the next time it is shown or the window gets focus.
    What ltx_storyboard_run already made comes along from the state file: each shot's image
    (or its approved_image, approved), its clip and its effect runs, finished or still
    running. The manifest's effects become each shot's effect chain. From there, HDR and
    "Send to timeline" are done in the app.

    Args:
        manifest_path: Absolute path of the manifest (JSON).
        mode: "replace" opens the film in place of the app's storyboard, after asking.
            "update" only brings the runs (images, approvals, clips, effect runs and shot
            resolutions) into the storyboard already open, shot by shot, without asking:
            the words and settings changed in the app stay. Use it once the film is open.

    Returns:
        What was sent, and the shot lengths that were changed to ones the app allows
        (3, 4, 5, 6, 8 or 10 seconds).
    """
    try:
        manifest = project.load_manifest(manifest_path)
        state_file = project.state_path(manifest)
        state = project.read_state(state_file)
    except project.ManifestError as exc:
        return str(exc)
    missing = project.missing_photos(manifest)
    if missing:
        return "These photos are missing:\n" + "\n".join(f"- {photo}" for photo in missing)
    if state:
        for entry in state.values():
            if not isinstance(entry, dict):
                continue
            for job in [entry.get("image"), entry.get("clip"), *(entry.get("effects") or [])]:
                if isinstance(job, dict) and job.get("generation_id"):
                    await _refresh(job)
        project.write_state(state_file, state)
    asset_ids = {photo: await _asset_id(str(photo)) for photo in project.all_photos(manifest)}
    # A run's output is already an asset of the app; only another file (an approved_image
    # picked by hand) is added.
    made = project.run_output_assets(state)
    run_assets = {
        path: made.get(path) or await _asset_id(path) for path in project.run_paths(manifest, state)
    }
    finished = await _finished_clips(manifest, state, run_assets)
    if state:
        project.write_state(state_file, state)
    doc = project.storyboard_doc(manifest, asset_ids, state, run_assets, finished)
    await client.request("PUT", "/api/storyboard/inbox", json_body={"title": manifest.title, "doc": doc, "mode": mode})
    shots = doc["shots"]
    lines = [
        f"## Sent \"{manifest.title}\" to LTX Desktop",
        f"- {len(manifest.shots)} shots, {len(manifest.ingredients)} ingredients, {len(asset_ids)} photos",
        f"- Already made: {sum(shot['still'] is not None for shot in shots)} images "
        f"({sum(shot['approved'] for shot in shots)} approved), "
        f"{sum(shot['video'] is not None for shot in shots)} clips, "
        f"{sum(step['job'] is not None for shot in shots for step in shot['effects'])} effect runs, "
        f"{sum(shot['finished'] is not None for shot in shots)} finished clips (Send to timeline uses them)",
        "- The open Storyboard screen adds them to its shots within a few seconds."
        if mode == "update"
        else "- Open the Storyboard screen (or click the app window) and accept to replace the current one.",
    ]
    rounded = project.rounded_durations(manifest)
    if rounded:
        lines.append("- Lengths changed to ones the app allows:")
        lines.extend(f"  - {line}" for line in rounded)
    return "\n".join(lines)


async def _finished_clips(
    manifest: project.Manifest, state: dict[str, Any], run_assets: dict[str, str]
) -> dict[str, str]:
    """The finishing step's file of each shot's current clip, by shot id, added to run_assets.

    The file becomes an asset of the app once: its id is kept in the shot's state entry.
    """
    finishing = finish.read_finish_state(finish.finish_state_path(manifest.path))
    found: dict[str, str] = {}
    for shot in manifest.shots:
        entry = state.get(shot.id)
        done = finishing.get(shot.id) or {}
        if not isinstance(entry, dict) or done.get("status") != "succeeded" or not done.get("output"):
            continue
        source = finish.source_clip(entry)
        output = str(done["output"])
        if source is None or Path(str(done.get("source"))) != source or not Path(output).is_file():
            continue
        cached = entry.get("finished_asset") or {}
        if cached.get("output") != output or not cached.get("asset_id"):
            entry["finished_asset"] = {"output": output, "asset_id": await _asset_id(output)}
        run_assets[output] = str(entry["finished_asset"]["asset_id"])
        found[shot.id] = output
    return found


_BUSY = ("queued", "running", "cancelling")


async def _refresh(job: dict[str, Any]) -> str:
    """Bring one recorded run up to date from the queue; returns its status.

    A finished run records its output's path and its asset id: the app shows the asset
    the generation made, so the storyboard must name that one, not a copy of the file.
    """
    if job.get("output") and job.get("asset_id"):
        return "succeeded"
    try:
        generation = await client.request("GET", f"/api/generations/{job['generation_id']}")
    except client.BackendError:
        if job.get("output"):
            return "succeeded"
        job["status"] = "missing"
        return "missing"
    status = str(generation.get("status"))
    job["status"] = status
    if status == "succeeded":
        outputs = [output for output in generation.get("outputs") or [] if output.get("path")]
        job["output"] = outputs[0]["path"] if outputs else None
        if outputs and outputs[0].get("id"):
            job["asset_id"] = str(outputs[0]["id"])
    elif status in ("failed", "cancelled"):
        job["error"] = generation.get("error_message") or generation.get("error_code")
    return status


async def _blocked(job: dict[str, Any] | None, force: bool) -> str | None:
    """Why a run must not start again (running or done), or None to start it."""
    if job is None or force:
        return None
    status = await _refresh(job)
    if status == "succeeded":
        return "already done"
    if status in _BUSY:
        return f"still {status}"
    return None


async def _queue_job(route: str, body: dict[str, Any]) -> dict[str, Any]:
    generation = await client.request("POST", route, json_body=await _with_variant(route, body))
    return {"generation_id": generation["id"], "output": None}


async def _run_image(manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], force: bool) -> str:
    if project.shot_image_engine(manifest, shot) == project.NANO_ENGINE:
        return await _run_nano_image(manifest, shot, entry, force)
    reason = await _blocked(entry.get("image"), force)
    if reason:
        return reason
    photos = project.shot_photos(manifest, shot)
    if not photos:
        body = storyboard.text_image_body(
            shot=project.image_scene(shot),
            style=manifest.style,
            aspect_ratio=manifest.aspect_ratio,
            resolution=project.shot_image_resolution(manifest, shot),
            seed=None,
        )
        entry["image"] = await _queue_job("/api/generations/text-to-image", body)
        return "image queued (text only, no ingredient photo)"
    body = storyboard.still_body(
        [await _asset_id(str(photo)) for photo in photos],
        ingredients=project.sheet_description(manifest, shot),
        shot=project.image_scene(shot),
        style=manifest.style,
        aspect_ratio=manifest.aspect_ratio,
        resolution=project.shot_image_resolution(manifest, shot),
        strength=storyboard.DEFAULT_IMAGE_STRENGTH,
        seed=None,
        negative_prompt=shot.negative_prompt,
        show_face=shot.show_face,
    )
    entry["image"] = await _queue_job("/api/generations/ic-lora-recipes/ingredients", body)
    return f"image queued ({len(photos)} photos)"


async def _run_nano_image(
    manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], force: bool
) -> str:
    """The shot's image made by Nano Banana at 4K from its photos and words, outside the queue."""
    image = entry.get("image") or {}
    if image.get("engine") == project.NANO_ENGINE and image.get("output") and not force:
        return f"already done ({image['output']})"
    path = await nano_banana.make_image(manifest, shot, approved=None)
    entry["image"] = {
        "engine": project.NANO_ENGINE,
        "generation_id": None,
        "output": str(path),
        "asset_id": await _asset_id(str(path)),
        "status": "succeeded",
    }
    return f"image made by Nano Banana 4K: {path}"


async def _run_image_4k(manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], force: bool) -> str:
    """The approved image again at 4K (same framing and light, real detail), for the clip."""
    approved = entry.get("approved_image")
    if not approved:
        return "skipped: no approved_image in the state file yet"
    image = entry.get("image") or {}
    if image.get("engine") == project.NANO_ENGINE and image.get("output") == approved:
        return "skipped: the approved image is already a Nano Banana 4K image"
    if _image_4k_current(shot, entry) and not force:
        return f"already done ({entry['image_4k']['output']})"
    path = await nano_banana.make_image(manifest, shot, approved=Path(str(approved)))
    variant = project.image_4k_variant(shot)
    entry["image_4k"] = {
        "from": str(approved),
        "output": str(path),
        "asset_id": await _asset_id(str(path)),
        "variant": variant,
    }
    return f"4K image made{_VARIANT_NOTES[variant]}: {path}"


_VARIANT_NOTES = {"plain": "", "face_to_camera": " (face turned to the camera)", "match_face": " (face matched to the photos)"}


_image_4k_current = project.image_4k_current


def _image_4k_asset(shot: project.Shot, entry: dict[str, Any]) -> str | None:
    """The 4K version of the approved image, while it is the one approved and made as asked."""
    done = entry.get("image_4k") or {}
    if done.get("asset_id") and _image_4k_current(shot, entry):
        return str(done["asset_id"])
    return None


async def _run_clip(manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], force: bool) -> str:
    approved = entry.get("approved_image")
    if not approved:
        return "skipped: no approved_image in the state file yet"
    reason = await _blocked(entry.get("clip"), force)
    if reason:
        return reason
    # The approved image is usually the image run's own output: name that asset, not a copy.
    image = entry.get("image") or {}
    start = (
        str(image["asset_id"])
        if image.get("asset_id") and image.get("output") == approved
        else await _asset_id(str(approved))
    )
    if shot.clip_from_ingredients:
        return await _run_ingredients_clip(manifest, shot, entry, start)
    four_k = _image_4k_asset(shot, entry)
    route, body = storyboard.clip_request(
        four_k or start,
        action=shot.motion or shot.description,
        style=manifest.style,
        duration=shot.duration,
        resolution=project.shot_resolution(manifest, shot),
        aspect_ratio=manifest.aspect_ratio,
        fps=24,
        camera_motion=shot.camera_motion,
        model=project.shot_clip_model(manifest, shot),
        seed=None,
        negative_prompt=shot.negative_prompt,
    )
    entry["clip"] = await _queue_job(route, body)
    return f"clip queued ({shot.duration} s{', from the 4K image' if four_k else ''})"


async def _run_ingredients_clip(
    manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], start: str
) -> str:
    """An Ingredients clip, as the app's "Clip from the ingredients": the photos, then the image."""
    photos = [await _asset_id(str(photo)) for photo in project.shot_photos(manifest, shot)]
    panels = [asset for asset in photos if asset != start][: storyboard.MAX_INGREDIENT_IMAGES - 1] + [start]
    if len(panels) < 2:
        return "skipped: a clip from the ingredients needs the shot's photos"
    body = storyboard.still_body(
        panels,
        ingredients=project.sheet_description(manifest, shot),
        shot=" ".join(part for part in (project.image_scene(shot), shot.motion) if part),
        style=manifest.style,
        aspect_ratio=manifest.aspect_ratio,
        resolution=project.shot_image_resolution(manifest, shot),
        strength=storyboard.DEFAULT_IMAGE_STRENGTH,
        seed=None,
        negative_prompt=shot.negative_prompt,
        show_face=shot.show_face,
    )
    body["params"].update(output="video", duration=shot.duration)
    entry["clip"] = await _queue_job("/api/generations/ic-lora-recipes/ingredients", body)
    return f"clip queued from the ingredients ({len(panels)} images, {shot.duration} s)"


async def _run_effect(manifest: project.Manifest, shot: project.Shot, entry: dict[str, Any], force: bool) -> str:
    """Queue the shot's next effect: each one runs on the previous one's result."""
    if not shot.effects:
        return "no effects in the manifest"
    if force:
        entry["effects"] = []
    jobs: list[dict[str, Any]] = entry.setdefault("effects", [])
    if jobs:
        status = await _refresh(jobs[-1])
        if status in _BUSY:
            return f"effect {len(jobs)} ({jobs[-1]['effect']}) still {status}"
        if status != "succeeded":
            jobs.pop()
    if len(jobs) >= len(shot.effects):
        return "all effects done"
    source = jobs[-1]["output"] if jobs else (entry.get("clip") or {}).get("output")
    if not source:
        if not jobs and entry.get("clip"):
            await _refresh(entry["clip"])
            source = entry["clip"].get("output")
        if not source:
            return "skipped: the clip is not done yet"
    step = shot.effects[len(jobs)]
    arguments = project.effect_arguments(step, manifest, shot)
    if step["effect"] == "outpaint" and max(arguments["room"].values()) <= 0:
        return "skipped: outpaint needs room on at least one side"
    route, body = storyboard.effect_request(step["effect"], await _asset_id(str(source)), **arguments)
    jobs.append({"effect": step["effect"], **await _queue_job(route, body)})
    return f"effect {len(jobs)}/{len(shot.effects)} queued ({step['effect']})"


_STEPS = {"images": _run_image, "image4k": _run_image_4k, "clips": _run_clip, "effects": _run_effect}
# Nano Banana images run this many at a time (each takes 30 to 60 s at Gemini).
_NANO_AT_ONCE = 4


@mcp.tool(name="ltx_storyboard_run", title="Queue one step of a film's shots", annotations=_WRITE)
async def ltx_storyboard_run(
    manifest_path: str,
    step: Literal["images", "image4k", "clips", "effects", "finish"],
    shots: str | None = None,
    force: bool = False,
) -> str:
    """Queue one step for the film's shots, and remember each run in <name>.state.json.

    - images: each shot's image, with its ingredients' photos (text only when it has none).
      With "image_engine": "nano-banana-4k" (the film's or the shot's), Nano Banana makes it
      at 4K from the photos and the words, outside LTX Desktop (Gemini; about 0.24 USD and
      30 to 60 s each, four at a time): it is done when the call returns.
    - image4k: Nano Banana remakes each shot's approved image at 4K, same framing and light,
      with real photographic detail, into <name>.images/. The clips then start from it while
      that image stays approved. Worth it for 1440p and 2160p clips. A shot with
      "face_to_camera": true gets one change: the person's face turned three-quarters toward
      the camera, matching the ingredients' face photos. Use it when the face appears during
      the clip but the image hides it: the clip would invent a face. "match_face": true keeps
      the pose, expression and light but gives the person the photos' face: for an image whose
      face is someone else's. The clip keeps the face of its first frame.
    - clips: each shot's clip, from the image set as "approved_image" in the state file.
    - effects: the next effect of each shot's "effects" list, on the previous result. Call
      again after ltx_storyboard_collect to queue the following one.
    - finish: on this computer, not in LTX Desktop: each shot's final clip (its last effect,
      never the upscale-4k one) gets x2 size, RIFE x2 frames and an HDR10 HEVC encode, into
      <name>.finish/. A worker process does the shots one by one while the LTX queue is idle,
      and writes their progress to <name>.finish.json. The manifest's optional "finish" object
      sets interpolate, upscale (1 or 2), hdr10, model, rife_model, crf and grain (0-20).
      "model": "seedvr2-7b" upscales with SeedVR2: real 4K detail, about 22 min per 6 s on an
      RTX 5090; a 1088p clip is its best start, and a 2160p one is halved first. The default,
      Real-ESRGAN, is fast but soft, and leaves clips past 1080p at their size.

    A shot whose step is running or done is left alone, unless force is true.

    Args:
        manifest_path: Absolute path of the film's manifest.
        step: Which step to queue.
        shots: "02-05" (a range), "03", "02,07", or None for every shot.
        force: Queue again even when running or done (effects start over from the first).

    Returns:
        One line per shot: queued, or why not. Then call ltx_storyboard_collect.
    """
    try:
        manifest = project.load_manifest(manifest_path)
        chosen = project.select_shots(manifest, shots)
        state_file = project.state_path(manifest)
        state = project.read_state(state_file)
    except project.ManifestError as exc:
        return str(exc)
    if step == "finish":
        return _queue_finish(manifest, chosen, state, force)
    run = _STEPS[step]
    lines = [f"## {step} ({len(chosen)} shots)"]
    if step in ("images", "image4k"):
        # Nano Banana images take a minute each: several at once, the state written as each ends.
        gate = asyncio.Semaphore(_NANO_AT_ONCE)

        async def one(shot: project.Shot) -> str:
            async with gate:
                entry = state.setdefault(shot.id, {})
                try:
                    return await run(manifest, shot, entry, force)
                except (client.BackendError, nano_banana.NanoBananaError, OSError, subprocess.CalledProcessError) as exc:
                    return f"refused: {exc}"
                finally:
                    project.write_state(state_file, state)

        outcomes = await asyncio.gather(*(one(shot) for shot in chosen))
        lines.extend(f"- {shot.id}: {outcome}" for shot, outcome in zip(chosen, outcomes))
        lines.append(f"State: {state_file}")
        return "\n".join(lines)
    for shot in chosen:
        entry = state.setdefault(shot.id, {})
        try:
            outcome = await run(manifest, shot, entry, force)
        except client.BackendError as exc:
            outcome = f"refused: {exc}"
        finally:
            project.write_state(state_file, state)
        lines.append(f"- {shot.id}: {outcome}")
    lines.append(f"State: {state_file}")
    return "\n".join(lines)


def _queue_finish(
    manifest: project.Manifest, chosen: list[project.Shot], state: dict[str, Any], force: bool
) -> str:
    """Mark the shots to finish and start the worker unless one is already at work."""
    try:
        finish.find_tools(finish.manifest_settings(manifest.path))
    except (finish.FinishError, OSError, ValueError) as exc:
        return f"The finishing step cannot run: {exc}"
    finish_file = finish.finish_state_path(manifest.path)
    finishing = finish.read_finish_state(finish_file)
    lines = [f"## finish ({len(chosen)} shots)"]
    queued = 0
    for shot in chosen:
        source = finish.source_clip(state.get(shot.id) or {})
        previous = finishing.get(shot.id) or {}
        if source is None:
            lines.append(f"- {shot.id}: skipped: no clip yet")
        elif previous.get("status") in ("queued", "running") and not force:
            lines.append(f"- {shot.id}: already {previous['status']}")
        elif previous.get("status") == "succeeded" and previous.get("source") == str(source) and not force:
            lines.append(f"- {shot.id}: already done ({previous.get('output')})")
        else:
            finishing[shot.id] = {"status": "queued", "source": str(source), "output": None, "error": None}
            queued += 1
            lines.append(f"- {shot.id}: queued ({source.name})")
    finish.write_finish_state(finish_file, finishing)
    waiting = any(entry.get("status") == "queued" for entry in finishing.values())
    if waiting and not finish.worker_alive(finishing, finish.finish_dir(manifest.path)):
        finish.start_worker(manifest.path)
        lines.append("Worker started: it waits while LTX Desktop is generating.")
    elif queued:
        lines.append("The worker already at work takes these after its current shot.")
    lines.append(f"Progress: {finish_file} (ltx_storyboard_collect reports it). Files: {finish.finish_dir(manifest.path)}")
    return "\n".join(lines)


@mcp.tool(name="ltx_storyboard_collect", title="Collect the results of a film's runs", annotations=_WRITE)
async def ltx_storyboard_collect(manifest_path: str) -> str:
    """Ask the queue about every run in the film's state file and write down the results.

    Set a shot's "approved_image" in the state file (usually its image output) before
    running the clips.

    Args:
        manifest_path: Absolute path of the film's manifest.

    Returns:
        Per shot: each run's status, its output path once done, or its error.
    """
    try:
        manifest = project.load_manifest(manifest_path)
        state_file = project.state_path(manifest)
        state = project.read_state(state_file)
    except project.ManifestError as exc:
        return str(exc)
    lines = ["## Storyboard runs"]
    for shot in manifest.shots:
        entry = state.get(shot.id)
        if not entry:
            continue
        jobs = [("image", entry.get("image")), ("clip", entry.get("clip"))]
        jobs += [(f"effect {index + 1} {job.get('effect')}", job) for index, job in enumerate(entry.get("effects") or [])]
        parts = []
        for name, job in jobs:
            if not job:
                continue
            status = await _refresh(job)
            detail = job.get("output") if status == "succeeded" else job.get("error")
            parts.append(f"  - {name}: {status}" + (f" ({detail})" if detail else ""))
        four_k = entry.get("image_4k") or {}
        if four_k.get("output"):
            if four_k.get("from") != str(entry.get("approved_image")):
                note = " (from an image no longer approved)"
            elif not _image_4k_current(shot, entry):
                note = " (made before face_to_camera or match_face changed: run image4k again)"
            else:
                note = _VARIANT_NOTES[project.image_4k_variant(shot)]
            parts.append(f"  - 4K image: {four_k['output']}{note}")
        if entry.get("image", {}).get("output") and not entry.get("approved_image"):
            parts.append("  - no approved_image yet")
        lines.append(f"- {shot.id}")
        lines.extend(parts)
    project.write_state(state_file, state)
    finishing = finish.read_finish_state(finish.finish_state_path(manifest.path))
    if finishing:
        lines.append("## Finish")
        for shot_id, job in sorted(finishing.items()):
            detail = job.get("output") if job.get("status") == "succeeded" else job.get("error")
            took = f", {job['minutes']} min" if job.get("minutes") is not None else ""
            lines.append(f"- {shot_id}: {job.get('status')}{took}" + (f" ({detail})" if detail else ""))
    if len(lines) == 1:
        return "Nothing has run yet: call ltx_storyboard_run first."
    lines.append(f"State: {state_file}")
    return "\n".join(lines)


@mcp.tool(
    name="ltx_queue_status",
    title="Check queued generations",
    annotations=ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    ),
)
async def ltx_queue_status(
    generation_ids: list[str] | None = None, response_format: ResponseFormat = "markdown"
) -> str:
    """Report queued generations: status, error, and output paths once they succeeded.

    Without ids, lists what is running and waiting in the queue (from the app too).

    Args:
        generation_ids: The ids the storyboard tools returned.
        response_format: "markdown" (default) or "json".

    Returns:
        One entry per generation.
    """
    if not generation_ids:
        snapshot = await client.request("GET", "/api/generation-queue")
        rows = []
        for group in ("active", "queued"):
            for entry in snapshot.get(group) or []:
                generation = entry.get("generation") or {}
                progress = entry.get("progress") or {}
                rows.append(
                    {
                        "generation_id": generation.get("id"),
                        "feature": generation.get("feature"),
                        "status": generation.get("status"),
                        "progress_percent": progress.get("progress"),
                    }
                )
        if response_format == "json":
            return json.dumps(rows, indent=2, ensure_ascii=False)
        if not rows:
            return "The queue is empty."
        return "\n".join(
            [f"## Queue ({len(rows)})"]
            + [
                f"- {row['generation_id']} {row['feature']}: {row['status']}"
                + (f" {row['progress_percent']}%" if row["progress_percent"] is not None else "")
                for row in rows
            ]
        )

    results = []
    for generation_id in generation_ids:
        generation = await client.request("GET", f"/api/generations/{generation_id}")
        results.append(
            {
                "generation_id": generation_id,
                "feature": generation.get("feature"),
                "status": generation.get("status"),
                "error": generation.get("error_message") or generation.get("error_code"),
                "outputs": [
                    output.get("path") for output in generation.get("outputs") or [] if output.get("path")
                ],
            }
        )
    if response_format == "json":
        return json.dumps(results, indent=2, ensure_ascii=False)
    lines = []
    for row in results:
        line = f"- {row['generation_id']} {row['feature']}: **{row['status']}**"
        if row["error"]:
            line += f" ({row['error']})"
        lines.append(line)
        lines.extend(f"  - output: {path}" for path in row["outputs"])
    return "\n".join(lines)


@mcp.tool(
    name="ltx_queue_cancel",
    title="Cancel a queued generation",
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
    ),
)
async def ltx_queue_cancel(generation_id: str) -> str:
    """Cancel a queued or running generation (one the storyboard tools returned).

    Args:
        generation_id: The id to cancel.

    Returns:
        Its status after the request.
    """
    generation = await client.request("POST", f"/api/generations/{generation_id}/cancel")
    return f"{generation_id}: {generation.get('status', 'cancel requested')}."


def main() -> None:
    """Entry point: serve over stdio, the transport local MCP clients expect."""
    mcp.run()
