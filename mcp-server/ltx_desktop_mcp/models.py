"""Shared parameter types. Values mirror the backend Literals in backend/api_types.py."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

AspectRatio = Literal["21:9", "16:9", "3:2", "4:3", "1:1", "4:5", "9:16"]
Resolution = Literal["270p", "360p", "540p", "720p", "1080p", "1088p", "1440p", "2160p"]
Fps = Literal[24, 25, 48, 50]
ResponseFormat = Literal["markdown", "json"]

Prompt = Annotated[
    str,
    Field(
        description="What to generate, e.g. 'a lighthouse keeper climbing stairs at dawn'.",
        min_length=1,
        max_length=2000,
    ),
]

DurationSeconds = Annotated[
    int | None,
    Field(
        description=(
            "Clip length in seconds. Null asks the model to pick one (text- and "
            "image-to-video only, and only when the DurationHead weights are present). "
            "Audio-to-video takes its length from the audio track instead."
        ),
        ge=1,
        le=20,
    ),
]

Seed = Annotated[int | None, Field(description="Fixed seed for a reproducible run.", ge=0)]

NegativePrompt = Annotated[
    str | None,
    Field(description="What to avoid. Omit to use the backend default.", max_length=2000),
]

ImagePath = Annotated[
    str | None,
    Field(description="Absolute path to a first-frame image. Makes this image-to-video."),
]

AudioPath = Annotated[
    str | None,
    Field(
        description=(
            "Absolute path to a .wav/.flac/.ogg/.mp3/.aac/.m4a track. Makes this "
            "audio-to-video, which synchronises motion (including lip movement for "
            "speech) to the audio. Validated by file header, not by extension."
        )
    ),
]


# CrossView accepts only these phrasings; anything else silently degrades the result.
# Enumerating them means the caller cannot get the wording wrong.
Azimuth = Literal[
    "same angle",
    "slightly to the left",
    "slightly to the right",
    "to the left",
    "to the right",
    "far to the left",
    "far to the right",
]
Elevation = Literal["lower", "same height", "higher"]
Distance = Literal["closer", "same distance", "further"]

LoraStrength = Annotated[
    float,
    Field(
        description=(
            "Adapter weight. The backend rejects anything above 2.0. The catalogue "
            "default of 1.5 preserves the scene well but moves the camera only "
            "slightly; raise it when the requested angle barely lands."
        ),
        ge=0.0,
        le=2.0,
    ),
]


class StoryboardLora(BaseModel):
    """A LoRA of a storyboard shot, as the app's Storyboard screen holds it."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["catalog", "custom"] = Field(
        description="'catalog' for an LTX catalog LoRA (ltx_list_loras), 'custom' for a saved one."
    )
    id: str = Field(description="Its catalog id, or the saved LoRA's id.", min_length=1)
    scale: float = Field(default=1.0, ge=0.0, le=4.0)
    on_image: bool = Field(
        default=False,
        description="Also shapes the shot's image (a style LoRA). Camera-move LoRAs: leave false.",
    )
    trigger: str = Field(default="", description="Words it was trained on; added to the prompt.")
