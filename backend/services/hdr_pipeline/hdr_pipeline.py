"""HDR pipeline protocol definitions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ltx_pipelines.utils.types import OffloadMode
    import torch


class HdrPipeline(Protocol):
    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: "torch.device",
        streaming_prefetch_count: int | None,
        *,
        offload_mode: "OffloadMode",
        hdr_lora_path: str,
        scene_embeddings_path: str,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
    ) -> "HdrPipeline": ...

    def convert(
        self,
        source_path: str,
        output_path: str,
        *,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        conditioning_strength: float = 1.0,
        high_quality: bool = False,
    ) -> str: ...
