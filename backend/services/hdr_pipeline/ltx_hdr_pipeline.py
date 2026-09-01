"""SDR to HDR conversion via the HDR IC-LoRA.

Takes a finished SDR clip and re-renders it in HDR. Unlike every other pipeline here it
consumes no prompt: the adapter ships its own scene embeddings, and the source video is
the only conditioning.

Output is two things from one pass -- an HLG BT.2020 master, and a directory of EXR
frames beside it. The app's normal encoder writes 8-bit yuv420p, which would flatten the
result back to SDR, so this path must not reuse it.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

import torch

from services.ltx_pipeline_common import auto_tiling_config, build_model_paths, offload_mode_for_prefetch_count
from services.patches import sage_attention_gate

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ltx_pipelines.utils.media_io.color_config import HDRColorSpace


def to_encoder_working_space(frames: "torch.Tensor", color_space: "HDRColorSpace") -> "torch.Tensor":
    """Compress linear HDR frames into the signal the HDR encode sink expects.

    ``HDRICLoraPipeline`` returns *linear* HDR (``[0, inf)``), but ``encode_video``
    documents its HDR input as the compressed working-space signal in ``[0, 1]`` and
    decompresses it again for both the HLG master and the EXRs. Passing linear data
    straight through produces a black clip carrying correct HDR tags -- mid-grey 0.18
    lands at 0.011 and everything above 1.0 saturates -- so compress with the very curve
    the sink will invert. That curve is ``color_space.transfer`` (ACEScct for every
    member today), *not* the LogC3 the pipeline decoded with.
    """
    return color_space.transfer.compress(frames)


class LTXHdrPipeline:
    """Wraps ``HDRICLoraPipeline``."""

    pipeline_kind: ClassVar[Literal["hdr"]] = "hdr"

    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        *,
        hdr_lora_path: str,
        scene_embeddings_path: str,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
    ) -> "LTXHdrPipeline":
        return LTXHdrPipeline(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            upsampler_path=upsampler_path,
            device=device,
            streaming_prefetch_count=streaming_prefetch_count,
            hdr_lora_path=hdr_lora_path,
            scene_embeddings_path=scene_embeddings_path,
            video_vae_path=video_vae_path,
            audio_vae_path=audio_vae_path,
        )

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        *,
        hdr_lora_path: str,
        scene_embeddings_path: str,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
    ) -> None:
        from ltx_pipelines.hdr_ic_lora import HDRICLoraPipeline

        self._device = device
        self.pipeline = HDRICLoraPipeline(
            model_paths=build_model_paths(
                checkpoint_path,
                gemma_root,
                video_vae_path=video_vae_path,
                audio_vae_path=audio_vae_path,
            ),
            spatial_upsampler_path=upsampler_path,
            hdr_lora=hdr_lora_path,
            text_embeddings_path=scene_embeddings_path,
            device=device,
            offload_mode=offload_mode_for_prefetch_count(streaming_prefetch_count, device),
        )

        # The scene embeddings are the pipeline's only conditioning. Reading them back
        # here costs nothing and turns a corrupt load into an immediate, named failure
        # rather than five minutes of denoising that ends in an all-NaN clip.
        video_context, _ = self.pipeline.text_embeddings
        if not bool(torch.isfinite(video_context).all()):
            raise RuntimeError(
                f"HDR scene embeddings loaded as non-finite from {scene_embeddings_path}"
            )
        logger.info(
            "[hdr] scene embeddings: shape=%s dtype=%s absmax=%.4f",
            tuple(video_context.shape), video_context.dtype,
            float(video_context.abs().max()),
        )

    @torch.inference_mode()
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
    ) -> str:
        """Convert ``source_path`` to HDR, writing an HLG master to ``output_path``.

        Returns the master's path; EXR frames land in a sibling directory the encoder
        names after it.
        """
        from ltx_pipelines.utils.media_io import encode_video
        from ltx_pipelines.utils.media_io.color_config import HDRColorSpace

        if self._device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            logger.info(
                "[hdr] VRAM before inference: free=%.1f GiB / %.1f GiB (reserved=%.1f)",
                free / 1024**3, total / 1024**3,
                torch.cuda.memory_reserved() / 1024**3,
            )

        # SageAttention's INT8 kernel computes this pipeline entirely to NaN -- measured
        # 12288000/12288000 non-finite on a 512x320/25-frame clip, versus a correct
        # linear signal (max 55.08) with it off and everything else held identical. Its
        # dispatch wrapper only falls back on an exception, so a wrong result passes
        # silently and encodes into a correctly tagged black clip.
        with sage_attention_gate.disabled():
            frames = self.pipeline(
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                video_conditioning=[(source_path, conditioning_strength)],
                tiling_config=auto_tiling_config(),
                high_quality_hdr=high_quality,
            )

        # A degenerate result must not reach the encoder. NaN or an all-zero signal both
        # encode into a small, perfectly well-tagged HDR file that no downstream check
        # flags -- the failure only shows up as a black clip in the timeline. Fail loudly
        # instead, and log the range so the next diagnosis starts from data.
        finite = frames[torch.isfinite(frames)]
        n_bad = int(frames.numel() - finite.numel())
        if n_bad or finite.numel() == 0:
            raise RuntimeError(
                f"HDR pipeline returned {n_bad}/{frames.numel()} non-finite values; "
                "refusing to encode a black clip"
            )
        peak = float(finite.max())
        logger.info(
            "[hdr] linear signal: min=%.4f max=%.4f mean=%.4f",
            float(finite.min()), peak, float(finite.mean()),
        )
        if peak <= 0.0:
            raise RuntimeError("HDR pipeline returned an all-zero signal; refusing to encode")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        # Rec.709 scene-linear: the source is an SDR Rec.709 clip, so tagging the EXRs
        # with a wider working space would claim primaries the signal never had.
        color_space = HDRColorSpace.SRGB_LINEAR

        compressed = to_encoder_working_space(frames, color_space)

        # Passing color_space is what switches the encoder off its 8-bit SDR default.
        encode_video(
            video=compressed,
            fps=int(frame_rate),
            audio=None,
            output_path=output_path,
            video_chunks_number=1,
            color_space=color_space,
        )
        if not os.path.exists(output_path):
            raise RuntimeError(f"HDR encode produced no file at {output_path}")
        return output_path
