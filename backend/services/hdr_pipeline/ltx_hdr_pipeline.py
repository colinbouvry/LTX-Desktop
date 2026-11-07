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

from services.ltx_pipeline_common import build_model_paths
from services.patches import sage_attention_gate

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ltx_pipelines.utils.media_io.color_config import EXRColorSpace
    from ltx_pipelines.utils.types import OffloadMode


def exr_color_space() -> "EXRColorSpace":
    """Rec.709 scene-linear: the source is an SDR Rec.709 clip, so tagging the EXRs with
    a wider working space would claim primaries the signal never had."""
    from ltx_pipelines.utils.media_io.color_config import EXRColorSpace

    return EXRColorSpace.SRGB_LINEAR


def exr_dir_for(output_path: Path) -> Path:
    """Where the encoder puts the EXR frames: ``<stem>_<colour space>_exr`` beside the master."""
    return output_path.with_name(f"{output_path.stem}_{exr_color_space().value}_exr")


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
        offload_mode: "OffloadMode",
        hdr_lora_path: str,
        scene_embeddings_path: str,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
    ) -> "LTXHdrPipeline":
        # The one-stage HDR pipeline has no upsampler and does not stream by prefetch
        # count; the handler resolves the offload mode, as for every other pipeline.
        del upsampler_path, streaming_prefetch_count
        return LTXHdrPipeline(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            device=device,
            offload_mode=offload_mode,
            hdr_lora_path=hdr_lora_path,
            scene_embeddings_path=scene_embeddings_path,
            video_vae_path=video_vae_path,
            audio_vae_path=audio_vae_path,
        )

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str | None,
        device: torch.device,
        *,
        offload_mode: "OffloadMode",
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
            hdr_lora=hdr_lora_path,
            text_embeddings_path=scene_embeddings_path,
            device=device,
            offload_mode=offload_mode,
        )

        # The scene embeddings are the pipeline's only conditioning. Reading them back
        # here costs nothing and turns a corrupt load into an immediate, named failure
        # rather than five minutes of denoising that ends in an all-NaN clip.
        video_context = self.pipeline.video_context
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

        Returns the master's path; EXR frames land in the sibling directory
        ``exr_dir_for`` names. The pipeline reads size, length and rate from the file
        itself, so the probed values here only serve the log.
        """
        from ltx_pipelines.utils.media_io import VideoInput, encode_video

        if self._device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            logger.info(
                "[hdr] VRAM before inference: free=%.1f GiB / %.1f GiB (reserved=%.1f)",
                free / 1024**3, total / 1024**3,
                torch.cuda.memory_reserved() / 1024**3,
            )
        logger.info("[hdr] source %dx%d, %d frames @ %.3f fps", width, height, num_frames, frame_rate)

        # SageAttention's INT8 kernel computes this pipeline entirely to NaN -- measured
        # 12288000/12288000 non-finite on a 512x320/25-frame clip, versus a correct
        # signal with it off and everything else held identical. Its dispatch wrapper
        # only falls back on an exception, so a wrong result passes silently and encodes
        # into a correctly tagged black clip.
        with sage_attention_gate.disabled():
            # An app render is display-referred sRGB, hence gamma_encoded.
            acescct, fps = self.pipeline(
                video=VideoInput(Path(source_path), gamma_encoded=True),
                seed=seed,
                conditioning_strength=conditioning_strength,
                high_quality_hdr=high_quality,
            )

        # A degenerate result must not reach the encoder. NaN or a flat signal both
        # encode into a small, perfectly well-tagged HDR file that no downstream check
        # flags -- the failure only shows up as a black clip in the timeline. Fail loudly
        # instead, and log the range so the next diagnosis starts from data. The signal
        # is ACEScct in [0, 1], already the form the encode sink expects.
        finite = acescct[torch.isfinite(acescct)]
        n_bad = int(acescct.numel() - finite.numel())
        if n_bad or finite.numel() == 0:
            raise RuntimeError(
                f"HDR pipeline returned {n_bad}/{acescct.numel()} non-finite values; "
                "refusing to encode a black clip"
            )
        low, high = float(finite.min()), float(finite.max())
        logger.info("[hdr] ACEScct signal: min=%.4f max=%.4f mean=%.4f", low, high, float(finite.mean()))
        if high - low < 1e-4:
            raise RuntimeError("HDR pipeline returned a flat signal; refusing to encode")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        # Passing color_space is what switches the encoder off its 8-bit SDR default.
        encode_video(
            video=acescct,
            fps=round(fps),
            audio=None,
            output_path=output_path,
            video_chunks_number=1,
            color_space=exr_color_space(),
        )
        if not os.path.exists(output_path):
            raise RuntimeError(f"HDR encode produced no file at {output_path}")
        return output_path
