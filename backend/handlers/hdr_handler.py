"""SDR to HDR conversion of an already-generated clip."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from _routes._errors import HTTPError
from api_types import HdrConvertCompleteResponse, HdrConvertRequest, HdrConvertResponse
from handlers.base import StateHandlerBase
from handlers.generation_handler import GenerationHandler
from handlers.outputs_handler import write_generation_sidecar
from services.hdr_pipeline.ltx_hdr_pipeline import exr_dir_for
from handlers.pipelines_handler import PipelinesHandler
from services.interfaces import VideoProcessor
from state.app_state_types import AppState

if TYPE_CHECKING:
    from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)


class HdrHandler(StateHandlerBase):
    """Runs the HDR IC-LoRA over a finished clip.

    Unlike generation this takes no prompt -- the adapter ships its own scene embeddings
    and the source video is the only conditioning.
    """

    def __init__(
        self,
        state: AppState,
        lock: RLock,
        generation_handler: GenerationHandler,
        pipelines_handler: PipelinesHandler,
        video_processor: VideoProcessor,
        config: "RuntimeConfig",
    ) -> None:
        super().__init__(state, lock, config)
        self._generation = generation_handler
        self._pipelines = pipelines_handler
        self._video_processor = video_processor

    def convert(self, req: HdrConvertRequest) -> HdrConvertResponse:
        source = Path(req.video_path)
        if not source.is_file():
            raise HTTPError(400, f"Video not found: {req.video_path}")

        cap = self._video_processor.open_video(str(source))
        try:
            info = self._video_processor.get_video_info(cap)
        finally:
            self._video_processor.release(cap)
        width, height = int(info["width"]), int(info["height"])
        frames, fps = int(info["frame_count"]), float(info["fps"]) or 24.0

        output_path = (
            self.config.outputs_dir
            / f"hdr_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.mp4"
        )

        generation_id = uuid.uuid4().hex
        with self._generation.reserved_generation_start():
            self._convert_on_gpu(req, source, output_path, width, height, frames, fps, generation_id)

        # Provenance, as for every other render, or the file never reaches a project.
        write_generation_sidecar(str(output_path), self._provenance(width, height, fps, source))
        self._generation.complete_generation(str(output_path))
        logger.info("[hdr] Done %s (generation %s)", output_path.name, generation_id)

        return HdrConvertCompleteResponse(
            status="complete",
            video_path=str(output_path),
            # The encoder derives this from the master's stem; mirrored rather than
            # returned by it, so a change there must be reflected in exr_dir_for.
            exr_dir=str(exr_dir_for(output_path)),
        )

    def _convert_on_gpu(
        self,
        req: HdrConvertRequest,
        source: Path,
        output_path: Path,
        width: int,
        height: int,
        frames: int,
        fps: float,
        generation_id: str,
    ) -> None:
        try:
            # Loading first is what claims the GPU slot; start_generation() refuses
            # to run without one.
            hdr_state = self._pipelines.load_hdr_pipeline()
            self._generation.start_generation(generation_id)
            self._generation.update_progress("inference", 15, 0, 1)
            logger.info("[hdr] Converting %s (%dx%d, %d frames)", source.name, width, height, frames)

            hdr_state.pipeline.convert(
                source_path=str(source),
                output_path=str(output_path),
                seed=req.seed,
                height=height,
                width=width,
                num_frames=frames,
                frame_rate=fps,
                conditioning_strength=req.conditioning_strength,
                high_quality=req.high_quality,
            )
        except HTTPError:
            raise
        except Exception as exc:
            self._generation.fail_generation(str(exc))
            raise HTTPError(500, f"HDR conversion failed: {exc}") from exc
        self._generation.update_progress("complete", 100, 1, 1)

    def _provenance(self, width: int, height: int, fps: float, source: Path):
        from api_types import OutputGenerationParams

        return OutputGenerationParams(
            mode="ic-lora",
            # No prompt exists for this path; naming the source is the only honest
            # description of what produced the file.
            prompt=f"HDR conversion of {source.name}",
            model="ltx-2.3-22b-ic-lora-hdr",
            resolution=f"{width}x{height}",
            aspect_ratio="source",
            fps=int(round(fps)),
            audio=False,
            camera_motion="none",
        )
