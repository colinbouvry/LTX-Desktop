"""The Storyboard's finishing step: RIFE, Real-ESRGAN and an HDR10 encode of a finished clip.

Like HDR it runs outside the queue, one clip at a time. It holds the GPU slot so no
generation starts meanwhile, and drops the resident LTX model first: the ncnn tools need the
VRAM it holds.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from _routes._errors import HTTPError
from api_types import StoryboardFinishRequest, StoryboardFinishResponse
from handlers.base import StateHandlerBase
from services import finish_pipeline
from state.app_state_types import AppState

if TYPE_CHECKING:
    from handlers.generation_handler import GenerationHandler
    from handlers.pipelines_handler import PipelinesHandler
    from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)


class StoryboardFinishHandler(StateHandlerBase):
    def __init__(
        self,
        state: AppState,
        lock: RLock,
        generation_handler: GenerationHandler,
        pipelines_handler: PipelinesHandler,
        config: RuntimeConfig,
    ) -> None:
        super().__init__(state, lock, config)
        self._generation = generation_handler
        self._pipelines = pipelines_handler

    def finish(self, req: StoryboardFinishRequest) -> StoryboardFinishResponse:
        source = Path(req.video_path)
        if not source.is_file():
            raise HTTPError(400, f"Video not found: {req.video_path}")
        try:
            tools = finish_pipeline.find_tools()
        except finish_pipeline.FinishToolsMissingError as exc:
            raise HTTPError(409, str(exc), code="FINISH_TOOLS_MISSING") from exc
        settings = finish_pipeline.FinishSettings(
            interpolate=req.interpolate, upscale=req.upscale, hdr10=req.hdr10, model=req.model, grain=req.grain
        )
        stamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        dest = self.config.outputs_dir / f"finish_{stamp}.mp4"
        log = self.config.outputs_dir / "finish.log"
        with self._generation.reserved_generation_start():
            # The ncnn tools run on the same card: give them the VRAM the LTX model holds.
            self._pipelines.evict_resident_pipeline()
            logger.info("[finish] %s -> %s", source.name, dest.name)
            try:
                finished = finish_pipeline.finish_clip(source, dest, settings, tools, log)
            except finish_pipeline.FinishFailedError as exc:
                raise HTTPError(500, f"Finishing failed: {exc}", code="FINISH_FAILED") from exc
        logger.info("[finish] Done %s (%dx%d @ %g fps)", dest.name, finished.width, finished.height, finished.fps)
        return StoryboardFinishResponse(
            status="complete",
            video_path=str(finished.path),
            width=finished.width,
            height=finished.height,
            fps=finished.fps,
        )
