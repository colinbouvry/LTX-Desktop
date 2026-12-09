"""Queued image-to-video run with several LoRAs stacked (catalog recipes and custom LoRAs)."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from api_types import LoraEntry
from services.features.multi_lora import lora_entries_of_spec, wrap_prompt_for_loras
from services.features.video.image_to_video import AssetResolver, ImageToVideoExecutor
from services.features.video.text_to_video import ReservedVideoGenerator
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord


class MultiLoraExecutor:
    """Runs on the image-to-video executor with the run's own scaffolds and every LoRA resolved.

    A single recipe executor has one fixed scaffold. Here the scaffolds follow the LoRAs the row
    stores, so the executor is built per job. Like a recipe run, the scaffolds wrap again after
    an enhancement rewrite.
    """

    def __init__(
        self,
        video_generation: ReservedVideoGenerator,
        assets: AssetResolver,
        lora_resolver: Callable[[list[LoraEntry]], list[LoraEntry]],
    ) -> None:
        self._video_generation = video_generation
        self._assets = assets
        self._lora_resolver = lora_resolver

    def _for_spec(self, spec: Mapping[str, object]) -> ImageToVideoExecutor:
        loras = lora_entries_of_spec(spec)
        return ImageToVideoExecutor(
            self._video_generation,
            self._assets,
            prompt_wrap=lambda prompt: wrap_prompt_for_loras(prompt, loras),
            lora_resolver=self._lora_resolver,
        )

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        self._for_spec(spec).validate_params(spec, contract_version=contract_version)

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        return self._for_spec(generation.spec).plan_outputs(generation)

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome:
        return self._for_spec(generation.spec).execute(generation, outputs, session)
