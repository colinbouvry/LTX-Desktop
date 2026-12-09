"""Queued Home image-list IC-LoRA recipe (Ingredients).

Stitches the panels into one reference sheet at the denoise size, then runs the
catalog IC-LoRA path on it. The catalog path loops the sheet for ``duration`` seconds.

With a voice the job runs in two steps. A short silent Ingredients clip gives the face,
and a still from it starts an audio-to-video run on the voice, which moves the lips.
Speech frozen inside the IC-LoRA run itself loses both the identity and the prompt.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from _routes._errors import HTTPError
from api_types import (
    CreateAudioToVideoParams,
    IcLoraSheetInputs,
    IcLoraSynthesizedStoredParams,
    LoraEntry,
    LTXLocalModelId,
    LTXVideoGenDuration,
    LTXVideoGenFps,
)
from runtime_config.budget_admission import RiskAllowance
from runtime_config.model_download_specs import ltx_generation_bundle_on_disk
from runtime_config.models_scanner import resolve_lora_ref
from runtime_config.reject_reasons import PassShape
from services.features.ic_lora_recipes import SHEET_FACE_SECONDS, IcLoraRecipe
from services.features.video.audio_to_video import audio_duration_ms, run_local_a2v
from services.features.video.ic_lora_recipe import ReservedIcLoraGenerator
from services.features.video.job_common import (
    AssetLookup,
    capability_failed_from_http,
    model_from_spec,
    require_existing_asset,
    spec_pass_shape,
    spec_risk_allowance,
)
from services.features.video.reference_sheet import ensure_reference_sheet
from services.features.video.synthesized_ic_lora import (
    SynthesizedIcLoraExecutor,
    SynthesizedJob,
)
from services.features.video.text_to_video import ReservedVideoGenerator, require_video_output
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord
from services.video_frame import extract_frame_file
from inference.errors import CapabilityFailedError

# The face step only has to yield one good still, so it runs short and silent.
LIP_SYNC_FACE_SECONDS: LTXVideoGenDuration = SHEET_FACE_SECONDS
# Where the still is taken: past the first frames, which can still be settling.
LIP_SYNC_STILL_AT_SECONDS = 1.5
_A2V_FPS: tuple[LTXVideoGenFps, ...] = (24, 25, 48, 50)
_GENERATED_VIDEO_LABEL = "generated video:"

FrameExtractor = Callable[[Path, Path, float], None]
# Hydrates the refs of stored LoRA entries against the current models dir.
LoraResolver = Callable[[list[LoraEntry]], list[LoraEntry]]

# A still run's output: the image text-to-image makes too.
STILL_OUTPUT_PLAN = OutputPlan(
    slot="output",
    media_kind="image",
    mime_type="image/png",
    name="output.png",
)


def lip_sync_prompt(prompt: str) -> str:
    """The scene half of a "Reference sheet: … Generated video: …" prompt.

    The audio-to-video step sees a still, not the sheet, so the sheet half would only
    describe panels it never gets.
    """
    index = prompt.lower().find(_GENERATED_VIDEO_LABEL)
    scene = prompt[index + len(_GENERATED_VIDEO_LABEL) :].strip() if index >= 0 else ""
    return scene or prompt.strip()


def lip_sync_a2v_params(params: IcLoraSynthesizedStoredParams) -> CreateAudioToVideoParams:
    """The audio-to-video step of a voiced Ingredients run, from the run's own settings."""
    fps = round(params.fps)
    return CreateAudioToVideoParams(
        prompt=lip_sync_prompt(params.prompt),
        negativePrompt=params.negativePrompt,
        nagScale=params.nagScale,
        nagAlpha=params.nagAlpha,
        nagTau=params.nagTau,
        aspectRatio=params.aspectRatio,
        resolution=params.resolution,
        model=params.model,
        fps=fps if fps in _A2V_FPS else 24,
        seed=params.seed,
        promptProvenance=params.promptProvenance,
    )


_LIP_SYNC_PRO_MODEL_ID: LTXLocalModelId = "ltx-2.5-22b-dev"
# LTX 2.5 Pro runs nothing below 540p.
_PRO_TOO_SMALL = ("270p", "360p")


def lip_sync_local_model_id(
    params: IcLoraSynthesizedStoredParams, models_dir: Path
) -> LTXLocalModelId | None:
    """The checkpoint of the voice step when it is not the offering's own, else None.

    Raises ``HTTPError`` for a Pro choice this run cannot take, so create refuses it up front.
    """
    if params.lipSyncModel == "fast":
        return None
    if params.model != "ltx-2.5-fast":
        raise HTTPError(
            422, "Pro lip sync needs LTX 2.5.", code="INVALID_GENERATION_SPEC"
        )
    if params.resolution in _PRO_TOO_SMALL:
        raise HTTPError(
            422, "Pro lip sync needs 540p or higher.", code="INVALID_GENERATION_SPEC"
        )
    if not ltx_generation_bundle_on_disk(models_dir, _LIP_SYNC_PRO_MODEL_ID):
        raise HTTPError(409, "LTX 2.5 Pro is not installed.", code="LTX_MODEL_NOT_INSTALLED")
    return _LIP_SYNC_PRO_MODEL_ID


def _lip_sync_allowance(stored: RiskAllowance, *, pro: bool) -> RiskAllowance:
    """The bets the voice step may take.

    No LTX 2.5 Pro cell is measured, so Cautious mode refuses every Pro run as untested.
    Picking Pro lip sync is the user taking that bet: the form says so next to the choice.
    """
    return RiskAllowance(over=stored.over, unmeasured=True) if pro else stored


def _extract_still(video: Path, still: Path, at_seconds: float) -> None:
    extract_frame_file(video, still, at_seconds)


class IcLoraSheetRecipeExecutor(SynthesizedIcLoraExecutor[IcLoraSheetInputs]):
    inputs_model = IcLoraSheetInputs
    control_suffix = "sheet.png"
    loops_control_file = True

    def __init__(
        self,
        ic_lora: ReservedIcLoraGenerator,
        assets: AssetLookup,
        models_dir: Callable[[], Path],
        *,
        recipe: IcLoraRecipe,
        video_generation: ReservedVideoGenerator | None = None,
        extract_still: FrameExtractor = _extract_still,
        lora_resolver: LoraResolver | None = None,
    ) -> None:
        super().__init__(ic_lora, assets, models_dir, recipe=recipe)
        self._video_generation = video_generation
        self._extract_still = extract_still
        self._lora_resolver = lora_resolver

    def _extra_loras(self, params: IcLoraSynthesizedStoredParams) -> tuple[tuple[str, float], ...]:
        """The (path, strength) of the LoRAs stored after the Ingredients one, such as a style."""
        extras = list(params.loras[1:])
        if not extras:
            return ()
        if self._lora_resolver is None:
            raise CapabilityFailedError(
                "Extra LoRAs are not available here", code="INVALID_GENERATION_SPEC"
            )
        models_dir = self._models_dir()
        try:
            return tuple(
                (str(resolve_lora_ref(models_dir, entry.ref)), entry.scale)
                for entry in self._lora_resolver(extras)
            )
        except ValueError as exc:
            raise CapabilityFailedError(
                "A LoRA of this run is no longer on this computer", code="LORA_NOT_DOWNLOADED"
            ) from exc

    def prepare(
        self,
        params: IcLoraSynthesizedStoredParams,
        inputs: IcLoraSheetInputs,
        canvas: tuple[int, int],
        control: Path,
    ) -> SynthesizedJob:
        # Before the sheet is written, so a missing LoRA leaves nothing behind.
        extra_loras = self._extra_loras(params)
        image_paths = [
            require_existing_asset(
                self._assets,
                ref.assetId,
                media_kind="image",
                unavailable="image is no longer available",
            ).path
            for ref in inputs.images
        ]
        # The sheet goes beside the job output, in the store's in-flight folder.
        in_flight_dir = control.parent
        try:
            sheet = ensure_reference_sheet(
                image_paths, *canvas, in_flight_dir=in_flight_dir
            )
        except (OSError, ValueError) as exc:
            # A corrupt or unreadable panel image (Pillow raises OSError subclasses).
            raise CapabilityFailedError(
                "image is not readable", code="INVALID_GENERATION_SPEC"
            ) from exc
        return SynthesizedJob(
            self.generate_request(self._recipe, params, canvas, input_path=str(sheet)),
            panel_paths=image_paths,
            control_path=sheet,
            extra_loras=extra_loras,
        )

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        plans = super().plan_outputs(generation)
        params = model_from_spec(generation.spec, "params", IcLoraSynthesizedStoredParams)
        return (STILL_OUTPUT_PLAN,) if params.output == "still" else plans

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        inputs = model_from_spec(generation.spec, "inputs", IcLoraSheetInputs)
        params = model_from_spec(generation.spec, "params", IcLoraSynthesizedStoredParams)
        if params.output == "still":
            return self._execute_still(generation, params, inputs, outputs)
        if inputs.audio is None:
            return super().execute(generation, outputs, session)
        if self._video_generation is None:
            raise CapabilityFailedError(
                "Lip sync is not available here", code="INVALID_GENERATION_SPEC"
            )
        audio = require_existing_asset(
            self._assets,
            inputs.audio.assetId,
            media_kind="audio",
            unavailable="audio is no longer available",
        )
        dest = Path(require_video_output(outputs).dest_path)
        face_clip = dest.with_name(f"{dest.stem}-face.mp4")
        still = dest.with_name(f"{dest.stem}-face.png")
        pass_shape: PassShape = spec_pass_shape(generation.spec)
        try:
            self.run_ic_lora(
                generation,
                params.model_copy(
                    update={"duration": LIP_SYNC_FACE_SECONDS, "audioMode": "off"}
                ),
                inputs.model_copy(update={"audio": None}),
                face_clip,
            )
            try:
                self._extract_still(face_clip, still, LIP_SYNC_STILL_AT_SECONDS)
            except Exception as exc:
                raise CapabilityFailedError(
                    "could not take a still from the face clip"
                ) from exc
            try:
                lip_sync_model_id = lip_sync_local_model_id(params, self._models_dir())
                a2v_params = self._video_generation.derive_local_a2v_params(
                    lip_sync_a2v_params(params), audio_duration_ms(audio), pass_shape=pass_shape
                )
            except HTTPError as exc:
                raise capability_failed_from_http(exc) from exc
            return run_local_a2v(
                self._video_generation,
                a2v_params,
                audio=audio,
                start_image_path=str(still),
                aspect_ratio=params.aspectRatio,
                generation_id=generation.id,
                output_path=dest,
                allowance=_lip_sync_allowance(
                    spec_risk_allowance(generation.spec), pro=lip_sync_model_id is not None
                ),
                pass_shape=pass_shape,
                local_model_id=lip_sync_model_id,
            )
        finally:
            # The IC-LoRA handler writes a provenance sidecar beside every clip it makes.
            for leftover in (face_clip, Path(f"{face_clip}.gen.json"), still):
                leftover.unlink(missing_ok=True)

    def _execute_still(
        self,
        generation: GenerationRecord,
        params: IcLoraSynthesizedStoredParams,
        inputs: IcLoraSheetInputs,
        outputs: tuple[OutputAllocation, ...],
    ) -> ExecutionOutcome:
        """One image of the subject: a short silent run, and the still taken from it."""
        dest = Path(require_video_output(outputs).dest_path)
        face_clip = dest.with_name(f"{dest.stem}-face.mp4")
        try:
            self.run_ic_lora(
                generation,
                params.model_copy(
                    update={"duration": LIP_SYNC_FACE_SECONDS, "audioMode": "off"}
                ),
                inputs,
                face_clip,
            )
            try:
                self._extract_still(face_clip, dest, LIP_SYNC_STILL_AT_SECONDS)
            except Exception as exc:
                raise CapabilityFailedError(
                    "could not take a still from the face clip"
                ) from exc
            return ExecutionOutcome()
        finally:
            for leftover in (face_clip, Path(f"{face_clip}.gen.json")):
                leftover.unlink(missing_ok=True)
