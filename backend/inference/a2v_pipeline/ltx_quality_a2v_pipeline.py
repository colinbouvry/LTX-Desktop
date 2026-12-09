"""Non-distilled two-stage audio-to-video, under the same protocol as the distilled one.

Stage 1 runs the base transformer with a real CFG scale and a negative prompt against the
frozen audio latent; stage 2 upsamples and refines with the distilled adapter. This is
what lets the non-distilled checkpoint (LTX 2.5 Pro) do audio-to-video at its own
quality: the distilled A2V sampler loads those weights without complaint and returns a
smeared, detail-free clip.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import torch
from typing import TYPE_CHECKING

from inference.types import ImageConditioningInput
from inference.a2v_pipeline.a2v_audio import prepare_conditioning_audio, trim_audio_to_clip
from inference.common import auto_tiling_config, build_model_paths, to_ltx_images
from inference.device import device_supports_fp8
from inference.fast_video_pipeline.nag_config import NagConfig
from inference.fast_video_pipeline.windowed_run import encode_result
from inference.ic_lora_pipeline.ic_lora_inference import inference_result_from_output

if TYPE_CHECKING:
    from ltx_core.components.guiders import MultiModalGuiderParams
    from ltx_pipelines.utils.types import OffloadMode
    from inference.fast_video_pipeline.windowed_run import WindowEstimate


# Audio-to-video cross-attention guidance. The library's default (3.0) is the
# text-to-video value, where audio and video are denoised together. With the audio
# frozen as conditioning, 3.0 on the 2.5 non-distilled checkpoint lets the audio branch
# overpower the text: a short prompt came back as an unrelated city skyline, and a long
# one as the right scene with the lips barely moving. Measured on the same seed, audio
# and prompt: 1.0 restores both the scene and visible lip motion.
A2V_MODALITY_SCALE = 1.0


def a2v_video_guider_params(params: "MultiModalGuiderParams") -> "MultiModalGuiderParams":
    """The checkpoint's video guidance with the audio-to-video term set for frozen audio."""
    return dataclasses.replace(params, modality_scale=A2V_MODALITY_SCALE)


class LTXQualityA2VPipeline:
    """Wraps ``A2VidPipelineTwoStage`` for the non-distilled checkpoint."""

    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        loras: list[tuple[str, float]] | None = None,
        *,
        offload_mode: OffloadMode,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
        duration_head_path: str | None = None,
        window_estimate_gib: WindowEstimate | None = None,
        stage_2_lora_path: str | None = None,
    ) -> "LTXQualityA2VPipeline":
        # Windows are a distilled-pipeline mechanic (see generate); nothing to price here.
        del window_estimate_gib
        return LTXQualityA2VPipeline(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            upsampler_path=upsampler_path,
            device=device,
            streaming_prefetch_count=streaming_prefetch_count,
            offload_mode=offload_mode,
            loras=loras or [],
            video_vae_path=video_vae_path,
            audio_vae_path=audio_vae_path,
            duration_head_path=duration_head_path,
            stage_2_lora_path=stage_2_lora_path,
        )

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        device: torch.device,
        streaming_prefetch_count: int | None,
        loras: list[tuple[str, float]] | None = None,
        *,
        offload_mode: OffloadMode,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
        duration_head_path: str | None = None,
        stage_2_lora_path: str | None = None,
    ) -> None:
        from ltx_core.loader import LoraPathStrengthAndSDOps
        from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
        from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage
        from ltx_pipelines.utils.constants import detect_params

        if stage_2_lora_path is None:
            raise ValueError(
                "The non-distilled audio-to-video pipeline needs its stage-2 refinement LoRA. "
                "Without it stage 2 upsamples with no adapter and the result is soft."
            )

        self._device = device
        # Step count and guidance come from the checkpoint's own preset, as on the video
        # path: the library ships them per generation and a hand-picked schedule silently
        # mismatches.
        self._params = detect_params(checkpoint_path)

        lora_entries = [
            LoraPathStrengthAndSDOps(path=path, strength=scale, sd_ops=LTXV_LORA_COMFY_RENAMING_MAP)
            for path, scale in (loras or [])
        ]

        self.pipeline = A2VidPipelineTwoStage(
            model_paths=build_model_paths(
                checkpoint_path,
                gemma_root,
                video_vae_path=video_vae_path,
                audio_vae_path=audio_vae_path,
                duration_head_path=duration_head_path,
            ),
            distilled_lora=[
                LoraPathStrengthAndSDOps(
                    path=stage_2_lora_path,
                    strength=1.0,
                    # Without the renaming map the adapter's keys match nothing in the
                    # transformer and stage 2 runs unrefined, with no error.
                    sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
                )
            ],
            spatial_upsampler_path=upsampler_path,
            loras=lora_entries,
            device=device,
            quantization=build_fp8_cast_policy(checkpoint_path) if device_supports_fp8(device) else None,
            offload_mode=offload_mode,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        images: list[ImageConditioningInput],
        audio_path: str,
        audio_start_time: float,
        audio_max_duration: float | None,
        output_path: str,
        chunk_pixel_frames: int | None = None,
        nag: NagConfig | None = None,
    ) -> None:
        # NAG is how the distilled model gets a negative prompt without CFG. This sampler
        # runs real CFG and takes the negative prompt directly, so NAG has no place here.
        del nag
        # Windowed generation is a distilled-pipeline mechanic; the two-stage sampler
        # renders the clip in one pass, and silently doing so would run a job the budget
        # priced as windows.
        if chunk_pixel_frames is not None:
            raise ValueError(
                "Windowed generation (1440p and 4K) is distilled-only. Pick 1080p or below "
                "for the non-distilled model."
            )

        # The protocol's step count is the distilled path's 11; this sampler runs the
        # checkpoint's own preset instead.
        del num_inference_steps

        with tempfile.TemporaryDirectory(prefix="ltx-a2v-") as scratch:
            # The library decodes the file itself: mono has to be upmixed on disk rather
            # than on the tensor, and speech shorter than the clip has to be padded, since
            # the sampler truncates a long audio latent but asserts on a short one. Half a
            # second of slack absorbs latent rounding; the excess is truncated upstream.
            conditioning_audio = prepare_conditioning_audio(
                audio_path,
                Path(scratch),
                min_duration=num_frames / frame_rate + audio_start_time + 0.5,
            )
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                num_inference_steps=self._params.num_inference_steps,
                video_guider_params=a2v_video_guider_params(self._params.video_guider_params),
                images=to_ltx_images(images),
                audio_path=conditioning_audio,
                audio_start_time=audio_start_time,
                audio_max_duration=audio_max_duration,
                tiling_config=auto_tiling_config(),
            )
            # The soundtrack comes back as decoded -- the padded copy -- and would run on
            # past the last frame; cut it to the clip, as the distilled path does.
            output = output._replace(audio=trim_audio_to_clip(output.audio, num_frames, frame_rate))
            encode_result(
                inference_result_from_output(output),
                fps=int(frame_rate),
                output_path=output_path,
                streamed=False,
            )
