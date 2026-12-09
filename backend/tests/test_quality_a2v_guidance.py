"""The non-distilled A2V keeps the checkpoint's guidance except the audio-to-video term."""

from __future__ import annotations

from ltx_core.components.guiders import MultiModalGuiderParams

from inference.a2v_pipeline.ltx_quality_a2v_pipeline import A2V_MODALITY_SCALE, a2v_video_guider_params


def test_modality_scale_is_the_frozen_audio_value_not_the_text_to_video_default():
    detected = MultiModalGuiderParams(
        cfg_scale=3.0, stg_scale=1.0, stg_blocks=[28], rescale_scale=0.7, modality_scale=3.0, skip_step=0
    )

    params = a2v_video_guider_params(detected)

    # 3.0 let the audio overpower the prompt: an unrelated scene, or lips that barely move.
    assert params.modality_scale == A2V_MODALITY_SCALE == 1.0
    assert (params.cfg_scale, params.stg_scale, params.stg_blocks, params.rescale_scale) == (3.0, 1.0, [28], 0.7)
