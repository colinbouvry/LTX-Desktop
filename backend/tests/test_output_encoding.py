"""Generated clips are encoded at full quality, not at the pipeline's starved default."""

from __future__ import annotations

from typing import Any

import ltx_pipelines.utils.media_io as media_io

from inference import common


def test_clips_are_encoded_at_crf_12_slow(monkeypatch):
    seen: dict[str, Any] = {}
    monkeypatch.setattr(media_io, "encode_media_segments", lambda segments, **kwargs: seen.update(kwargs))
    monkeypatch.delenv("LTX_OUTPUT_CRF", raising=False)
    monkeypatch.delenv("LTX_OUTPUT_PRESET", raising=False)

    common.encode_segments_output(iter(()), fps=24, output_path="out.mp4", video_chunks_number_value=None)

    assert (seen["crf"], seen["preset"]) == (12, "slow")


def test_the_environment_can_set_the_quality(monkeypatch):
    monkeypatch.setenv("LTX_OUTPUT_CRF", "16")
    monkeypatch.setenv("LTX_OUTPUT_PRESET", "medium")
    assert common.output_encoding() == (16, "medium")
    monkeypatch.setenv("LTX_OUTPUT_CRF", "high")
    assert common.output_encoding()[0] == common.OUTPUT_CRF
