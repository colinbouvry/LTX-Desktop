"""The linear->working-space compression that stands between HDR output and a black clip."""

from __future__ import annotations

import torch
from ltx_pipelines.utils.media_io.color_config import HDRColorSpace

from services.hdr_pipeline.ltx_hdr_pipeline import to_encoder_working_space

_COLOR_SPACE = HDRColorSpace.SRGB_LINEAR

# Mid-grey, plus highlights the pipeline really does emit above 1.0.
_LINEAR = torch.tensor([0.0, 0.05, 0.18, 0.5, 1.0, 4.0, 16.0, 64.0])


class TestEncoderWorkingSpace:
    def test_round_trips_through_the_sink_transform(self):
        """The sink decompresses whatever it is handed, so compression must be its inverse."""
        compressed = to_encoder_working_space(_LINEAR, _COLOR_SPACE)

        recovered = _COLOR_SPACE.transfer.decompress(compressed)
        assert torch.allclose(recovered, _LINEAR, atol=1e-5)

    def test_output_is_in_the_documented_unit_range(self):
        compressed = to_encoder_working_space(_LINEAR, _COLOR_SPACE)

        # encode_video documents its HDR input as [0, 1]; highlights well above 1.0 must
        # land inside that range rather than clipping.
        assert float(compressed.min()) >= 0.0
        assert float(compressed.max()) <= 1.0

    def test_mid_grey_is_not_crushed(self):
        """Passing linear straight through sent 0.18 to 0.011 and rendered the clip black."""
        compressed = to_encoder_working_space(torch.tensor([0.18]), _COLOR_SPACE)

        assert float(compressed[0]) > 0.3

    def test_highlights_stay_ordered(self):
        """A curve that saturated would flatten every highlight to one value."""
        compressed = to_encoder_working_space(_LINEAR, _COLOR_SPACE)

        assert torch.all(compressed[1:] > compressed[:-1])
