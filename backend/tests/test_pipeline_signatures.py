"""Real pipelines accept every argument their protocol declares.

Handlers are tested against fakes, so a real pipeline that falls behind its protocol --
upstream adds a keyword, the non-distilled wrapper does not -- passes every test and
fails only in the app, mid-generation. This compares signatures without loading weights.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from inference.a2v_pipeline.a2v_pipeline import A2VPipeline
from inference.a2v_pipeline.ltx_a2v_pipeline import LTXa2vPipeline
from inference.a2v_pipeline.ltx_quality_a2v_pipeline import LTXQualityA2VPipeline
from inference.fast_video_pipeline.fast_video_pipeline import FastVideoPipeline
from inference.fast_video_pipeline.ltx_fast_video_pipeline import LTXFastVideoPipeline
from inference.fast_video_pipeline.ltx_quality_video_pipeline import LTXQualityVideoPipeline
from services.hdr_pipeline.hdr_pipeline import HdrPipeline
from services.hdr_pipeline.ltx_hdr_pipeline import LTXHdrPipeline


_CASES: list[tuple[type[Any], type[Any], str]] = [
    (FastVideoPipeline, LTXFastVideoPipeline, "create"),
    (FastVideoPipeline, LTXFastVideoPipeline, "generate"),
    (FastVideoPipeline, LTXQualityVideoPipeline, "create"),
    (FastVideoPipeline, LTXQualityVideoPipeline, "generate"),
    (A2VPipeline, LTXa2vPipeline, "create"),
    (A2VPipeline, LTXa2vPipeline, "generate"),
    (A2VPipeline, LTXQualityA2VPipeline, "create"),
    (A2VPipeline, LTXQualityA2VPipeline, "generate"),
    (HdrPipeline, LTXHdrPipeline, "create"),
    (HdrPipeline, LTXHdrPipeline, "convert"),
]


def _params(cls: type[Any], method: str) -> dict[str, inspect.Parameter]:
    params = dict(inspect.signature(getattr(cls, method)).parameters)
    params.pop("self", None)
    return params


@pytest.mark.parametrize(
    ("protocol", "impl", "method"),
    _CASES,
    ids=[f"{impl.__name__}.{method}" for _, impl, method in _CASES],
)
def test_implementation_accepts_every_protocol_argument(
    protocol: type[Any], impl: type[Any], method: str
) -> None:
    declared = _params(protocol, method)
    accepted = _params(impl, method)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        return
    missing = sorted(name for name in declared if name not in accepted)
    assert not missing, f"{impl.__name__}.{method} does not accept {missing}"
