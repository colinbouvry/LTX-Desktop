"""Scoped opt-out from SageAttention for pipelines it computes wrongly.

SageAttention (enabled by default in ``ltx2_server``, ``USE_SAGE_ATTENTION``) replaces
``F.scaled_dot_product_attention`` process-wide with an INT8-quantised kernel. That is a
large speedup for the generation pipelines, but it is an approximation, and its dispatch
wrapper only falls back on an *exception* -- a numerically wrong result passes straight
through.

``HDRICLoraPipeline`` is one such case: measured on a 512x320/25-frame clip, the pipeline
returns 12288000/12288000 non-finite values with Sage on, and a correct linear HDR signal
(max 55.08) with it off, everything else held identical. The failure was invisible because
the all-NaN tensor encodes to a small, correctly tagged HDR file -- a black clip that no
downstream check flags.

Rather than turning Sage off for the whole app, a pipeline that needs exact attention
wraps its inference in :func:`disabled`.

The flag is thread-local: generation is serialised by the GPU slot, but the gate must not
leak into another thread that is legitimately using Sage.

Usage:
    from inference.patches import sage_attention_gate

    with sage_attention_gate.disabled():
        frames = pipeline(...)
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_state = threading.local()


def is_disabled() -> bool:
    """True while the calling thread is inside a :func:`disabled` block."""
    return getattr(_state, "disabled", False)


@contextmanager
def disabled() -> Iterator[None]:
    """Route ``F.scaled_dot_product_attention`` back to the exact kernel in this thread.

    Nests safely: an inner block restores the outer block's state rather than re-enabling
    Sage on exit.
    """
    previous = is_disabled()
    _state.disabled = True
    try:
        yield
    finally:
        _state.disabled = previous
