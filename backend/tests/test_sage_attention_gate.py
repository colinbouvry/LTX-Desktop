"""The scoped SageAttention opt-out.

SageAttention computes the HDR IC-LoRA pipeline entirely to NaN, and its dispatch only
falls back on an exception -- so the gate is what stands between a conversion and a
silently black clip.
"""

from __future__ import annotations

import threading

from inference.patches import sage_attention_gate


class TestSageAttentionGate:
    def test_off_by_default(self):
        assert sage_attention_gate.is_disabled() is False

    def test_disabled_inside_the_block(self):
        with sage_attention_gate.disabled():
            assert sage_attention_gate.is_disabled() is True

    def test_restored_after_the_block(self):
        with sage_attention_gate.disabled():
            pass

        assert sage_attention_gate.is_disabled() is False

    def test_restored_after_an_exception(self):
        """A failed conversion must not leave the whole process on the slow path."""
        try:
            with sage_attention_gate.disabled():
                raise RuntimeError("conversion failed")
        except RuntimeError:
            pass

        assert sage_attention_gate.is_disabled() is False

    def test_nesting_restores_the_outer_state(self):
        with sage_attention_gate.disabled():
            with sage_attention_gate.disabled():
                pass
            # An inner block must not re-enable Sage while the outer one still needs it off.
            assert sage_attention_gate.is_disabled() is True

    def test_does_not_leak_into_another_thread(self):
        """Only the converting thread opts out; a concurrent caller keeps the fast kernel."""
        seen: list[bool] = []

        def observe() -> None:
            seen.append(sage_attention_gate.is_disabled())

        with sage_attention_gate.disabled():
            other = threading.Thread(target=observe)
            other.start()
            other.join()

        assert seen == [False]
