"""A prompt that opens with a LoRA trigger token keeps it through a free rewrite.

Found on a personal character LoRA: the generation-time enhancer turned "m4nrw woman,
close-up portrait ..." into "A close-up portrait frames a woman, identified as Manon ..."
and the LoRA, never triggered, painted somebody else.
"""

from __future__ import annotations

from services.prompt_enhancement.system_prompt import (
    enforce_trigger_placement,
    leading_trigger_token,
)


class TestLeadingTriggerToken:
    def test_reads_a_dreambooth_style_token(self):
        assert leading_trigger_token("m4nrw woman, close-up portrait") == "m4nrw"
        assert leading_trigger_token("t3vsw man") == "t3vsw"

    def test_tolerates_leading_whitespace_and_punctuation_after(self):
        assert leading_trigger_token("  c4mbw, close-up") == "c4mbw"

    def test_a_real_word_is_not_a_trigger(self):
        assert leading_trigger_token("A woman in a dark studio") is None
        assert leading_trigger_token("Close-up portrait of a man") is None

    def test_letters_only_or_digits_only_do_not_count(self):
        # "sks" is a classic trigger, but with nothing to tell it from a word the rule
        # stays conservative; a bare number is never a trigger.
        assert leading_trigger_token("sks man") is None
        assert leading_trigger_token("2026 was a good year") is None

    def test_a_token_buried_in_the_prompt_is_not_a_leading_trigger(self):
        assert leading_trigger_token("portrait of m4nrw woman") is None

    def test_empty(self):
        assert leading_trigger_token("") is None


class TestEnforcementOnRewrite:
    def test_lost_trigger_is_restored_at_the_front(self):
        rewritten = "A close-up portrait frames a woman, identified as Manon."

        assert enforce_trigger_placement(rewritten, "m4nrw", "first_token").startswith("m4nrw ")

    def test_kept_trigger_is_left_alone(self):
        rewritten = "m4nrw woman in a close-up portrait."

        assert enforce_trigger_placement(rewritten, "m4nrw", "first_token") == rewritten
