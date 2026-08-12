"""
Tests for prompt assembly and few-shot selection.

There was no coverage of ``build_refinement_prompt`` at all before the
formatting work, which made the prompt the one part of refinement that could
change silently. These are deterministic — no LLM, no server — and pin the
structural properties the prompt must hold, not its prose.

The example-selection tests matter most. The list demonstration is what
actually teaches the model to emit bullets, so "is it present?" is the real
control over whether prose gets bulletised, far more than any sentence in
the system prompt.
"""

from backend.services.refinement import (
    REFINEMENT_EXAMPLES,
    RefinementFlags,
    build_refinement_examples,
    build_refinement_prompt,
    looks_enumerable,
)

# ── prompt assembly ───────────────────────────────────────────────────


def _all_off() -> RefinementFlags:
    return RefinementFlags(
        smart_cleanup=False,
        self_correction=False,
        preserve_technical=False,
        smart_formatting=False,
        spoken_commands=False,
        normalize_numbers=False,
    )


def test_base_instructions_always_present():
    # The anti-assistant framing is the one thing that must never be
    # optional — without it the model answers the transcript.
    assert "You are a text filter, not an assistant." in build_refinement_prompt(_all_off())


def test_no_flags_yields_passthrough_instruction():
    assert "No transformations are enabled" in build_refinement_prompt(_all_off())


def test_each_flag_contributes_its_own_section():
    for flag, marker in (
        ("smart_cleanup", "Remove disfluencies"),
        ("self_correction", "changes their mind mid-utterance"),
        ("preserve_technical", "Preserve technical terms"),
        ("smart_formatting", "Give the transcript the layout it deserves"),
    ):
        flags = _all_off()
        setattr(flags, flag, True)
        prompt = build_refinement_prompt(flags)
        assert marker in prompt, f"{flag} section missing"


def test_formatting_section_absent_when_flag_is_off():
    flags = RefinementFlags(smart_formatting=False)
    assert "list markers" not in build_refinement_prompt(flags).split("Wording and layout")[0]
    assert "Give the transcript the layout it deserves" not in build_refinement_prompt(flags)


def test_layout_carveout_is_in_the_base_prompt():
    # Without this the model reads a list marker as a forbidden added word.
    prompt = build_refinement_prompt(_all_off())
    assert "LAYOUT belongs to you" in prompt
    assert "WORDING belongs to the speaker" in prompt


def test_markdown_is_restricted_to_lists_and_breaks():
    # The paste target is plain text, so a stray "**bold**" would land as
    # literal asterisks in Notepad.
    prompt = build_refinement_prompt(RefinementFlags())
    assert "Never emit bold, italics, headings, tables, links, backticks, or code fences." in prompt


def test_dictated_punctuation_rules_left_the_prompt():
    # They moved to text_normalization.assemble_entities. If they reappear
    # here the model and the deterministic pass will fight each other.
    prompt = build_refinement_prompt(RefinementFlags())
    assert '"slash" → "/"' not in prompt


# ── enumeration detection ─────────────────────────────────────────────


def test_counted_opener_is_enumerable():
    assert looks_enumerable("so there are three things we need to do", "en")
    assert looks_enumerable("il faut faire trois choses", "fr")


def test_two_ordinal_cues_are_enumerable():
    assert looks_enumerable("first we ship it and finally we tag it", "en")
    assert looks_enumerable("premièrement on livre et enfin on tague", "fr")


def test_single_cue_is_not_enumerable():
    # "I went to the store then came home" is narration, not a list.
    assert not looks_enumerable("i went to the store then came home", "en")


def test_ordinary_prose_is_not_enumerable():
    assert not looks_enumerable("i was thinking we could try that new place tonight", "en")
    assert not looks_enumerable("je me disais qu'on pourrait essayer ce resto ce soir", "fr")


def test_empty_text_is_not_enumerable():
    assert not looks_enumerable("", "en")


# ── few-shot selection ────────────────────────────────────────────────


def test_budget_is_always_seven_pairs():
    # LLMGenerateRequest caps examples at 8, and the tuning comments record
    # that 0.6B degrades as the set grows. Conditional slots swap, never
    # append.
    for text in ("short prose", "first ship it then tag it and finally announce it"):
        for lang in ("en", "fr", None):
            assert len(build_refinement_examples(text, RefinementFlags(), lang)) == 7


def test_list_demo_only_appears_for_enumerable_input():
    prose = build_refinement_examples("i was thinking about dinner tonight", RefinementFlags(), "en")
    listy = build_refinement_examples("there are three things to do", RefinementFlags(), "en")
    assert not any("1. " in assistant for _, assistant in prose)
    assert any("1. " in assistant for _, assistant in listy)


def test_list_demo_suppressed_when_formatting_is_off():
    flags = RefinementFlags(smart_formatting=False)
    picked = build_refinement_examples("there are three things to do", flags, "en")
    assert not any("1. " in assistant for _, assistant in picked)


def test_paragraph_demo_only_appears_for_long_input():
    short = build_refinement_examples("quick note about dinner", RefinementFlags(), "en")
    assert not any("\n\n" in assistant for _, assistant in short)

    long_text = " ".join(["word"] * 70)
    lengthy = build_refinement_examples(long_text, RefinementFlags(), "en")
    assert any("\n\n" in assistant for _, assistant in lengthy)


def test_french_input_gets_french_demonstrations():
    # Previously French transcripts saw only English demos, which is its own
    # quality bug independent of formatting.
    picked = build_refinement_examples("je me disais qu'on pourrait sortir", RefinementFlags(), "fr")
    assert any("je me disais" in user for user, _ in picked)
    assert not any("I was thinking" in assistant for _, assistant in picked)


def test_unknown_language_falls_back_to_english():
    picked = build_refinement_examples("some transcript", RefinementFlags(), None)
    assert picked == build_refinement_examples("some transcript", RefinementFlags(), "en")


def test_languages_are_never_mixed_in_one_context():
    # Mixing them teaches a 0.6B model to translate, which is catastrophic.
    picked = build_refinement_examples("il faut faire trois choses", RefinementFlags(), "fr")
    assert not any("Remind me to call mom" in assistant for _, assistant in picked)


def test_legacy_constant_still_exports_seven_english_pairs():
    # The eval harness imports this by name.
    assert len(REFINEMENT_EXAMPLES) == 7
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in REFINEMENT_EXAMPLES)


def test_number_examples_agree_on_digits():
    # The old set demonstrated "400k" (digits) alongside "three pm" and
    # "six am" (words), leaving the model no coherent rule to generalize.
    joined = " ".join(assistant for _, assistant in REFINEMENT_EXAMPLES)
    assert "3pm" in joined
    assert "6am" in joined
    assert "three pm" not in joined
    assert "six am" not in joined
