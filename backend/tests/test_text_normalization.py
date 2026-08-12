"""
Fast, deterministic tests for the transforms that bracket the LLM.

Same split as ``test_refinement_collapse.py``: the eval harness
(``test_refinement_samples.py``) is interactive and LLM-dependent, while
everything here is pure pattern rewriting that must be exactly right every
time.

The NEGATIVE sections matter more than the positive ones. Every one of these
passes keys off a word that is also an ordinary word — English "at", French
"point", "new line" as a literal noun phrase — so the failure mode is silent
corruption of normal prose, not a visibly missing feature.
"""

from backend.services.text_normalization import (
    VocabEntry,
    apply_spoken_commands,
    apply_vocabulary,
    assemble_entities,
    normalize_numbers,
    resolve_language,
)

# ── language resolution ───────────────────────────────────────────────


def test_explicit_setting_wins_over_detection():
    # The user told us; never second-guess it, even on English text.
    assert resolve_language("this is clearly english", "fr") == "fr"


def test_explicit_unsupported_language_disables_everything():
    # Japanese has no keyword tables here, so None means "apply nothing"
    # rather than "fall back to English and corrupt it".
    assert resolve_language("何かのテキスト", "ja") is None


def test_detects_french_from_accents_and_function_words():
    assert resolve_language("je vais à la boulangerie ce matin", None) == "fr"


def test_detects_english():
    assert resolve_language("I am going to the store this morning", None) == "en"


def test_detects_unaccented_french():
    # Whisper usually emits accents, but a degraded transcript should still
    # resolve on function words alone.
    assert resolve_language("il faut que nous fassions les courses dans le magasin", None) == "fr"


def test_no_evidence_returns_none():
    # A third language must not be scored into en or fr.
    assert resolve_language("konnichiwa desu ne", None) is None


def test_empty_transcript_returns_none():
    assert resolve_language("", None) is None


# ── spoken commands: positive ─────────────────────────────────────────


def test_english_new_line_and_paragraph():
    raw = "first item new line second item new paragraph done"
    assert apply_spoken_commands(raw, "en") == "first item\nsecond item\n\ndone"


def test_french_a_la_ligne_is_a_command():
    # The idiomatic French dictation command. Its own "la" is part of the
    # phrase, which is why it is exempt from the determiner guard.
    assert apply_spoken_commands("premier point à la ligne deuxième point", "fr") == "premier point\ndeuxième point"


def test_french_command_tolerates_a_dropped_accent():
    # Whisper's smaller French models sometimes emit "a la ligne". Treating
    # it as the command is safer than treating it as prose — it isn't valid
    # French either way.
    assert apply_spoken_commands("premier point a la ligne second point", "fr") == "premier point\nsecond point"
    assert apply_spoken_commands("valeur ouvre la parenthese douze", "fr") == "valeur(douze"


def test_french_nouveau_paragraphe():
    assert apply_spoken_commands("intro nouveau paragraphe suite", "fr") == "intro\n\nsuite"


def test_parens_become_symbols():
    assert apply_spoken_commands("the value open paren twelve close paren", "en") == "the value(twelve)"


def test_command_swallows_surrounding_comma():
    # "...done, new line, then..." must not leave a stranded comma behind.
    assert apply_spoken_commands("done, new line, then this", "en") == "done\nthen this"


# ── spoken commands: negative (literal usage) ─────────────────────────


def test_english_literal_new_line_of_code_is_left_alone():
    # A determiner in front and a preposition behind: prose, not a command.
    assert apply_spoken_commands("I added a new line of code", "en") == "I added a new line of code"


def test_french_literal_nouvelle_ligne_de_metro():
    assert apply_spoken_commands("une nouvelle ligne de métro", "fr") == "une nouvelle ligne de métro"


def test_unsupported_language_is_a_noop():
    raw = "some new line text"
    assert apply_spoken_commands(raw, None) == raw


# ── numbers: positive ─────────────────────────────────────────────────


def test_english_version_number():
    assert normalize_numbers("version zero point two", "en") == "v0.2"


def test_french_version_number_uses_a_dot_not_a_comma():
    # alpha2digit emits "0,2" for French, which is right for prose and
    # wrong for a version string. Versions are dotted in every language.
    assert normalize_numbers("version zéro virgule deux", "fr") == "v0.2"


def test_french_decimal_in_prose_keeps_its_comma():
    # The mirror of the test above: ordinary French decimals must NOT be
    # converted to dots.
    assert "0,2" in normalize_numbers("il en reste zéro virgule deux litres", "fr")


def test_hard_french_numbers():
    assert normalize_numbers("il a quatre-vingt-dix-sept ans", "fr") == "il a 97 ans"


def test_percent_survives_conversion():
    # "pour cent" contains "cent"; without protection alpha2digit turns it
    # into "pour 100".
    assert normalize_numbers("soixante-quinze pour cent", "fr") == "75%"
    assert normalize_numbers("seventy five percent", "en") == "75%"


def test_magnitude_and_clock_are_compacted():
    assert normalize_numbers("four hundred k stars", "en") == "400k stars"
    assert normalize_numbers("the meeting is at three pm", "en") == "the meeting is at 3pm"


def test_spoken_year_is_merged():
    # "twenty twenty five" is literally two numbers; alpha2digit yields
    # "20 25" and the year rule joins them.
    assert normalize_numbers("shipped in twenty twenty five", "en") == "shipped in 2025"


def test_small_numbers_digitized_in_numeric_context():
    # 1 and 2 are not converted in running text (see below), so the
    # unambiguous cases are re-added explicitly.
    assert normalize_numbers("version two", "en") == "v2"
    assert normalize_numbers("step two", "en") == "step 2"
    assert normalize_numbers("étape deux", "fr") == "étape 2"


# ── numbers: negative ─────────────────────────────────────────────────


def test_articles_are_never_digitized():
    # The single most important negative case: "one more thing" must not
    # become "1 more thing". text2num declines to convert 1 and 2 in
    # running text and we rely on that.
    assert normalize_numbers("one more thing", "en") == "one more thing"
    assert normalize_numbers("j'ai un chien et deux chats", "fr") == "j'ai un chien et deux chats"


def test_numbers_noop_without_a_language():
    raw = "version zero point two"
    assert normalize_numbers(raw, None) == raw


def test_numbers_are_idempotent():
    # The pass runs post-LLM and must survive being applied to its own
    # output without re-mangling it.
    once = normalize_numbers("version zero point two at three pm", "en")
    assert normalize_numbers(once, "en") == once


# ── entity assembly: positive ─────────────────────────────────────────


def test_english_email():
    assert assemble_entities("send it to ada dot lovelace at example dot com", "en") == (
        "send it to ada.lovelace@example.com"
    )


def test_french_email_with_arobase():
    assert assemble_entities("mon email ada point lovelace arobase example point com", "fr") == (
        "mon email ada.lovelace@example.com"
    )


def test_email_picks_the_right_at_word():
    # "email me at ..." — the first "at" is an English verb phrase, not the
    # address separator. The lookahead makes the engine skip it.
    #
    # "ada.io" is deliberately a valid TLD match, so without the lookahead
    # the regex would happily produce "me@ada.io" and stop there.
    raw = "email me at ada dot io at example dot com please"
    assert assemble_entities(raw, "en") == "email me at ada.io@example.com please"


def test_url_with_path():
    assert assemble_entities("go to github dot com slash acme", "en") == "go to github.com/acme"
    assert assemble_entities("va sur github point com slash acme", "fr") == "va sur github.com/acme"


def test_filename_and_path():
    raw = "open index dot tsx in src slash components"
    assert assemble_entities(raw, "en") == "open index.tsx in src/components"


def test_underscore_joins_identifiers():
    assert assemble_entities("call get underscore user", "en") == "call get_user"
    assert assemble_entities("appelle get tiret bas user", "fr") == "appelle get_user"


# ── entity assembly: negative ─────────────────────────────────────────


def test_french_point_de_vue_is_not_a_domain():
    # "de" is Germany's ccTLD. Without the strict TLD list this became
    # "un bon.de vue" — silent corruption of ordinary French.
    assert assemble_entities("c'est un bon point de vue", "fr") == "c'est un bon point de vue"
    assert assemble_entities("le point de départ est un bon point", "fr") == "le point de départ est un bon point"


def test_english_at_without_a_domain_is_left_alone():
    assert assemble_entities("meet me at noon", "en") == "meet me at noon"
    assert assemble_entities("that is a good point at noon", "en") == "that is a good point at noon"


def test_ambiguous_cctld_not_matched_bare():
    # "check it out" must not become "check.it out".
    assert assemble_entities("check it out and see", "en") == "check it out and see"


def test_unknown_extension_is_not_joined():
    # Only the known extension list may collapse "X dot Y".
    assert assemble_entities("the red dot thing", "en") == "the red dot thing"


def test_entities_are_idempotent():
    once = assemble_entities("send it to ada dot lovelace at example dot com", "en")
    assert assemble_entities(once, "en") == once


# ── vocabulary ────────────────────────────────────────────────────────


def test_basic_replacement_is_case_insensitive():
    entries = [VocabEntry("github", "GitHub")]
    assert apply_vocabulary("check the Github repo", entries, "en") == "check the GitHub repo"


def test_replacement_respects_word_boundaries():
    # "githubbing" must not be rewritten.
    entries = [VocabEntry("github", "GitHub")]
    assert apply_vocabulary("githubbing all day", entries, "en") == "githubbing all day"


def test_disabled_entry_is_skipped():
    entries = [VocabEntry("github", "GitHub", enabled=False)]
    assert apply_vocabulary("check github", entries, "en") == "check github"


def test_language_scoped_entry_only_applies_to_its_language():
    entries = [VocabEntry("bonjour", "Bonjour", language="fr")]
    assert apply_vocabulary("bonjour there", entries, "en") == "bonjour there"
    assert apply_vocabulary("bonjour tout le monde", entries, "fr") == "Bonjour tout le monde"


def test_language_agnostic_entry_applies_when_language_is_unknown():
    # Resolution returning None must not disable the user's own list.
    entries = [VocabEntry("voicebox", "Voicebox")]
    assert apply_vocabulary("open voicebox", entries, None) == "open Voicebox"


def test_accented_entry_matches_decomposed_input():
    # NFC-normalizing both sides so a decomposed "e" + combining acute from
    # the model still matches a composed "é" in the user's entry.
    entries = [VocabEntry("café", "Café")]
    decomposed = "un café noir"
    assert apply_vocabulary(decomposed, entries, "fr") == "un Café noir"


def test_vocabulary_is_idempotent():
    entries = [VocabEntry("github", "GitHub")]
    once = apply_vocabulary("check github", entries, "en")
    assert apply_vocabulary(once, entries, "en") == once


def test_empty_entry_list_is_a_noop():
    assert apply_vocabulary("unchanged text", [], "en") == "unchanged text"
