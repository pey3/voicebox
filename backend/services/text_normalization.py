"""
Deterministic text transforms that bracket the LLM refinement pass.

Everything here is pattern rewriting that a small model should never have to
reason about — the same rationale that put ``collapse_repetitive_artifacts``
in ``refinement.py``.  Asked to turn "quatre-vingt-dix-sept" into 97, a 0.6B
model will sometimes drop the surrounding sentence instead.  Regexes won't.

Two positions in the pipeline, for two different reasons:

* ``apply_spoken_commands`` runs **before** the LLM so the command words
  ("new line", "nouvelle ligne") never reach the model, where they would be
  punctuated as ordinary prose.  It must run **after**
  ``collapse_repetitive_artifacts``, which flattens every run of whitespace
  (``" ".join(out)`` in ``_collapse_word_runs``) and would destroy the
  newlines it inserts.
* ``normalize_numbers`` / ``assemble_entities`` / ``apply_vocabulary`` run
  **after** the LLM.  Post-position is the only one that guarantees the
  invariant: the model can silently undo a pre-pass, but it cannot touch
  what happens after it.

Every language-dependent transform is gated on a resolved ``en``/``fr``
language and is a no-op for anything else.  Whisper handles ~100 languages
and the capture settings default to ``auto``; applying English rules to a
Japanese transcript would corrupt it, so with no positive evidence we do
nothing.
"""

import re
import unicodedata
from dataclasses import dataclass

try:
    from text_to_num import alpha2digit
except ImportError:  # pragma: no cover - dependency is declared in requirements.txt
    alpha2digit = None


# Languages whose keyword tables are implemented below. Anything else
# short-circuits every pass in this module.
SUPPORTED_LANGUAGES = ("en", "fr")


# ── language resolution ───────────────────────────────────────────────


# Characters that essentially only appear in French among the two
# languages we support. Weighted heavily because a single "é" is stronger
# evidence than any individual function word.
_FRENCH_CHARS = frozenset("àâäçéèêëîïôöùûüÿœæ")

# Function words unique to one language. Deliberately excludes tokens that
# are common in BOTH ("a", "on", "en", "or", "plus", "son") — those add
# noise without adding signal.
_FR_MARKERS = frozenset(
    [
        "le",
        "la",
        "les",
        "des",
        "du",
        "une",
        "est",
        "sont",
        "dans",
        "avec",
        "pour",
        "que",
        "qui",
        "quoi",
        "pas",
        "cette",
        "ces",
        "nous",
        "vous",
        "je",
        "tu",
        "il",
        "elle",
        "ils",
        "elles",
        "mais",
        "où",
        "alors",
        "donc",
        "aussi",
        "très",
        "bien",
        "faire",
        "fait",
        "ma",
        "mes",
        "ta",
        "tes",
        "sa",
        "ses",
        "notre",
        "votre",
        "leur",
        "leurs",
        "ça",
        "cela",
        "ainsi",
        "encore",
        "toujours",
        "jamais",
        "chose",
        "choses",
        "aux",
        "au",
        "être",
        "avoir",
        "peut",
        "faut",
        "comme",
        "quand",
        "parce",
    ]
)

_EN_MARKERS = frozenset(
    [
        "the",
        "of",
        "and",
        "to",
        "is",
        "that",
        "it",
        "for",
        "with",
        "as",
        "are",
        "was",
        "this",
        "be",
        "have",
        "has",
        "you",
        "we",
        "they",
        "but",
        "from",
        "what",
        "which",
        "would",
        "could",
        "should",
        "about",
        "there",
        "their",
        "then",
        "than",
        "when",
        "where",
        "will",
        "can",
        "just",
        "like",
        "know",
        "think",
        "need",
        "want",
        "going",
        "really",
        "into",
        "some",
        "more",
        "only",
        "your",
        "our",
        "its",
        "been",
    ]
)


def resolve_language(transcript: str, configured: str | None) -> str | None:
    """Decide which language's rules to apply, or ``None`` to apply none.

    ``configured`` is the user's capture setting. The route already maps
    ``"auto"`` to ``None`` before it reaches the database, so both spellings
    arrive here and both mean "detect it".

    Returns ``"en"``, ``"fr"``, or ``None``. ``None`` is the safe default:
    it disables every language-dependent pass rather than guessing.
    """
    if configured and configured != "auto":
        # An explicit setting wins outright — the user told us.
        code = configured.strip().lower().split("-")[0]
        return code if code in SUPPORTED_LANGUAGES else None

    return _detect_language(transcript)


def _detect_language(text: str) -> str | None:
    """Score fr-vs-en from accents and function words.

    Only ever has to separate two languages, which is why a word-list
    heuristic suffices where a real classifier would be overkill. Returns
    ``None`` when there is no evidence either way, so a transcript in a
    third language falls through untouched.
    """
    if not text:
        return None

    lowered = text.lower()
    words = re.findall(r"[^\W\d_]+", lowered, flags=re.UNICODE)
    if not words:
        return None

    # Accented characters are worth two function words apiece — they are
    # far more discriminating between these two languages.
    fr_score = 2 * sum(1 for ch in lowered if ch in _FRENCH_CHARS)
    fr_score += sum(1 for w in words if w in _FR_MARKERS)
    en_score = sum(1 for w in words if w in _EN_MARKERS)

    if fr_score == en_score:
        return None
    return "fr" if fr_score > en_score else "en"


# ── spoken formatting commands ────────────────────────────────────────


# Determiners that turn a command phrase into a literal noun phrase:
# "a new line of code" is prose, "new line" on its own is a command.
_LITERAL_BEFORE = {
    "en": r"(?<!\ba )(?<!\bthe )(?<!\banother )(?<!\beach )(?<!\bevery )(?<!\bone )(?<!\bthis )(?<!\bthat )",
    "fr": r"(?<!\bune )(?<!\bcette )(?<!\bchaque )",
}

# Prepositions that mark the same thing from the right: "new paragraph in
# the doc", "nouvelle ligne de code".
_LITERAL_AFTER = {
    "en": r"(?!\s+(?:of|in|for|from|about)\b)",
    "fr": r"(?!\s+(?:de|du|des|dans|pour)\b)",
}

# Ordered longest-first so "new paragraph" is matched before "new line"
# would have a chance to partially match something.
_SPOKEN_COMMANDS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    # (spoken phrase regex, replacement, guard against literal usage)
    "en": (
        (r"new\s+paragraph", "\n\n", True),
        (r"new\s+line|newline", "\n", True),
        (r"bullet\s+point", "\n- ", True),
        (r"open\s+paren(?:thesis)?", "(", False),
        (r"close\s+paren(?:thesis)?", ")", False),
        (r"open\s+quote", '"', False),
        (r"close\s+quote", '"', False),
    ),
    # The accented letters below are written as character classes that also
    # admit the bare vowel. Whisper's smaller French models occasionally drop
    # accents, and an unaccented "a la ligne" is far more likely to be a
    # degraded transcription of the command than real French — "va a la
    # ligne" is not a sentence anyone writes.
    "fr": (
        (r"nouveau\s+paragraphe", "\n\n", True),
        # "à la ligne" is the idiomatic French dictation command and is far
        # more common than "nouvelle ligne". Its own determiner is part of
        # the phrase, so the literal-usage guard would misfire — hence False.
        (r"[àa]\s+la\s+ligne", "\n", False),
        (r"nouvelle\s+ligne", "\n", True),
        (r"point\s+de\s+liste|puce", "\n- ", True),
        (r"(?:ouvre[zr]?\s+(?:la\s+)?parenth[èe]se|parenth[èe]se\s+ouvrante)", "(", False),
        (r"(?:ferme[zr]?\s+(?:la\s+)?parenth[èe]se|parenth[èe]se\s+fermante)", ")", False),
        (r"(?:ouvre[zr]?\s+les\s+guillemets|guillemets\s+ouvrants)", '"', False),
        (r"(?:ferme[zr]?\s+les\s+guillemets|guillemets\s+fermants)", '"', False),
    ),
}


def apply_spoken_commands(text: str, lang: str | None) -> str:
    """Turn dictated formatting commands into real formatting.

    Runs before the LLM: the model must never see the words "new line",
    because it would punctuate them as prose rather than obey them.
    """
    if lang not in SUPPORTED_LANGUAGES or not text:
        return text

    out = text
    for phrase, replacement, guarded in _SPOKEN_COMMANDS[lang]:
        before = _LITERAL_BEFORE[lang] if guarded else ""
        after = _LITERAL_AFTER[lang] if guarded else ""
        # Swallow the punctuation and spacing around the command so
        # "...done, new line, then..." doesn't leave a stranded comma.
        pattern = rf"{before}[,;:]?\s*\b(?:{phrase})\b[,;:]?{after}\s*"
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)

    return _tidy_breaks(out)


def _tidy_breaks(text: str) -> str:
    """Collapse the whitespace artifacts that command substitution leaves."""
    # Spaces hugging a newline, and runs of 3+ newlines down to a paragraph.
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── number normalization ──────────────────────────────────────────────


# Private-use codepoint: survives alpha2digit untouched and cannot occur in
# a transcript. Protects "pour cent" / "per cent", which alpha2digit would
# otherwise wreck by converting the bare "cent" to 100.
_PCT = ""

_PERCENT_PATTERNS = {
    "en": r"\bper\s?cent\b|\bpercent\b",
    "fr": r"\bpour\s+cent\b",
}


# Context words after which a spoken "one"/"two" is unambiguously a number
# rather than an article. text2num deliberately refuses to digitize 1 and 2
# in running text — "one more thing" must not become "1 more thing" — so
# these narrow cases have to be handled here instead.
_NUMERIC_CONTEXT = {
    "en": r"versions?|v|steps?|chapters?|pages?|ports?|parts?|phases?|items?|options?|levels?|numbers?",
    "fr": r"versions?|étapes?|chapitres?|pages?|ports?|parties?|phases?|niveaux?|niveau|numéros?",
}

_SMALL_WORDS = {
    "en": {"one": "1", "two": "2"},
    "fr": {"un": "1", "une": "1", "deux": "2"},
}

# Units that likewise force a numeric reading of a small number word.
_SMALL_UNIT_AFTER = {
    "en": r"[ap]\.?m\.?|o'clock|percent",
    "fr": r"heures?|pour\s+cent",
}


def normalize_numbers(text: str, lang: str | None) -> str:
    """Spell out numbers as digits, and tidy the units that follow them.

    The heavy lifting is ``text2num``, which parses both languages natively
    — including the genuinely hard French forms ("quatre-vingt-dix-sept" ->
    97, "zéro virgule deux" -> 0,2). Everything below is repair work around
    its edges.

    One deliberate limit inherited from the library: **1 and 2 are not
    digitized in running text.** "j'ai deux chats" and "one more thing" keep
    their words, because the alternative ("1 more thing") is worse far more
    often than it is better. ``_digitize_small_in_context`` re-adds them for
    the cases where a number is unambiguous ("version two", "two pm").
    """
    if lang not in SUPPORTED_LANGUAGES or not text or alpha2digit is None:
        return text

    protected = re.sub(_PERCENT_PATTERNS[lang], _PCT, text, flags=re.IGNORECASE)

    try:
        converted = alpha2digit(protected, lang)
    except Exception:
        # text2num raises on some malformed input; a failed conversion must
        # never cost the user their transcript.
        converted = protected

    out = re.sub(rf"\s*{_PCT}", "%", converted)
    out = _digitize_small_in_context(out, lang)
    out = _merge_year_pairs(out)
    out = _compact_magnitude(out)
    out = _compact_clock(out, lang)
    return _normalize_versions(out)


def _digitize_small_in_context(text: str, lang: str) -> str:
    """Digitize "one"/"two" only where they cannot be articles."""
    words = _SMALL_WORDS[lang]
    alternation = "|".join(words)

    def _swap_after(match: re.Match) -> str:
        return f"{match.group(1)} {words[match.group(2).lower()]}"

    text = re.sub(
        rf"\b({_NUMERIC_CONTEXT[lang]})\s+({alternation})\b",
        _swap_after,
        text,
        flags=re.IGNORECASE,
    )

    def _swap_before(match: re.Match) -> str:
        return f"{words[match.group(1).lower()]} {match.group(2)}"

    return re.sub(
        rf"\b({alternation})\s+({_SMALL_UNIT_AFTER[lang]})\b",
        _swap_before,
        text,
        flags=re.IGNORECASE,
    )


def _merge_year_pairs(text: str) -> str:
    """ "twenty twenty five" -> alpha2digit "20 25" -> "2025".

    Spoken years arrive as two independent numbers because that is what they
    literally are. Bounded to 19xx/20xx with a two-digit tail so ordinary
    adjacent numbers ("20 5") are never merged.
    """
    return re.sub(r"\b(19|20)\s+(\d{2})\b", r"\1\2", text)


def _compact_magnitude(text: str) -> str:
    """ "400 k stars" -> "400k stars".

    Only ``k``. "m" and "b" are ambiguous against real units (metres,
    "3 m of cable"), and alpha2digit already expands "million"/"milliard"
    to full digits, so there is nothing left for them to do.
    """
    return re.sub(r"(\d)\s+([kK])\b", r"\1\2", text)


def _compact_clock(text: str, lang: str) -> str:
    """ "3 pm" -> "3pm". French "6 heures" is already correct, so it is left alone."""
    if lang != "en":
        return text
    return re.sub(r"(\d{1,2})\s+([ap]\.?m\.?)\b", r"\1\2", text, flags=re.IGNORECASE)


def _normalize_versions(text: str) -> str:
    """ "version 0,2" -> "v0.2".

    Version numbers use a dot in every language, so this is also where the
    French decimal comma gets converted — but *only* here. In plain French
    prose "0,2" is correct and must stay.
    """

    def _rewrite(match: re.Match) -> str:
        return "v" + match.group(2).replace(",", ".")

    return re.sub(r"\b(versions?|v)\s+(\d+(?:[.,]\d+)*)", _rewrite, text, flags=re.IGNORECASE)


# ── email / URL / path assembly ───────────────────────────────────────


# The safety net for this whole section. English "at" and French "point"
# are ordinary words; converting them on sight would corrupt normal prose
# ("that's a good point", "meet me at noon"). So a candidate is only
# rewritten when it terminates in a known TLD or file extension — which
# ordinary prose never does.
#
# Two sets, because the two rules carry different evidence. An *email*
# arrives with an explicit "at"/"arobase" word, which is already strong
# proof of intent, so it may use the full list. A *bare domain* has no such
# marker, so it must use the strict list — otherwise "un bon point de vue"
# becomes "un bon.de vue" on the German ccTLD, and "check it out" becomes
# "check.it out". Every two-letter ccTLD that is also a common English or
# French word is therefore excluded from the strict set.
_TLDS_STRICT = frozenset(
    [
        "com",
        "org",
        "net",
        "io",
        "dev",
        "app",
        "ai",
        "xyz",
        "cloud",
        "tech",
        "info",
        "edu",
        "gov",
        "fr",
        "uk",
        "ca",
        "jp",
        "cn",
        "br",
        "nl",
        "se",
        "ch",
        "eu",
        "dk",
        "cz",
        "gr",
        "ie",
        "il",
        "kr",
        "mx",
        "nz",
        "tr",
        "za",
    ]
)

_AMBIGUOUS_TLDS = frozenset(
    [
        "co",
        "me",
        "us",
        "de",
        "es",
        "it",
        "in",
        "is",
        "so",
        "no",
        "at",
        "be",
        "do",
        "or",
        "on",
        "my",
        "sh",
        "tv",
        "ru",
        "pl",
        "pt",
        "pe",
        "la",
        "si",
        "am",
    ]
)

_TLDS_ALL = _TLDS_STRICT | _AMBIGUOUS_TLDS

_EXTENSIONS = frozenset(
    [
        "py",
        "js",
        "ts",
        "tsx",
        "jsx",
        "json",
        "md",
        "txt",
        "rs",
        "go",
        "rb",
        "java",
        "c",
        "cpp",
        "h",
        "hpp",
        "css",
        "scss",
        "html",
        "htm",
        "yml",
        "yaml",
        "toml",
        "cfg",
        "ini",
        "sh",
        "bash",
        "zsh",
        "sql",
        "xml",
        "csv",
        "lock",
        "env",
        "gitignore",
        "pdf",
        "png",
        "jpg",
        "svg",
        "wav",
        "mp3",
        "mp4",
        "zip",
        "tar",
        "gz",
        "log",
        "conf",
    ]
)

_DOT_WORDS = {"en": r"dot", "fr": r"point"}
_AT_WORDS = {"en": r"at", "fr": r"aro?bases?"}
_SLASH_WORDS = {"en": r"(?:forward\s+)?slash", "fr": r"(?:slash|barre\s+oblique)"}
_UNDERSCORE_WORDS = {"en": r"underscore", "fr": r"(?:tiret\s+bas|underscore|souligné)"}
# "\S?" stands in for the elision apostrophe so the pattern matches both the
# ASCII quote and the U+2019 Whisper actually emits, without embedding a
# character that is visually confusable with the ASCII one in source.
_DASH_WORDS = {"en": r"(?:dash|hyphen)", "fr": r"(?:tiret|trait\s+d\S?union)"}


def assemble_entities(text: str, lang: str | None) -> str:
    """Rebuild emails, URLs, file names, and paths from dictated punctuation.

    Absorbs the dictated-punctuation rules that used to live in the
    ``_PRESERVE_TECHNICAL`` prompt fragment. Doing it here is both exact and
    free, where the prompt version was neither.
    """
    if lang not in SUPPORTED_LANGUAGES or not text:
        return text

    dot, at = _DOT_WORDS[lang], _AT_WORDS[lang]
    slash, under, dash = _SLASH_WORDS[lang], _UNDERSCORE_WORDS[lang], _DASH_WORDS[lang]

    seg = r"[A-Za-z0-9][A-Za-z0-9-]*"
    # The TLD is baked into the pattern rather than checked in the callback
    # so the engine backtracks to the correct span. Checking afterwards and
    # bailing out would consume the text up to the failed match, and the
    # real address just past it would never be tried.
    tld_all = "|".join(sorted(_TLDS_ALL))
    tld_strict = "|".join(sorted(_TLDS_STRICT))

    # Email: local part, an "at" word, then a dotted domain ending in a TLD.
    # The trailing lookahead rejects a candidate whose "domain" is itself
    # followed by another at-word — in "email me at ada dot io at example dot com"
    # the first "at" belongs to the English verb phrase, not the address.
    text = re.sub(
        rf"\b({seg}(?:\s+{dot}\s+{seg})*)\s+{at}\s+"
        rf"({seg}(?:\s+{dot}\s+{seg})*\s+{dot}\s+(?:{tld_all}))\b(?!\s+{at}\b)",
        lambda m: _join_dots(m.group(1), dot) + "@" + _join_dots(m.group(2), dot),
        text,
        flags=re.IGNORECASE,
    )

    # Bare domain, optionally with a slashed path. Strict TLD list only.
    text = re.sub(
        rf"\b({seg}(?:\s+{dot}\s+{seg})*\s+{dot}\s+(?:{tld_strict}))((?:\s+{slash}\s+[A-Za-z0-9._-]+)*)\b",
        lambda m: _join_dots(m.group(1), dot) + re.sub(rf"\s+{slash}\s+", "/", m.group(2), flags=re.IGNORECASE),
        text,
        flags=re.IGNORECASE,
    )

    # Bare file name: "index dot tsx". Gated on the extension list.
    text = re.sub(
        rf"\b({seg})\s+{dot}\s+({seg})\b",
        lambda m: f"{m.group(1)}.{m.group(2)}" if m.group(2).lower() in _EXTENSIONS else m.group(0),
        text,
        flags=re.IGNORECASE,
    )

    # Path: "src slash components". Needs at least one slash word, and both
    # sides must be bare identifiers.
    text = re.sub(
        rf"\b({seg}(?:\s+{slash}\s+{seg})+)\b",
        lambda m: re.sub(rf"\s+{slash}\s+", "/", m.group(1), flags=re.IGNORECASE),
        text,
        flags=re.IGNORECASE,
    )

    # Identifier joiners, only between two bare word tokens.
    text = re.sub(rf"\b({seg})\s+{under}\s+({seg})\b", r"\1_\2", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b({seg})\s+{dash}\s+({seg})\b", r"\1-\2", text, flags=re.IGNORECASE)

    return text


def _join_dots(fragment: str, dot: str) -> str:
    return re.sub(rf"\s+{dot}\s+", ".", fragment, flags=re.IGNORECASE)


# ── custom vocabulary ─────────────────────────────────────────────────


@dataclass(frozen=True)
class VocabEntry:
    """One user-defined replacement.

    Deliberately a plain dataclass rather than the SQLAlchemy row so this
    module stays importable without the database layer.
    """

    spoken: str
    written: str
    language: str = "all"  # "en" | "fr" | "all"
    enabled: bool = True


def apply_vocabulary(text: str, entries: list[VocabEntry], lang: str | None) -> str:
    """Apply the user's replacements last, so their list always wins.

    Matching is case-insensitive on word boundaries and NFC-normalized, so
    a French entry typed with a composed "é" still matches a decomposed one
    coming out of the model.
    """
    if not entries or not text:
        return text

    out = unicodedata.normalize("NFC", text)
    for entry in entries:
        if not entry.enabled or not entry.spoken:
            continue
        if entry.language != "all" and lang is not None and entry.language != lang:
            continue
        spoken = unicodedata.normalize("NFC", entry.spoken).strip()
        if not spoken:
            continue
        out = re.sub(
            rf"(?<!\w){re.escape(spoken)}(?!\w)",
            entry.written.replace("\\", r"\\"),
            out,
            flags=re.IGNORECASE,
        )
    return out
