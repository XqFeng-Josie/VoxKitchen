"""Language code normalization.

Single source of truth for converting language codes and names from any
operator or model output into a canonical lowercase full name.

Examples::

    normalize_language("zh")       -> "chinese"
    normalize_language("ZH-CN")    -> "chinese"
    normalize_language("zh-HK")    -> "cantonese"
    normalize_language("Chinese")  -> "chinese"
    normalize_language("en-AU")    -> "english"
    normalize_language(None)       -> None
    normalize_language("unknown")  -> None

Unknown inputs (not in the alias table) are returned as ``None`` so callers
always get a clean, intentional value or nothing.
"""

from __future__ import annotations

import re

# Canonical name → codes and other names, separated by spaces. Covers every
# language that Whisper and VoxLingua107 (speechbrain_langid) can detect.
# Codes are written without hyphens; the canonical name is always accepted.
_LANGUAGES: dict[str, str] = {
    # Traditional characters and Taiwan do not mean Cantonese; Hong Kong does.
    "chinese": "zh zhcn zhtw zhsg zhhans zhhant cmn mandarin",
    "cantonese": "yue zhyue zhhk zhmo",
    "abkhazian": "ab",
    "afrikaans": "af",
    "albanian": "sq",
    "amharic": "am",
    "arabic": "ar",
    "armenian": "hy",
    "assamese": "as",
    "azerbaijani": "az",
    "bashkir": "ba",
    "basque": "eu",
    "belarusian": "be",
    "bengali": "bn bangla",
    "bosnian": "bs",
    "breton": "br",
    "bulgarian": "bg",
    "burmese": "my myanmar",
    "catalan": "ca valencian",
    "cebuano": "ceb",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl flemish",
    "english": "en",
    "esperanto": "eo",
    "estonian": "et",
    "faroese": "fo",
    "filipino": "fil tl tagalog",
    "finnish": "fi",
    "french": "fr",
    "galician": "gl",
    "georgian": "ka",
    "german": "de",
    "greek": "el",
    "guarani": "gn",
    "gujarati": "gu",
    "haitian creole": "ht haitian",
    "hausa": "ha",
    "hawaiian": "haw",
    "hebrew": "he iw",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "interlingua": "ia",
    "italian": "it",
    "japanese": "ja",
    "javanese": "jv jw",
    "kannada": "kn",
    "kazakh": "kk",
    "khmer": "km",
    "korean": "ko",
    "lao": "lo",
    "latin": "la",
    "latvian": "lv",
    "lingala": "ln",
    "lithuanian": "lt",
    "luxembourgish": "lb letzeburgesch",
    "macedonian": "mk",
    "malagasy": "mg",
    "malay": "ms",
    "malayalam": "ml",
    "maltese": "mt",
    "manx": "gv",
    "maori": "mi",
    "marathi": "mr",
    "mongolian": "mn",
    "nepali": "ne",
    "norwegian": "no nb nn nynorsk bokmal",
    "occitan": "oc",
    "pashto": "ps pushto",
    "persian": "fa farsi",
    "polish": "pl",
    "portuguese": "pt",
    "punjabi": "pa panjabi",
    "romanian": "ro moldavian moldovan",
    "russian": "ru",
    "sanskrit": "sa",
    "scots": "sco",
    "serbian": "sr",
    "shona": "sn",
    "sindhi": "sd",
    "sinhala": "si sinhalese",
    "slovak": "sk",
    "slovenian": "sl",
    "somali": "so",
    "spanish": "es castilian",
    "sundanese": "su",
    "swahili": "sw",
    "swedish": "sv",
    "tajik": "tg",
    "tamil": "ta",
    "tatar": "tt",
    "telugu": "te",
    "thai": "th",
    "tibetan": "bo",
    "turkish": "tr",
    "turkmen": "tk",
    "ukrainian": "uk",
    "urdu": "ur",
    "uzbek": "uz",
    "vietnamese": "vi",
    "waray": "war",
    "welsh": "cy",
    "yiddish": "yi",
    "yoruba": "yo",
}

_ALIASES: dict[str, str] = {
    alias: name
    for name, aliases in _LANGUAGES.items()
    for alias in (name.replace(" ", ""), *aliases.split())
}

# "en-AU", "sr_Latn", "es-419": a language code with a script or region.
_TAG_RE = re.compile(r"([a-z]{2,3})[-_]([a-z]{4}|[a-z]{2}|\d{3})([-_].*)?")


def normalize_language(lang: str | None) -> str | None:
    """Return the canonical lowercase full language name, or ``None``.

    Accepts ISO 639-1 codes, BCP-47 tags, and full English names in any
    capitalisation. Returns ``None`` for ``None`` input and for any value
    not in the alias table (e.g. ``"unknown"``, ``"auto"``).

    The canonical form is the lowercase full English name (``"chinese"``,
    ``"english"``, etc.) — consistent with how the field is stored in
    ``Supervision.language``.
    """
    if not lang:
        return None
    tag = lang.strip().lower()
    name = _ALIASES.get(re.sub(r"[-_ ]", "", tag))
    if name is None and (match := _TAG_RE.fullmatch(tag)):
        name = _ALIASES.get(match[1])
    return name
