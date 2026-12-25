"""Transcript helpers."""

from __future__ import annotations

import re
from bisect import bisect_right, insort
from collections import Counter
from collections.abc import Container

from voxkitchen.schema.cut import Cut
from voxkitchen.schema.supervision import Supervision

# Regex character class of the scripts written without spaces between words:
# Chinese and Japanese, with their punctuation and fullwidth forms. Hangul is
# left out on purpose, Korean separates words with spaces.
CJK_CHARS = (
    "\u2e80-\u2fdf"  # radicals
    "\u3000-\u312f"  # punctuation, hiragana, katakana, bopomofo
    "\u31a0-\u31ff"  # bopomofo and katakana extensions
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af"  # ideographs
    "\ufe30-\ufe4f\uff01-\uff9f"  # vertical, fullwidth and halfwidth forms
)
_CJK_RE = re.compile(f"[{CJK_CHARS}]")
_SEGMENT_ID_RE = re.compile(r"(.+)_\d+")


def unused_name(name: str, taken: Container[str]) -> str:
    """Return ``name``, with a number appended if it is taken."""
    candidate, n = name, 2
    while candidate in taken:
        candidate, n = f"{name}-{n}", n + 1
    return candidate


def cut_text(cut: Cut) -> str | None:
    """Return the transcript of the whole cut, or None if it has no text.

    A cut can hold several texts for two reasons, which their times tell apart:

    - Texts that follow each other are parts of one transcript, such as the
      segments of a Whisper-style operator or the turns of a conversation. They
      are joined.
    - Texts that cover the same speech are versions of it, such as a reference
      next to an ASR result, or a translation. The first version is returned.
    """
    versions: dict[tuple[str, int], dict[str, Supervision]] = {}  # each maps id → text
    runs: Counter[str] = Counter()
    for sup in cut.supervisions:
        if sup.text and sup.text.strip():
            # Segments of one ASR run are called <prefix>_0, <prefix>_1, ... The
            # same id again means that the operator ran a second time.
            segment = _SEGMENT_ID_RE.fullmatch(sup.id)
            prefix = segment[1] if segment else sup.id
            if sup.id in versions.get((prefix, runs[prefix]), {}):
                runs[prefix] += 1
            versions.setdefault((prefix, runs[prefix]), {})[sup.id] = sup
    if not versions:
        return None

    chosen: list[Supervision] = []  # ordered by start

    def _already_covered(sup: Supervision, *, untimed: bool) -> bool:
        # The chosen texts hardly overlap, so it is enough to look at the neighbours.
        i = bisect_right(chosen, sup.start, key=_start)
        neighbours = chosen[max(0, i - 1) : i + 1]
        return any(_same_speech(sup, other, untimed=untimed) for other in neighbours)

    for version in versions.values():
        # All or nothing: half of another version would repeat or skip words.
        if any(_already_covered(sup, untimed=True) for sup in version.values()):
            continue
        for sup in version.values():
            if not _already_covered(sup, untimed=False):
                insort(chosen, sup, key=_start)

    joined = ""
    for sup in chosen:
        text = (sup.text or "").strip()
        if joined and not (_CJK_RE.match(joined[-1]) and _CJK_RE.match(text[0])):
            joined += " "
        joined += text
    return joined


def _start(sup: Supervision) -> float:
    return sup.start


def _same_speech(a: Supervision, b: Supervision, *, untimed: bool) -> bool:
    """True if two texts share most of the time of the shorter one.

    Less is normal: segment borders are imprecise and speakers interrupt each
    other. Texts without a duration cannot be compared, the result is ``untimed``.
    """
    if a.duration <= 0 or b.duration <= 0:
        return untimed
    shared = min(a.start + a.duration, b.start + b.duration) - max(a.start, b.start)
    return shared > 0.5 * min(a.duration, b.duration)
