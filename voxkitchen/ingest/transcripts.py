"""Read transcript and subtitle files that lie next to the audio."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

SUBTITLE_EXTENSIONS = {".srt", ".vtt"}

_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)"  # WebVTT may leave out the hours
_TIMING_RE = re.compile(rf"\s*{_TIME}\s*-->\s*{_TIME}(?:\s|$)")
_ANY_TIMING_RE = re.compile(r"\s*\d.*-->")

_VOICE_RE = re.compile(r"<v(?:\.[^\s>]*)?\s+([^>]+)>")
# Only the tags of the two formats: tokens such as <unk> belong to the text.
_MARKUP_RE = re.compile(
    r"<rt>.*?</rt>"  # the reading of a word that is there already
    r"|</?(?:b|c|em|font|i|lang|rt|ruby|s|span|strong|u|v)(?:[\s./][^>]*)?>"
    r"|<\d[\d:.]*>"  # time of a single word
    r"|\{\\[^}]*\}",  # position or style, such as {\an8}
    re.IGNORECASE | re.DOTALL,
)
_ENTITY_RE = re.compile(r"&#?\w+;")


@dataclass(frozen=True)
class Cue:
    """One subtitle. Times are in seconds."""

    number: int  # position in the file, from 1
    start: float
    end: float
    text: str  # on one line, may be empty
    speaker: str | None = None


def read_text(path: Path) -> str:
    """Return the content of a UTF-8 file, with or without BOM."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:  # UTF-16 without BOM can pass as UTF-8
        raise ValueError(
            f"{path} is not UTF-8 text. Convert it, for example with "
            "`iconv -f GB18030 -t UTF-8` (put its own encoding after -f)"
        )
    return text


def read_subtitles(path: Path) -> list[Cue]:
    """Return the cues of an SRT or WebVTT file, in the order of the file."""
    text = read_text(path)
    # Files with the wrong extension are common, the first line is reliable.
    is_vtt = text.startswith("WEBVTT")

    timings: list[tuple[float, float]] = []
    bodies: list[list[str]] = []
    in_cue = False
    for number, line in enumerate(text.split("\n"), start=1):
        if match := _TIMING_RE.match(line):
            # The line before is the number of this cue, not text of the last one.
            if in_cue and bodies[-1] and bodies[-1][-1].strip().isdigit():
                bodies[-1].pop()
            timings.append((_seconds(*match.groups()[:3]), _seconds(*match.groups()[3:])))
            bodies.append([])
            in_cue = True
        elif _ANY_TIMING_RE.match(line):
            raise ValueError(f"{path}, line {number}: cannot read the times {line.strip()!r}")
        elif is_vtt and not line:
            in_cue = False  # what follows can be a comment, a style or a cue name
        elif in_cue:
            bodies[-1].append(line)

    return [
        _cue(number, start, end, "\n".join(body))
        for number, ((start, end), body) in enumerate(zip(timings, bodies, strict=True), start=1)
    ]


def _seconds(hours: str | None, minutes: str, seconds: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds.replace(",", "."))


def _cue(number: int, start: float, end: float, body: str) -> Cue:
    speakers = {_plain(name) for name in _VOICE_RE.findall(body)}
    return Cue(
        number=number,
        start=start,
        end=end,
        text=_plain(body),
        # With several voices in one cue, nobody knows who speaks when.
        speaker=speakers.pop() if len(speakers) == 1 else None,
    )


def _plain(text: str) -> str:
    """Remove markup and put the text on one line."""
    # A line break in the source or <br> separates words, other tags do not.
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _ENTITY_RE.sub(lambda entity: html.unescape(entity[0]), _MARKUP_RE.sub("", text))
    return " ".join(text.split())
