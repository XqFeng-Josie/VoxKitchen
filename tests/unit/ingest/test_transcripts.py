"""Unit tests for voxkitchen.ingest.transcripts."""

from __future__ import annotations

from pathlib import Path

import pytest
from voxkitchen.ingest.transcripts import read_subtitles, read_text


def _read(tmp_path: Path, name: str, content: str) -> list[tuple[float, float, str]]:
    path = tmp_path / name
    path.write_bytes(content.encode())
    return [(c.start, c.end, c.text) for c in read_subtitles(path)]


def test_srt_from_the_wild(tmp_path: Path) -> None:
    content = (
        "\ufeff1\r\n00:00:01,000 --> 00:00:02,500  X1:40 X2:600 Y1:20 Y2:50\r\n"
        "{\\an8}<i>Hello</i>\r\nthere,<br>you\r\n\r\n"
        # text that is only a number, then no empty line before the next cue
        "2\r\n00:00:03,000 --> 00:00:04,000\r\n42\r\n"
        "3\r\n01:00:00.5 --> 01:00:01\r\n<font color='#fff'>R&amp;D</font>\r\n\r\n"
        "4\r\n01:00:02,000 --> 01:00:03,000\r\n<b> </b>\r\n"
    )
    assert _read(tmp_path, "a.srt", content) == [
        (1.0, 2.5, "Hello there, you"),
        (3.0, 4.0, "42"),
        (3600.5, 3601.0, "R&D"),
        (3602.0, 3603.0, ""),
    ]


def test_srt_keeps_text_after_an_empty_line(tmp_path: Path) -> None:
    content = (
        "1\n00:00:01,000 --> 00:00:02,000\none\n\ntwo\n\n2\n00:00:03,000 --> 00:00:04,000\nx\n"
    )
    assert _read(tmp_path, "a.srt", content) == [(1.0, 2.0, "one two"), (3.0, 4.0, "x")]


def test_vtt_text_is_only_that_of_the_cues(tmp_path: Path) -> None:
    content = (
        "WEBVTT - title\nKind: captions\n\nSTYLE\n::cue { color: red }\n\n"
        "intro\n00:01.000 --> 00:02.000 align:start position:0%\n"
        # YouTube starts cues with a line that holds one space
        " \nhello<00:00:01.500><c.yellow> world</c>\n\n"
        "NOTE\nnot spoken\n\n"
        "00:00:03.000 --> 00:00:04.000\n<ruby>漢字<rt>かんじ</rt></ruby>\n"
    )
    # Many tools save WebVTT under the name .srt.
    for name in ("a.vtt", "a.srt"):
        assert _read(tmp_path, name, content) == [(1.0, 2.0, "hello world"), (3.0, 4.0, "漢字")]


def test_vtt_voice_tags_name_the_speaker(tmp_path: Path) -> None:
    path = tmp_path / "a.vtt"
    path.write_text(
        "WEBVTT\n\n00:01.000 --> 00:02.000\n<v.loud Ann Lee>Hi</v>\n\n"
        "00:03.000 --> 00:04.000\n<v Ann Lee>- Hi\n<v Bob>- Hello\n\n"
        "00:05.000 --> 00:06.000\nBye\n"
    )
    cues = [(c.speaker, c.text) for c in read_subtitles(path)]
    # Nobody knows which part of the second cue is whose.
    assert cues == [("Ann Lee", "Hi"), (None, "- Hi - Hello"), (None, "Bye")]


def test_text_that_looks_like_markup_stays(tmp_path: Path) -> None:
    text = "if a < b and c > d <unk> {really} AT&T"
    content = f"1\n00:00:01,000 --> 00:00:02,000\n{text}\n"
    assert _read(tmp_path, "a.srt", content) == [(1.0, 2.0, text)]


def test_unreadable_times_are_an_error(tmp_path: Path) -> None:
    """Skipping the line would add its text to the cue before."""
    content = "1\n00:00:01,000 --> 00:00:02,000\none\n\n2\n00:00:03:000 --> 00:00:04:000\ntwo\n"
    with pytest.raises(ValueError, match=r"a\.srt, line 6"):
        _read(tmp_path, "a.srt", content)


@pytest.mark.parametrize(
    ("encoding", "text"), [("gb18030", "大家好"), ("utf-16", "hello"), ("utf-16-le", "hello")]
)
def test_other_encodings_are_an_error_that_names_the_file(
    tmp_path: Path, encoding: str, text: str
) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(text.encode(encoding))
    with pytest.raises(ValueError, match=r"a\.txt is not UTF-8"):
        read_text(path)
