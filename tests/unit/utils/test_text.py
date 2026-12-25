"""The transcript of a cut that ASR split into several supervisions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.text import cut_text


def _cut(*texts: tuple[str, float, float, str | None]) -> Cut:
    return Cut(
        id="c",
        recording_id="rec",
        start=0.0,
        duration=9.0,
        supervisions=[
            Supervision(id=sid, recording_id="rec", start=start, duration=end - start, text=text)
            for sid, start, end, text in texts
        ],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


@pytest.mark.parametrize(
    ("supervisions", "expected"),
    [
        ([], None),
        ([("c__asr_0", 0, 1, None), ("c__asr_1", 1, 2, "  ")], None),
        (
            [("c__asr_0", 0, 3, " hello there"), ("c__asr_1", 3, 5, " general kenobi")],
            "hello there general kenobi",
        ),
        ([("c__asr_0", 0, 2, "今天天气"), ("c__asr_1", 2, 4, "很好。")], "今天天气很好。"),
        ([("c__asr_0", 0, 2, "你好"), ("c__asr_1", 2, 4, "world")], "你好 world"),
        # segments may overlap a little, and any ids can follow each other
        ([("a", 0, 3, "are you"), ("b", 2.8, 5, "yes")], "are you yes"),
        ([("turn-2", 3, 5, "fine"), ("turn-1", 0, 3, "how are you")], "how are you fine"),
        ([("anna_1", 0, 3, "how are you"), ("bob_1", 3, 5, "fine")], "how are you fine"),
        # texts without times, such as the input of a TTS pipeline
        ([("line_0", 0, 0, "first"), ("line_1", 0, 0, "second")], "first second"),
        ([("en", 0, 0, "hello"), ("de", 0, 0, "hallo")], "hello"),
    ],
)
def test_parts_of_one_transcript_are_joined(
    supervisions: list[tuple[str, float, float, str | None]], expected: str | None
) -> None:
    assert cut_text(_cut(*supervisions)) == expected


@pytest.mark.parametrize(
    "supervisions",
    [
        # a dataset transcript next to an ASR result
        [("c__gt", 0, 5, "hello there"), ("c__asr_0", 0, 2, "hello"), ("c__asr_1", 2, 5, "there")],
        # two ASR stages, whose results may be interleaved
        [("c__one_0", 0, 2, "hello"), ("c__two_0", 0, 5, "hallo"), ("c__one_1", 2, 5, "there")],
        # one ASR stage that ran twice, with other segment borders and a longer end
        [
            ("c__asr_0", 0, 5, "hello there"),
            ("c__asr_0", 0, 4, "hallo"),
            ("c__asr_1", 4, 8, "their"),
            ("c__asr_2", 8, 9, "bye"),
        ],
        # a translation whose ids look like segments
        [("utt1_0", 0, 5, "hello there"), ("utt1_1", 0, 5, "guten tag")],
    ],
)
def test_other_versions_of_the_same_speech_are_not_added(
    supervisions: list[tuple[str, float, float, str | None]],
) -> None:
    assert cut_text(_cut(*supervisions)) == "hello there"
