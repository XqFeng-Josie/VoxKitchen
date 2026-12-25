"""Operators that write a cut to a new file must move its annotations along.

Regression: a supervision at 1-4 s of a recording stayed at 1-4 s after the cut
had been written to its own 3 s file, and kept pointing at the old recording.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import recording_from_file

SR = 16000


@pytest.fixture
def cut(tmp_path: Path) -> Cut:
    """A cut over 1-4 s of a 10 s file, annotated over all of it and over 2-3 s."""
    path = tmp_path / "long.wav"
    sf.write(path, 0.1 * np.random.default_rng(0).standard_normal(10 * SR), SR)
    rec = recording_from_file(path)
    return Cut(
        id="c",
        recording_id=rec.id,
        start=1.0,
        duration=3.0,
        recording=rec,
        supervisions=[
            Supervision(id="all", recording_id=rec.id, start=1.0, duration=3.0, text="a b"),
            Supervision(id="part", recording_id=rec.id, start=2.0, duration=1.0, speaker="x"),
        ],
        custom={"word_alignments": [{"text": "a", "start": 0.9, "end": 1.8}]},
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_asr",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


@pytest.mark.parametrize(
    ("op_name", "args", "tempo"),
    [
        ("resample", {"target_sr": 8000}, 1.0),
        ("channel_merge", {}, 1.0),
        ("loudness_normalize", {}, 1.0),
        ("ffmpeg_convert", {"target_format": "wav"}, 1.0),
        ("volume_perturb", {}, 1.0),
        ("speed_perturb", {"factors": [0.9]}, 0.9),
        ("speed_perturb", {"factors": [1.25]}, 1.25),
    ],
)
def test_annotations_follow_the_audio(
    op_name: str, args: dict, tempo: float, cut: Cut, make_run_context
) -> None:
    if op_name in {"resample", "speed_perturb"}:
        pytest.importorskip("torchaudio")
    op_cls = get_operator(op_name)
    op = op_cls(op_cls.config_cls(**args), make_run_context("stage"))
    op.setup()
    (out,) = op.process(CutSet([cut]))

    assert {s.recording_id for s in out.supervisions} == {out.recording_id}
    whole, part = out.supervisions
    assert (whole.start, whole.duration) == pytest.approx((0.0, out.duration), abs=2e-3)
    assert (part.start, part.duration) == pytest.approx((1 / tempo, 1 / tempo), abs=2e-3)
    word = out.custom["word_alignments"][0]
    assert (word["start"], word["end"]) == pytest.approx((0.9 / tempo, 1.8 / tempo), abs=2e-3)
    # The input cut is untouched.
    assert cut.supervisions[1].start == 2.0
