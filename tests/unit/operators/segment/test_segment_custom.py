"""Splitting a cut must not hand down what was computed on the whole cut."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import soundfile as sf
from voxkitchen.operators.registry import get_operator
from voxkitchen.pipeline.context import RunContext
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import recording_from_file


@pytest.mark.parametrize(
    ("op", "args", "module"),
    [
        ("fixed_segment", {"segment_duration": 1.0}, "voxkitchen"),
        ("webrtc_vad", {}, "webrtcvad"),
        ("silence_split", {}, "librosa"),
        ("silero_vad", {}, "silero_vad"),
    ],
)
def test_segments_do_not_inherit_content_fields(
    tmp_path: Path, op: str, args: dict[str, object], module: str
) -> None:
    pytest.importorskip(module)
    # 30 s in: the recording starts with music
    audio, sr = sf.read(
        "examples/demo_data/demo1.opus", dtype="float32", start=48000 * 30, frames=48000 * 8
    )
    wav = tmp_path / "speech.wav"
    sf.write(wav, audio, sr)
    rec = recording_from_file(wav)
    cut = Cut(
        id="speech",
        recording_id=rec.id,
        start=0.0,
        duration=rec.duration,
        recording=rec,
        supervisions=[],
        custom={
            "word_alignments": [{"text": "a", "start": 0.0, "end": 9.0}],
            "speaker_embedding": [0.1],
            "reference_text": "the whole recording",
            "origin_start": 2.0,
            "session": "s1",
        },
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )
    ctx = RunContext(
        work_dir=tmp_path,
        pipeline_run_id="run-x",
        stage_index=1,
        stage_name="seg",
        num_gpus=0,
        num_cpu_workers=1,
        gc_mode="keep",
        device="cpu",
    )
    op_cls = get_operator(op)
    operator = op_cls(op_cls.config_cls.model_validate(args), ctx)
    operator.setup()
    children = list(operator.process(CutSet([cut])))
    assert children
    assert all(c.custom == {"origin_start": 2.0, "session": "s1"} for c in children)
