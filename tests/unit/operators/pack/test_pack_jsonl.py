"""Unit tests for pack_jsonl operator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from voxkitchen.operators.pack.pack_jsonl import (
    PackJsonlConfig,
    PackJsonlOperator,
)
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import recording_from_file


def _cut_from_path(audio_path: Path) -> Cut:
    rec = recording_from_file(audio_path)
    return Cut(
        id=f"cut-{rec.id}",
        recording_id=rec.id,
        start=0.0,
        duration=rec.duration,
        recording=rec,
        supervisions=[],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def test_pack_jsonl_is_registered() -> None:
    assert get_operator("pack_jsonl") is PackJsonlOperator


def test_pack_jsonl_produces_no_audio() -> None:
    assert PackJsonlOperator.produces_audio is False


def test_pack_jsonl_writes_output_file(
    mono_wav_16k: Path, tmp_path: Path, make_run_context
) -> None:
    """pack_jsonl writes a manifest.jsonl file with one line per cut."""
    ctx = make_run_context("pack")
    cut = _cut_from_path(mono_wav_16k)
    cs = CutSet([cut])

    output_path = tmp_path / "manifest.jsonl"
    config = PackJsonlConfig(output_path=str(output_path))
    op = PackJsonlOperator(config, ctx=ctx)
    op.process(cs)

    assert output_path.exists()
    lines = output_path.read_text().strip().splitlines()
    assert len(lines) == 1

    row = json.loads(lines[0])
    assert "id" in row
    assert "duration" in row
    assert row["duration"] > 0


def test_pack_jsonl_returns_all_cuts(mono_wav_16k: Path, tmp_path: Path, make_run_context) -> None:
    """pack_jsonl returns the same number of cuts it received."""
    ctx = make_run_context("pack")
    cut = _cut_from_path(mono_wav_16k)
    cs = CutSet([cut])

    output_path = tmp_path / "out.jsonl"
    config = PackJsonlConfig(output_path=str(output_path))
    op = PackJsonlOperator(config, ctx=ctx)
    result = list(op.process(cs))

    assert len(result) == 1


def test_pack_jsonl_locates_audio_and_original_position(mono_wav_16k: Path, tmp_path: Path) -> None:
    from voxkitchen.operators.pack.pack_jsonl import _flatten_cut

    cut = _cut_from_path(mono_wav_16k)
    # A 0.25 s slice of a file that itself starts 10 s into the source.
    sliced = cut.model_copy(update={"start": 0.5, "duration": 0.25, "custom": {"origin_start": 10}})
    row = _flatten_cut(sliced)
    assert row["audio_filepath"] == str(mono_wav_16k)
    assert (row["offset"], row["duration"]) == (0.5, 0.25)
    assert (row["start"], row["end"]) == (10.5, 10.75)


def test_pack_jsonl_ids_are_unique_for_segments_of_one_file(mono_wav_16k: Path) -> None:
    """Regression: every VAD segment got the filename of its parent as id."""
    from voxkitchen.operators.pack.pack_jsonl import _flatten_cut

    cut = _cut_from_path(mono_wav_16k)
    segments = [
        cut.model_copy(update={"id": f"{cut.id}__svad{i}", "start": i * 0.3, "duration": 0.3})
        for i in range(3)
    ]
    assert len({_flatten_cut(s)["id"] for s in segments}) == 3


def test_pack_jsonl_ids_are_unique_for_files_of_the_same_name(mono_wav_16k: Path) -> None:
    """Regression: spk1/001.wav and spk2/001.wav both got the id "001"."""
    from voxkitchen.operators.pack.pack_jsonl import _flatten_cut

    cut = _cut_from_path(mono_wav_16k)
    speakers = [cut.model_copy(update={"id": f"spk{i}-001"}) for i in (1, 2)]
    assert [_flatten_cut(c)["id"] for c in speakers] == ["spk1-001", "spk2-001"]
