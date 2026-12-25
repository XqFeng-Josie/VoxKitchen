"""Exporters must write a segment's own audio, not the file it is part of.

Regression: VAD output is a time range in a longer recording. The WebDataset and
HuggingFace exporters embedded the whole recording for every segment, and the
Kaldi exporter wrote no `segments` file, so transcripts were paired with the
wrong audio.
"""

from __future__ import annotations

import io
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import recording_from_file

SR = 16000
RANGES = [(0.0, 0.5), (0.5, 0.25), (1.25, 0.75)]


@pytest.fixture
def ramp(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """2 s of audio in which every sample identifies its position. Peaks exceed 1.0."""
    audio = np.linspace(-1.2, 1.2, 2 * SR, dtype=np.float32)
    path = tmp_path / "long.wav"
    sf.write(path, audio, SR, subtype="FLOAT")
    return path, audio


def _segments(path: Path) -> CutSet:
    rec = recording_from_file(path)
    provenance = Provenance(
        source_cut_id=None,
        generated_by="fixture",
        stage_name="00_vad",
        created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
        pipeline_run_id="run-test",
    )
    return CutSet(
        [
            Cut(
                id=f"seg {i}",
                recording_id=rec.id,
                start=start,
                duration=duration,
                recording=rec,
                supervisions=[],
                provenance=provenance,
            )
            for i, (start, duration) in enumerate(RANGES)
        ]
    )


def _run(name: str, cuts: CutSet, out: Path) -> CutSet:
    op_cls = get_operator(name)
    op = op_cls(op_cls.config_cls(output_dir=str(out)), ctx=object())  # type: ignore[arg-type]
    return op.process(cuts)


def _expected(audio: np.ndarray) -> list[np.ndarray]:
    return [audio[int(s * SR) : int((s + d) * SR)] for s, d in RANGES]


def test_webdataset_embeds_only_the_segment(ramp, tmp_path: Path) -> None:
    pytest.importorskip("webdataset")
    path, audio = ramp
    _run("pack_webdataset", _segments(path), tmp_path / "wds")
    with tarfile.open(tmp_path / "wds" / "shard-00000.tar") as tar:
        blobs = [tar.extractfile(m).read() for m in tar if m.name.endswith(".wav")]  # type: ignore[union-attr]
    for blob, want in zip(blobs, _expected(audio), strict=True):
        np.testing.assert_array_equal(sf.read(io.BytesIO(blob), dtype="float32")[0], want)


def test_huggingface_embeds_only_the_segment(ramp, tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    path, audio = ramp
    _run("pack_huggingface", _segments(path), tmp_path / "hf")
    ds = datasets.load_from_disk(str(tmp_path / "hf"))
    ds = ds.cast_column("audio", datasets.Audio(decode=False))
    for row, want in zip(ds, _expected(audio), strict=True):
        got = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")[0]
        np.testing.assert_array_equal(got, want)


def test_kaldi_writes_segments_and_valid_keys(ramp, tmp_path: Path) -> None:
    path, _ = ramp
    out = tmp_path / "kaldi"
    _run("pack_kaldi", _segments(path), out)
    assert (out / "wav.scp").read_text() == f"long {path}\n"
    assert (out / "segments").read_text().splitlines() == [
        "seg_0 long 0.000 0.500",
        "seg_1 long 0.500 0.750",
        "seg_2 long 1.250 2.000",
    ]
    assert (out / "spk2utt").read_text() == "unknown seg_0 seg_1 seg_2\n"


def test_kaldi_needs_no_segments_for_whole_files(ramp, tmp_path: Path) -> None:
    path, audio = ramp
    out = tmp_path / "kaldi"
    _run("pack_kaldi", _segments(path), out)
    whole = next(iter(_segments(path))).model_copy(
        update={"id": "whole", "start": 0.0, "duration": len(audio) / SR}
    )
    _run("pack_kaldi", CutSet([whole]), out)
    assert (out / "wav.scp").read_text() == f"whole {path}\n"
    assert not (out / "segments").exists()


@pytest.mark.parametrize("name", ["pack_huggingface", "pack_webdataset"])
def test_exporters_do_not_claim_to_produce_cut_audio(name: str) -> None:
    """Otherwise GC deletes the audio the final manifest points at."""
    assert get_operator(name).produces_audio is False
