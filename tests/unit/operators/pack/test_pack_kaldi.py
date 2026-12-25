"""Unit tests for pack_kaldi operator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.recording import AudioSource, Recording


def _cut(cid: str, duration: float = 1.0) -> Cut:
    rec = Recording(
        id=f"rec-{cid}",
        sources=[AudioSource(type="file", channels=[0], source=f"/fake/{cid}.wav")],
        sampling_rate=16000,
        num_samples=int(16000 * duration),
        duration=duration,
        num_channels=1,
    )
    return Cut(
        id=cid,
        recording_id=rec.id,
        start=0.0,
        duration=duration,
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


def test_pack_kaldi_is_registered() -> None:
    from voxkitchen.operators.pack.pack_kaldi import PackKaldiOperator

    assert get_operator("pack_kaldi") is PackKaldiOperator


def test_pack_kaldi_writes_files(tmp_path: Path) -> None:
    from voxkitchen.operators.pack.pack_kaldi import PackKaldiConfig, PackKaldiOperator
    from voxkitchen.pipeline.context import RunContext

    ctx = RunContext(
        work_dir=tmp_path,
        pipeline_run_id="run-test",
        stage_index=0,
        stage_name="pack",
        num_gpus=0,
        num_cpu_workers=1,
        gc_mode="keep",
        device="cpu",
    )
    out_dir = tmp_path / "kaldi_out"
    config = PackKaldiConfig(output_dir=str(out_dir))
    op = PackKaldiOperator(config, ctx=ctx)

    cuts = CutSet([_cut("utt1"), _cut("utt2")])
    op.process(cuts)

    assert (out_dir / "wav.scp").exists()
    assert (out_dir / "text").exists()
    assert (out_dir / "utt2spk").exists()


def test_pack_kaldi_content(tmp_path: Path) -> None:
    from voxkitchen.operators.pack.pack_kaldi import PackKaldiConfig, PackKaldiOperator
    from voxkitchen.pipeline.context import RunContext

    ctx = RunContext(
        work_dir=tmp_path,
        pipeline_run_id="run-test",
        stage_index=0,
        stage_name="pack",
        num_gpus=0,
        num_cpu_workers=1,
        gc_mode="keep",
        device="cpu",
    )
    out_dir = tmp_path / "kaldi_out"
    config = PackKaldiConfig(output_dir=str(out_dir))
    op = PackKaldiOperator(config, ctx=ctx)

    cuts = CutSet([_cut("utt-a"), _cut("utt-b")])
    result = op.process(cuts)

    wav_scp_lines = (out_dir / "wav.scp").read_text().splitlines()
    assert any("utt-a" in line for line in wav_scp_lines)
    assert any("utt-b" in line for line in wav_scp_lines)
    # Check audio path is present
    assert any("/fake/utt-a.wav" in line for line in wav_scp_lines)

    # Operator returns cuts unchanged
    assert [c.id for c in result] == ["utt-a", "utt-b"]


def _pack(cuts: list[Cut], out: Path, make_run_context, **args: object) -> dict[str, str]:  # type: ignore[no-untyped-def]
    """Export ``cuts`` and return wav.scp as ``{key: value}``."""
    op_cls = get_operator("pack_kaldi")
    config = op_cls.config_cls(output_dir=str(out), **args)
    op_cls(config, make_run_context("pack")).process(CutSet(cuts))
    lines = (out / "wav.scp").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" ", 1) for line in lines)


def test_ids_that_differ_only_in_whitespace_stay_apart(tmp_path: Path, make_run_context) -> None:
    wav_scp = _pack([_cut("a b"), _cut("a_b")], tmp_path, make_run_context)
    assert wav_scp == {"a_b": "/fake/a b.wav", "a_b-2": "/fake/a_b.wav"}
    assert (tmp_path / "spk2utt").read_text() == "unknown a_b a_b-2\n"


def test_ffmpeg_pipe_prints_wav_that_kaldi_reads(tmp_path: Path, make_run_context) -> None:
    """Kaldi accepts only 16-bit PCM WAV; the pipe also selects the cut's channel."""
    import io
    import subprocess

    import numpy as np
    import soundfile as sf
    from voxkitchen.utils.audio import recording_from_file

    path = tmp_path / "it's a call.wav"
    left, right = np.full(8000, 0.25), np.full(8000, -0.5)
    sf.write(path, np.stack([left, right], axis=1), 8000, subtype="FLOAT")
    rec = recording_from_file(path)
    cuts = [
        _cut(name).model_copy(update={"recording": rec, "channel": channel})
        for name, channel in (("left", 0), ("right", 1))
    ]
    for args in ({}, {"ffmpeg_pipe": True}):
        wav_scp = _pack(cuts, tmp_path / "out", make_run_context, **args)
        segments = dict(
            line.split()[:2] for line in (tmp_path / "out" / "segments").read_text().splitlines()
        )
        for name, level in (("left", 0.25), ("right", -0.5)):
            command = wav_scp[segments[name]].removesuffix("|")
            wav = subprocess.run(command, shell=True, capture_output=True, check=True).stdout
            audio, rate = sf.read(io.BytesIO(wav))
            assert (audio.shape, rate) == ((8000,), 8000)
            assert np.allclose(audio, level, atol=1e-3)
