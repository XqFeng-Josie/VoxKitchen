"""Unit tests for mel_extract operator."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from voxkitchen.operators.annotate.mel_extract import (
    MelExtractConfig,
    MelExtractOperator,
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
            created_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def test_mel_extract_is_registered() -> None:
    assert get_operator("mel_extract") is MelExtractOperator


def test_mel_extract_does_not_produce_audio() -> None:
    assert MelExtractOperator.produces_audio is False


def test_mel_extract_writes_npy(mono_wav_16k: Path, tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("mel")
    cs = CutSet([_cut_from_path(mono_wav_16k)])
    config = MelExtractConfig(n_mels=80, hop_length=256)
    op = MelExtractOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    mel_path = out.custom.get("mel_path")
    assert mel_path is not None
    assert Path(mel_path).exists()

    mel = np.load(mel_path)
    assert mel.shape[0] == 80  # n_mels
    assert mel.shape[1] > 0  # time frames
    assert mel.dtype == np.float32


def test_mel_extract_records_shape_and_frames(
    mono_wav_16k: Path, tmp_path: Path, make_run_context
) -> None:
    ctx = make_run_context("mel")
    cs = CutSet([_cut_from_path(mono_wav_16k)])
    config = MelExtractConfig()
    op = MelExtractOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    assert "mel_shape" in out.custom
    assert out.custom["mel_shape"][0] == 80
    assert "mel_frames" in out.metrics
    assert out.metrics["mel_frames"] > 0


def _mel(audio_path: Path, ctx) -> np.ndarray:
    (out,) = MelExtractOperator(MelExtractConfig(), ctx).process(
        CutSet([_cut_from_path(audio_path)])
    )
    return np.load(out.custom["mel_path"])


def test_mel_extract_accepts_stereo(stereo_wav_44k: Path, make_run_context) -> None:
    mel = _mel(stereo_wav_44k, make_run_context("mel"))
    assert mel.shape == (80, 44100 // 256 + 1)


def test_mel_is_the_same_without_torchaudio(
    mono_wav_16k: Path, make_run_context, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Features must not depend on which optional library the machine has."""
    pytest.importorskip("torchaudio")
    pytest.importorskip("librosa")
    with_torchaudio = _mel(mono_wav_16k, make_run_context("a"))
    monkeypatch.setitem(sys.modules, "torchaudio", None)  # makes the import fail
    without = _mel(mono_wav_16k, make_run_context("b"))
    np.testing.assert_allclose(without, with_torchaudio, atol=1e-2)
