"""Unit tests for bandwidth_estimate operator."""

from __future__ import annotations

import pytest

try:
    import torch  # noqa: F401
except ImportError:
    pytest.skip("torch not available", allow_module_level=True)

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import firwin, lfilter
from voxkitchen.operators.quality.bandwidth_estimate import (
    BandwidthEstimateConfig,
    BandwidthEstimateOperator,
)
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.tools import estimate_bandwidth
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


def test_bandwidth_estimate_is_registered() -> None:
    assert get_operator("bandwidth_estimate") is BandwidthEstimateOperator


def test_bandwidth_estimate_produces_no_audio() -> None:
    assert BandwidthEstimateOperator.produces_audio is False


def test_bandwidth_estimate_adds_metric(
    mono_wav_16k: Path, tmp_path: Path, make_run_context
) -> None:
    """Running bandwidth_estimate on a 16kHz file adds bandwidth_khz metric."""
    cut = _cut_from_path(mono_wav_16k)
    config = BandwidthEstimateConfig()
    op = BandwidthEstimateOperator(config, ctx=make_run_context("bandwidth"))
    op.setup()
    result = list(op.process(CutSet([cut])))
    op.teardown()

    assert len(result) == 1
    assert "bandwidth_khz" in result[0].metrics
    assert isinstance(result[0].metrics["bandwidth_khz"], float)


@pytest.mark.parametrize("file_sr", [16000, 48000])
@pytest.mark.parametrize("true_sr", [8000, 16000])
def test_upsampled_audio_shows_the_bandwidth_of_the_original(
    tmp_path: Path, make_run_context, true_sr: int, file_sr: int
) -> None:
    """Regression: it returned twice the bandwidth, so telephone audio passed as wideband."""
    audio = np.random.default_rng(0).normal(scale=0.1, size=3 * file_sr)
    if true_sr < file_sr:
        audio = lfilter(firwin(801, 0.95 * true_sr / file_sr), 1, audio)
    path = tmp_path / "upsampled.wav"
    sf.write(path, audio, file_sr)

    op = BandwidthEstimateOperator(BandwidthEstimateConfig(), ctx=make_run_context("bandwidth"))
    op.setup()
    cut = next(iter(op.process(CutSet([_cut_from_path(path)]))))

    assert cut.metrics["bandwidth_khz"] == pytest.approx(true_sr / 2000, abs=0.4)
    assert estimate_bandwidth(path) == pytest.approx(true_sr, abs=800)


def test_bandwidth_estimate_preserves_other_metrics(
    mono_wav_16k: Path, tmp_path: Path, make_run_context
) -> None:
    """bandwidth_estimate merges into existing metrics without dropping them."""
    cut = _cut_from_path(mono_wav_16k)
    cut = cut.model_copy(update={"metrics": {"existing": 1.0}})
    config = BandwidthEstimateConfig()
    op = BandwidthEstimateOperator(config, ctx=make_run_context("bandwidth"))
    op.setup()
    result = list(op.process(CutSet([cut])))
    op.teardown()

    assert len(result) == 1
    assert result[0].metrics["existing"] == 1.0
    assert "bandwidth_khz" in result[0].metrics
