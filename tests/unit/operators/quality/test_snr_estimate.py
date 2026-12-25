"""Unit tests for snr_estimate operator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.quality.snr_estimate import estimate_snr_db
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.recording import AudioSource, Recording


def _make_cut(path: Path) -> Cut:
    """Build a Cut from an audio file path."""
    info = sf.info(str(path))
    rec = Recording(
        id=path.stem,
        sources=[AudioSource(type="file", channels=[0], source=str(path))],
        sampling_rate=info.samplerate,
        num_samples=info.frames,
        duration=info.duration,
        num_channels=info.channels,
    )
    return Cut(
        id=path.stem,
        recording_id=rec.id,
        start=0.0,
        duration=info.duration,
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


def test_snr_estimate_is_registered() -> None:
    from voxkitchen.operators.quality.snr_estimate import SnrEstimateOperator

    assert get_operator("snr_estimate") is SnrEstimateOperator


def test_snr_estimate_adds_metric(mono_wav_16k: Path) -> None:
    """Running snr_estimate stores a float snr metric."""
    from voxkitchen.operators.quality.snr_estimate import SnrEstimateConfig, SnrEstimateOperator

    cut = _make_cut(mono_wav_16k)
    config = SnrEstimateConfig()
    op = SnrEstimateOperator(config, ctx=object())  # type: ignore[arg-type]
    result = list(op.process(CutSet([cut])))

    assert len(result) == 1
    assert "snr" in result[0].metrics
    assert isinstance(result[0].metrics["snr"], float)


def _speech_like(sr: int = 16000, seconds: float = 10.0) -> np.ndarray:
    """Tone bursts of 0.6 s separated by 0.4 s of silence."""
    t = np.arange(int(sr * seconds)) / sr
    return np.where(t % 1.0 < 0.6, 0.3 * np.sin(2 * np.pi * 220 * t), 0.0).astype(np.float32)


@pytest.mark.parametrize("true_snr", [20, 10, 5, 0])
def test_snr_estimate_tracks_the_true_snr(true_snr: int) -> None:
    speech = _speech_like()
    active_power = np.mean(speech[speech != 0] ** 2)
    noise = np.random.default_rng(0).normal(
        0, np.sqrt(active_power / 10 ** (true_snr / 10)), len(speech)
    )
    estimate = estimate_snr_db((speech + noise).astype(np.float32), 16000)
    assert estimate == pytest.approx(true_snr, abs=2.0)


def test_snr_estimate_rates_pure_noise_below_zero() -> None:
    """Regression: the old peak-to-RMS ratio gave white noise ~14 dB, so
    `metrics.snr > 10` kept it."""
    noise = np.random.default_rng(0).normal(0, 0.1, 160000).astype(np.float32)
    assert estimate_snr_db(noise, 16000) < 0


def test_snr_estimate_handles_silence_and_tiny_clips() -> None:
    assert estimate_snr_db(np.zeros(16000, dtype=np.float32), 16000) == 0.0
    assert estimate_snr_db(np.ones(10, dtype=np.float32), 16000) == 0.0


def test_snr_estimate_preserves_other_metrics(mono_wav_16k: Path) -> None:
    """snr_estimate merges into existing metrics without dropping them."""
    from voxkitchen.operators.quality.snr_estimate import SnrEstimateConfig, SnrEstimateOperator

    cut = _make_cut(mono_wav_16k)
    cut = cut.model_copy(update={"metrics": {"existing": 1.0}})
    config = SnrEstimateConfig()
    op = SnrEstimateOperator(config, ctx=object())  # type: ignore[arg-type]
    result = list(op.process(CutSet([cut])))

    assert len(result) == 1
    assert result[0].metrics["existing"] == 1.0
    assert "snr" in result[0].metrics


@pytest.mark.parametrize("silent_share", [0.05, 0.2, 0.5])
def test_snr_estimate_ignores_digital_silence(silent_share: float) -> None:
    """Zero padding used to become the noise floor, so noisy clips scored 60 dB."""
    noise = np.random.default_rng(0).normal(0, 0.2, 160000)
    noisy = (_speech_like() + noise).astype(np.float32)
    padding = np.zeros(int(len(noisy) * silent_share / (1 - silent_share)), dtype=np.float32)
    padded = np.concatenate([noisy, padding])
    assert estimate_snr_db(padded, 16000) == pytest.approx(estimate_snr_db(noisy, 16000), abs=1.0)
