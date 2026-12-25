"""Formats that libsndfile cannot open go through ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.utils.audio import load_audio_for_cut, recording_from_file

pytest.importorskip("ffmpeg")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg binary")

SR = 16000


@pytest.fixture
def speechy_wav(tmp_path: Path) -> Path:
    """30 s whose bitrate varies: silence, then noise, then a 1 kHz beep at 25-26 s."""
    audio = np.zeros(30 * SR)
    audio[10 * SR : 20 * SR] = 0.3 * np.random.default_rng(0).standard_normal(10 * SR)
    t = np.arange(SR) / SR
    audio[25 * SR : 26 * SR] = 0.5 * np.sin(2 * np.pi * 1000 * t)
    path = tmp_path / "in.wav"
    sf.write(path, audio, SR)
    return path


@pytest.mark.parametrize("ext", ["m4a", "aac", "wma"])
def test_length_and_seeking_are_exact(speechy_wav: Path, tmp_path: Path, ext: str) -> None:
    """Regression: raw .aac has no duration, and ffmpeg's guess cut off the end."""
    from datetime import datetime, timezone

    from voxkitchen.schema.cut import Cut
    from voxkitchen.schema.provenance import Provenance

    path = tmp_path / f"a.{ext}"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", speechy_wav, path], check=True)
    rec = recording_from_file(path)
    assert rec.duration == pytest.approx(30.0, abs=0.2)

    def _load(start: float, duration: float) -> np.ndarray:
        cut = Cut(
            id="c",
            recording_id=rec.id,
            start=start,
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
        return load_audio_for_cut(cut)[0]

    assert len(_load(0.0, rec.duration)) == pytest.approx(rec.num_samples, abs=SR * 0.05)
    beep, gap = _load(25.2, 0.6), _load(22.0, 1.0)
    assert np.sqrt(np.mean(beep**2)) == pytest.approx(0.5 / np.sqrt(2), abs=0.05)
    assert np.abs(gap).max() < 0.02

    # A part is the same samples as in the whole file, also in the noise.
    whole = _load(0.0, rec.duration)
    part = _load(12.345, 2.0)
    first = round(12.345 * rec.sampling_rate)
    assert np.allclose(part[:16000], whole[first : first + 16000], atol=0.02)
