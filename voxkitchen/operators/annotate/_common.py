"""Helpers shared by the model-based operators."""

from __future__ import annotations

from typing import Any

import numpy as np

from voxkitchen.schema.cut import Cut
from voxkitchen.utils.audio import load_audio_for_cut


def load_mono(
    cut: Cut, target_sr: int | None = None
) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], int]:
    """Load the cut's audio as 1-D samples, optionally at ``target_sr``.

    Multi-channel audio is reduced to its first channel. Most speech models
    take bare samples and assume a fixed rate (usually 16 kHz): given another
    rate they do not fail, they hear slowed-down or sped-up speech.
    """
    audio, sr = load_audio_for_cut(cut)
    if audio.ndim == 2:
        audio = audio[:, 0]
    if target_sr is None or sr == target_sr:
        return audio, sr
    return _resample(audio, sr, target_sr), target_sr


def _resample(audio: np.ndarray[Any, Any], orig_sr: int, target_sr: int) -> np.ndarray[Any, Any]:
    try:
        import torch
        import torchaudio
    except ImportError:
        from scipy.signal import resample as scipy_resample

        new_len = int(len(audio) * target_sr / orig_sr)
        return np.asarray(scipy_resample(audio, new_len), dtype=np.float32)

    resampled: np.ndarray[Any, Any] = torchaudio.functional.resample(
        torch.from_numpy(audio), orig_sr, target_sr
    ).numpy()
    return resampled
