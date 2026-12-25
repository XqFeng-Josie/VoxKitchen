"""SnrEstimate operator: add a frame-energy SNR estimate to cut metrics."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import load_audio_for_cut

_FRAME_S = 0.025
_HOP_S = 0.010
_NOISE_PERCENTILE = 10.0
# Outside this range the estimate says nothing beyond "all noise" / "no noise".
_DIGITAL_SILENCE = 1e-10  # -100 dBFS, below the last bit of 16-bit audio
_MIN_DB, _MAX_DB = -20.0, 60.0


class SnrEstimateConfig(OperatorConfig):
    """No configurable parameters."""


def estimate_snr_db(audio: np.ndarray[Any, np.dtype[np.float32]], sample_rate: int) -> float:
    """Estimate the SNR of mono speech in dB, without a clean reference.

    The noise floor is the 10th percentile of 25 ms frame energies, i.e. the
    pauses between words. Digitally silent frames are ignored. Signal power is the mean energy of the louder half of
    the frames minus that floor. Returns a value clamped to [-20, 60] dB, and
    0.0 for digital silence or clips shorter than one frame.
    """
    frame = int(_FRAME_S * sample_rate)
    hop = int(_HOP_S * sample_rate)
    if hop == 0 or len(audio) < frame:
        return 0.0
    nonzero = audio[audio != 0]
    if len(nonzero) == 0:
        return 0.0
    # A constant (DC) offset is not noise. Digital silence stays exactly zero.
    centered = np.where(audio != 0, audio.astype(np.float64) - float(nonzero.mean()), 0.0)
    # Frame energies from a cumulative sum: O(n), no per-frame loop.
    cumulative = np.concatenate(([0.0], np.cumsum(centered**2)))
    starts = np.arange(0, len(audio) - frame + 1, hop)
    energy = np.maximum(cumulative[starts + frame] - cumulative[starts], 0.0) / frame
    # Digital silence (zero padding, noise gates) says nothing about the noise
    # that accompanies the speech, and would read as a perfect noise floor.
    energy = energy[energy > _DIGITAL_SILENCE]
    if len(energy) == 0:
        return 0.0
    noise = max(float(np.percentile(energy, _NOISE_PERCENTILE)), 1e-12)
    active = float(energy[energy >= np.median(energy)].mean())
    signal = max(active - noise, 1e-12)
    return float(np.clip(10.0 * np.log10(signal / noise), _MIN_DB, _MAX_DB))


@register_operator
class SnrEstimateOperator(Operator):
    """Estimate the signal-to-noise ratio in dB and store it in cut.metrics["snr"].

    Compares the energy of speech frames with the noise floor measured in the
    pauses between words. It is reference-free and needs no model. Expect a few
    dB of error, and an underestimate for clips trimmed so tightly that they
    contain no pause. Use ``dnsmos_score`` or ``utmos_score`` when you need a
    perceptual quality score.
    """

    name = "snr_estimate"
    config_cls = SnrEstimateConfig
    device = "cpu"
    produces_audio = False
    reads_audio_bytes = True
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = ["metrics.snr"]

    def process(self, cuts: CutSet) -> CutSet:
        return CutSet(self._process_cut(cut) for cut in cuts)

    def _process_cut(self, cut: Cut) -> Cut:
        audio, sr = load_audio_for_cut(cut)
        if audio.ndim == 2:
            audio = audio[:, 0]
        snr_db = round(estimate_snr_db(audio, sr), 2)
        return cut.model_copy(update={"metrics": {**cut.metrics, "snr": snr_db}})
