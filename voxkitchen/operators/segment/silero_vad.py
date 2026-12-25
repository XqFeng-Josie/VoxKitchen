"""SileroVad operator: GPU-capable speech-activity detection via Silero VAD."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.custom_fields import SEGMENT_CLEARS, segment_custom
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import load_audio_for_cut
from voxkitchen.utils.time import now_utc

_SILERO_SR = 16000


class SileroVadConfig(OperatorConfig):
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 100
    speech_pad_ms: int = 30


@register_operator
class SileroVadOperator(Operator):
    """Detect speech regions using Silero VAD and emit one child Cut per region.

    Works on both GPU and CPU. The model ships inside the ``silero-vad``
    package, so no download is needed. Use ``webrtc_vad`` if torch is not
    available.
    """

    name = "silero_vad"
    config_cls = SileroVadConfig
    device = "gpu"
    produces_audio = False
    reads_audio_bytes = True
    required_extras: ClassVar[list[str]] = ["segment"]
    reads: ClassVar[list[str]] = ["audio"]
    clears: ClassVar[list[str]] = SEGMENT_CLEARS

    def setup(self) -> None:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        self._get_speech_timestamps = get_speech_timestamps
        self._device = torch.device("cpu")
        if hasattr(torch.jit, "load"):
            self._model = load_silero_vad()
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
                self._model.to(self._device)
        else:
            # Recent torch releases dropped TorchScript; use the bundled ONNX model.
            self._model = load_silero_vad(onnx=True)

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, SileroVadConfig)
        out: list[Cut] = []
        for cut in cuts:
            out.extend(self._segment_cut(cut))
        return CutSet(out)

    def _segment_cut(self, cut: Cut) -> list[Cut]:
        import torch

        assert isinstance(self.config, SileroVadConfig)
        audio, sr = load_audio_for_cut(cut)

        # Ensure mono (take channel 0 if stereo)
        if audio.ndim == 2:
            audio = audio[:, 0]

        # Resample to 16kHz if needed (Silero requires 16kHz)
        audio_tensor = torch.from_numpy(audio)
        if sr != _SILERO_SR:
            try:
                import torchaudio

                audio_tensor = torchaudio.functional.resample(
                    audio_tensor.unsqueeze(0), sr, _SILERO_SR
                ).squeeze(0)
            except ImportError:
                from scipy.signal import resample as scipy_resample

                new_len = int(len(audio) * _SILERO_SR / sr)
                audio_tensor = torch.from_numpy(scipy_resample(audio, new_len).astype(np.float32))

        audio_tensor = audio_tensor.to(self._device)

        timestamps = self._get_speech_timestamps(
            audio_tensor,
            self._model,
            threshold=self.config.threshold,
            min_speech_duration_ms=self.config.min_speech_duration_ms,
            min_silence_duration_ms=self.config.min_silence_duration_ms,
            speech_pad_ms=self.config.speech_pad_ms,
            return_seconds=False,
        )

        if not timestamps:
            return []

        generated_by = f"silero_vad@thr{self.config.threshold}"
        stage_name = getattr(getattr(self, "ctx", None), "stage_name", "unknown")
        pipeline_run_id = getattr(getattr(self, "ctx", None), "pipeline_run_id", "unknown")

        children: list[Cut] = []
        for idx, ts in enumerate(timestamps):
            start_sec = cut.start + ts["start"] / _SILERO_SR
            end_sec = cut.start + ts["end"] / _SILERO_SR
            duration_sec = end_sec - start_sec
            children.append(
                Cut(
                    id=f"{cut.id}__svad{idx}",
                    recording_id=cut.recording_id,
                    start=start_sec,
                    duration=duration_sec,
                    recording=cut.recording,
                    channel=cut.channel,
                    supervisions=[],
                    metrics={},
                    provenance=Provenance(
                        source_cut_id=cut.id,
                        generated_by=generated_by,
                        stage_name=stage_name,
                        created_at=now_utc(),
                        pipeline_run_id=pipeline_run_id,
                    ),
                    custom=segment_custom(cut),
                )
            )
        return children
