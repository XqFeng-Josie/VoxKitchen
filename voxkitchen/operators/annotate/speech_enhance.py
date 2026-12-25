"""Speech enhancement operator via DeepFilterNet.

Reduces background noise from audio using a neural network model.
DeepFilterNet operates at 48kHz; the operator handles resampling
to/from 48kHz internally so input can be at any sample rate.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.custom_fields import ALTERED_AUDIO_CLEARS, altered_audio_custom
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import (
    load_audio_for_cut,
    rebase_supervisions,
    recording_from_file,
    save_audio,
)
from voxkitchen.utils.time import now_utc

DF_SAMPLE_RATE = 48000


class SpeechEnhanceConfig(OperatorConfig):
    method: str = "deepfilternet"
    aggressiveness: float = 0.5  # 0.0 (audio unchanged) to 1.0


@register_operator
class SpeechEnhanceOperator(Operator):
    """Remove background noise using DeepFilterNet neural denoiser."""

    name = "speech_enhance"
    config_cls = SpeechEnhanceConfig
    device = "cpu"
    produces_audio = True
    reads_audio_bytes = True
    required_extras = ["enhance"]
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = [
        "custom.speech_enhance_method",
        "custom.origin_start",
        "custom.origin_end",
    ]
    clears: ClassVar[list[str]] = ALTERED_AUDIO_CLEARS

    _model: Any
    _df_state: Any

    def setup(self) -> None:
        from df.enhance import init_df

        self._model, self._df_state, _ = init_df()

    def process(self, cuts: CutSet) -> CutSet:
        import torch
        from df.enhance import enhance

        assert isinstance(self.config, SpeechEnhanceConfig)
        derived_dir = self.ctx.stage_dir / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)

        out_cuts: list[Cut] = []
        for cut in cuts:
            audio, sr = load_audio_for_cut(cut)

            if self.config.aggressiveness <= 0:
                # DeepFilterNet takes a 0 dB limit as "no limit", which is the
                # strongest denoising instead of none.
                enhanced_np = audio
            else:
                # DeepFilterNet takes [channels, samples]
                channels = audio.T if audio.ndim == 2 else audio[np.newaxis]
                if sr != DF_SAMPLE_RATE:
                    channels = self._resample(channels, sr, DF_SAMPLE_RATE)
                enhanced = enhance(
                    self._model,
                    self._df_state,
                    torch.from_numpy(channels),
                    atten_lim_db=self.config.aggressiveness * 100,
                )
                channels = enhanced.numpy().astype(np.float32)
                if sr != DF_SAMPLE_RATE:
                    channels = self._resample(channels, DF_SAMPLE_RATE, sr)
                enhanced_np = channels.T if audio.ndim == 2 else channels[0]

            enhanced_np = np.clip(enhanced_np, -1.0, 1.0).astype(np.float32)

            out_path = derived_dir / f"{cut.id}__enhanced.wav"
            save_audio(out_path, enhanced_np, sr)
            new_rec = recording_from_file(out_path, recording_id=f"{cut.id}_enhanced")

            custom = altered_audio_custom(cut)
            custom["speech_enhance_method"] = "deepfilternet"

            out_cuts.append(
                Cut(
                    id=f"{cut.id}__enhanced",
                    recording_id=new_rec.id,
                    start=0.0,
                    duration=new_rec.duration,
                    recording=new_rec,
                    supervisions=rebase_supervisions(cut, new_rec),
                    metrics={},
                    provenance=Provenance(
                        source_cut_id=cut.id,
                        generated_by="speech_enhance@deepfilternet",
                        stage_name=self.ctx.stage_name,
                        created_at=now_utc(),
                        pipeline_run_id=self.ctx.pipeline_run_id,
                    ),
                    custom=custom,
                )
            )
        return CutSet(out_cuts)

    @staticmethod
    def _resample(
        audio: np.ndarray,  # type: ignore[type-arg]
        orig_sr: int,
        target_sr: int,
    ) -> np.ndarray:  # type: ignore[type-arg]
        """Resample ``[channels, samples]`` audio."""
        try:
            import torch
            import torchaudio

            resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
            out: np.ndarray[Any, Any] = resampler(torch.from_numpy(audio)).numpy()
            return out
        except ImportError:
            from scipy.signal import resample as scipy_resample

            new_len = int(audio.shape[-1] * target_sr / orig_sr)
            out = np.asarray(scipy_resample(audio, new_len, axis=-1), dtype=np.float32)
            return out

    def teardown(self) -> None:
        self._model = None
        self._df_state = None
