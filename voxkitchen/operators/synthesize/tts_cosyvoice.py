"""CosyVoice2 TTS operator: high-quality text-to-speech with voice cloning.

Supports three modes:
- ``zero_shot``: clone any voice from a reference audio + transcript
- ``cross_lingual``: clone voice across languages (reference audio only)
- ``sft``: built-in voices. The default model has none, so this needs another
  ``model_id``.

Model is auto-downloaded from ModelScope on first use.
Output sample rate is 24kHz. Requires GPU.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import model_validator

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.operators.synthesize._common import TTS_CLEARS, synthesized_cut
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import recording_from_file, save_audio
from voxkitchen.utils.text import cut_text

logger = logging.getLogger(__name__)

COSYVOICE_SR = 24000
DEFAULT_MODEL = "iic/CosyVoice2-0.5B"


class TtsCosyVoiceConfig(OperatorConfig):
    # ModelScope moved the CosyVoice2 weights under the `iic` org; the old
    # `FunAudioLLM/CosyVoice2-0.5B` repo now 404s on both .cn and .ai
    # endpoints. `iic/CosyVoice2-0.5B` is the current canonical repo.
    model_id: str = DEFAULT_MODEL
    mode: Literal["zero_shot", "cross_lingual", "sft"] = "zero_shot"
    spk_id: str | None = None  # voice for sft mode
    reference_audio: str | None = None  # path for zero_shot / cross_lingual
    reference_text: str | None = None  # transcript of reference audio (zero_shot)

    @model_validator(mode="after")
    def _check_voice(self) -> TtsCosyVoiceConfig:
        if self.mode == "sft":
            if self.model_id == DEFAULT_MODEL:
                raise ValueError(
                    f"{DEFAULT_MODEL} has no built-in voices for mode 'sft'. Give a "
                    "recording of the voice as reference_audio and use mode 'zero_shot' "
                    "(with reference_text) or 'cross_lingual'."
                )
            if not self.spk_id:
                raise ValueError("mode 'sft' needs spk_id, the name of a voice of the model")
        elif not self.reference_audio:
            raise ValueError(f"mode {self.mode!r} needs reference_audio, a recording of the voice")
        elif self.mode == "zero_shot" and not self.reference_text:
            raise ValueError(
                "mode 'zero_shot' needs reference_text, the transcript of reference_audio. "
                "Without a transcript use mode 'cross_lingual'."
            )
        return self


@register_operator
class TtsCosyVoiceOperator(Operator):
    """Synthesize speech using CosyVoice2 with optional voice cloning."""

    name = "tts_cosyvoice"
    config_cls = TtsCosyVoiceConfig
    device = "gpu"
    produces_audio = True
    reads_audio_bytes = False
    required_extras = ["tts-cosyvoice"]
    reads: ClassVar[list[str]] = ["supervisions.text"]
    writes: ClassVar[list[str]] = ["audio"]
    clears: ClassVar[list[str]] = TTS_CLEARS

    _model: Any
    _sample_rate: int

    def setup(self) -> None:
        from modelscope import snapshot_download

        assert isinstance(self.config, TtsCosyVoiceConfig)
        model_dir = snapshot_download(self.config.model_id)

        from cosyvoice.cli.cosyvoice import AutoModel

        self._model = AutoModel(model_dir=model_dir)
        self._sample_rate = getattr(self._model, "sample_rate", COSYVOICE_SR)
        if self.config.mode == "sft":
            voices = self._model.list_available_spks()
            if self.config.spk_id not in voices:
                raise ValueError(
                    f"{self.config.model_id} has no voice {self.config.spk_id!r}. "
                    f"It has: {', '.join(voices) or 'none'}"
                )

    def process(self, cuts: CutSet) -> CutSet:
        import torch

        assert isinstance(self.config, TtsCosyVoiceConfig)
        derived_dir = self.ctx.stage_dir / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)

        out_cuts: list[Cut] = []
        for cut in cuts:
            text = cut_text(cut)
            if text is None:
                logger.warning("cut %s has no text, skipping", cut.id)
                continue

            chunks: list[np.ndarray[Any, Any]] = []
            for chunk in self._infer(text):
                speech = chunk["tts_speech"]
                if isinstance(speech, torch.Tensor):
                    speech = speech.cpu().numpy()
                chunks.append(np.asarray(speech, dtype=np.float32).flatten())

            if not chunks:
                raise RuntimeError(f"tts_cosyvoice produced no audio for cut {cut.id}")

            audio = np.concatenate(chunks)
            audio = np.clip(audio, -1.0, 1.0)

            out_path = derived_dir / f"{cut.id}__cosyvoice.wav"
            save_audio(out_path, audio, self._sample_rate)
            new_rec = recording_from_file(out_path, recording_id=f"{cut.id}_cosyvoice")

            out_cuts.append(synthesized_cut(self, cut, text, new_rec, suffix="cosyvoice"))
        return CutSet(out_cuts)

    def _infer(self, text: str) -> Any:
        assert isinstance(self.config, TtsCosyVoiceConfig)
        mode = self.config.mode

        if mode == "sft":
            return self._model.inference_sft(text, spk_id=self.config.spk_id, stream=False)

        if mode == "zero_shot":
            return self._model.inference_zero_shot(
                text,
                self.config.reference_text,
                self.config.reference_audio,
                stream=False,
            )

        return self._model.inference_cross_lingual(
            text,
            self.config.reference_audio,
            stream=False,
        )

    def teardown(self) -> None:
        self._model = None
