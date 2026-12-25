"""ChatTTS operator: conversational-style text-to-speech synthesis.

ChatTTS produces natural-sounding conversational speech. Supports
speaker sampling via seed for reproducibility. No voice cloning.
Output sample rate is 24kHz. Requires GPU (4GB+ VRAM).

Prosody control tokens: ``[laugh]``, ``[uv_break]``, ``[lbreak]``
can be embedded directly in the input text.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.operators.synthesize._common import TTS_CLEARS, synthesized_cut
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import recording_from_file, save_audio
from voxkitchen.utils.text import cut_text

logger = logging.getLogger(__name__)

CHATTTS_SR = 24000


class TtsChatTTSConfig(OperatorConfig):
    seed: int | None = None  # fix speaker timbre; None = random
    temperature: float = 0.3
    top_p: float = 0.7
    top_k: int = 20
    refine_text: bool = False  # let ChatTTS add fillers and laughs: livelier, but not in the label


@register_operator
class TtsChatTTSOperator(Operator):
    """Synthesize conversational speech using ChatTTS.

    ChatTTS normally rewrites the text before speaking it. That is off here, so
    that the audio says what the label says; ``refine_text`` turns it on.
    """

    name = "tts_chattts"
    config_cls = TtsChatTTSConfig
    device = "gpu"
    produces_audio = True
    reads_audio_bytes = False
    required_extras = ["tts-chattts"]
    reads: ClassVar[list[str]] = ["supervisions.text"]
    writes: ClassVar[list[str]] = ["audio"]
    clears: ClassVar[list[str]] = TTS_CLEARS

    _chat: Any
    _spk: Any

    def setup(self) -> None:
        import ChatTTS
        import torch

        assert isinstance(self.config, TtsChatTTSConfig)
        self._chat = ChatTTS.Chat()
        self._chat.load(compile=False)

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
            self._spk = self._chat.sample_random_speaker()
        else:
            self._spk = None

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, TtsChatTTSConfig)
        derived_dir = self.ctx.stage_dir / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)

        out_cuts: list[Cut] = []
        for cut in cuts:
            text = cut_text(cut)
            if text is None:
                logger.warning("cut %s has no text, skipping", cut.id)
                continue

            params_infer = self._chat.InferCodeParams(
                spk_emb=self._spk,
                temperature=self.config.temperature,
                top_P=self.config.top_p,
                top_K=self.config.top_k,
            )

            wavs = self._chat.infer(
                [text],
                skip_refine_text=not self.config.refine_text,
                params_infer_code=params_infer,
            )

            if wavs is None or len(wavs) == 0:
                raise RuntimeError(f"tts_chattts produced no audio for cut {cut.id}")

            audio = np.clip(np.asarray(wavs[0], dtype=np.float32).flatten(), -1.0, 1.0)

            out_path = derived_dir / f"{cut.id}__chattts.wav"
            save_audio(out_path, audio, CHATTTS_SR)
            new_rec = recording_from_file(out_path, recording_id=f"{cut.id}_chattts")

            out_cuts.append(synthesized_cut(self, cut, text, new_rec, suffix="chattts"))
        return CutSet(out_cuts)

    def teardown(self) -> None:
        self._chat = None
        self._spk = None
