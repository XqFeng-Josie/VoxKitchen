"""Kokoro TTS operator: lightweight text-to-speech synthesis.

Kokoro is a compact (82M params) TTS model supporting 8 languages.
Can run on CPU. Output sample rate is 24kHz.

Requires system dependency: ``sudo apt-get install espeak-ng``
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

KOKORO_SR = 24000

# Kokoro cuts each chunk of text off at 510 phonemes, with only a log message.
# For English it chooses the chunks to fit. For other languages it relies on
# ASCII sentence ends, which Chinese, Japanese and Hindi text does not have.
KOKORO_MAX_PHONEMES = 510
_SENTENCE_END = r"\u3002\uff01\uff1f\uff1b\u0964"  # fullwidth . ! ? ; and danda
_CLOSING = r"\u201d\u2019\u300d\u300f\uff09"  # quotes and brackets that follow it
_SENTENCE_SPLIT = (
    rf"\n+|(?<=[{_SENTENCE_END}])(?![{_SENTENCE_END}{_CLOSING}])"
    rf"|(?<=[{_SENTENCE_END}][{_CLOSING}])(?![{_SENTENCE_END}{_CLOSING}])"
)


class TtsKokoroConfig(OperatorConfig):
    voice: str = "af_heart"
    lang_code: str = "a"  # a=AmE, b=BrE, j=Japanese, z=Mandarin
    speed: float = 1.0


@register_operator
class TtsKokoroOperator(Operator):
    """Synthesize speech from text using Kokoro TTS."""

    name = "tts_kokoro"
    config_cls = TtsKokoroConfig
    device = "cpu"
    produces_audio = True
    reads_audio_bytes = False
    required_extras = ["tts-kokoro"]
    reads: ClassVar[list[str]] = ["supervisions.text"]
    writes: ClassVar[list[str]] = ["audio"]
    clears: ClassVar[list[str]] = TTS_CLEARS

    _pipeline: Any

    def setup(self) -> None:
        from kokoro import KPipeline

        assert isinstance(self.config, TtsKokoroConfig)
        self._pipeline = KPipeline(lang_code=self.config.lang_code)

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, TtsKokoroConfig)
        derived_dir = self.ctx.stage_dir / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)

        is_english = self.config.lang_code in ("a", "b")
        split = {} if is_english else {"split_pattern": _SENTENCE_SPLIT}

        out_cuts: list[Cut] = []
        for cut in cuts:
            text = cut_text(cut)
            if text is None:
                logger.warning("cut %s has no text, skipping", cut.id)
                continue

            audio_chunks: list[np.ndarray[Any, Any]] = []
            for _gs, phonemes, audio in self._pipeline(
                text, voice=self.config.voice, speed=self.config.speed, **split
            ):
                if not is_english and len(phonemes) >= KOKORO_MAX_PHONEMES:
                    raise RuntimeError(
                        f"tts_kokoro: a sentence of cut {cut.id} is too long, its end would "
                        f"not be spoken. Split the text into shorter sentences."
                    )
                audio_chunks.append(np.asarray(audio, dtype=np.float32))

            if not audio_chunks:
                raise RuntimeError(f"tts_kokoro produced no audio for cut {cut.id}")

            audio_full = np.concatenate(audio_chunks)
            out_path = derived_dir / f"{cut.id}__kokoro.wav"
            save_audio(out_path, audio_full, KOKORO_SR)
            new_rec = recording_from_file(out_path, recording_id=f"{cut.id}_kokoro")

            out_cuts.append(synthesized_cut(self, cut, text, new_rec, suffix="kokoro"))
        return CutSet(out_cuts)

    def teardown(self) -> None:
        self._pipeline = None
