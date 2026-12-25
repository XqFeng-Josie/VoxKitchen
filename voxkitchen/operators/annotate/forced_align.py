"""Forced alignment operator using Qwen3-ForcedAligner.

Aligns existing text (from a prior ASR stage) to audio at word/character
level. Results are stored in ``cut.custom["word_alignments"]`` as a list
of ``{"text": str, "start": float, "end": float}`` dicts. Times are seconds
from the start of the cut, unlike supervision times, which count from the
start of the recording.

If ASR split the cut into several segments, their texts are joined and
aligned together against the whole cut.

Cuts without text supervisions are passed through unchanged.

Supports 11 languages: Chinese, English, Cantonese, French, German,
Italian, Japanese, Korean, Portuguese, Russian, Spanish.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import load_audio_for_cut
from voxkitchen.utils.language import normalize_language
from voxkitchen.utils.text import cut_text

logger = logging.getLogger(__name__)


class ForcedAlignConfig(OperatorConfig):
    model: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    language: str = "Chinese"  # Chinese, English, French, German, etc.


@register_operator
class ForcedAlignOperator(Operator):
    """Align text to audio at word level using Qwen3-ForcedAligner (11 languages)."""

    name = "forced_align"
    config_cls = ForcedAlignConfig
    device = "gpu"
    produces_audio = False
    reads_audio_bytes = True
    required_extras = ["align"]
    reads: ClassVar[list[str]] = ["audio", "supervisions.text"]
    writes: ClassVar[list[str]] = ["custom.word_alignments", "custom.forced_align_model"]

    _aligner: Any

    def setup(self) -> None:
        import torch
        from qwen_asr import Qwen3ForcedAligner

        assert isinstance(self.config, ForcedAlignConfig)
        device = self.ctx.device if hasattr(self.ctx, "device") else "cpu"
        # bfloat16 on CUDA (native hardware support); float32 on CPU, where
        # bfloat16 is software-emulated and slow.
        dtype = torch.bfloat16 if "cuda" in device else torch.float32
        self._aligner = Qwen3ForcedAligner.from_pretrained(
            self.config.model,
            dtype=dtype,
            device_map=device,
        )

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, ForcedAlignConfig)
        out_cuts: list[Cut] = []
        for cut in cuts:
            text = cut_text(cut)
            if text is None:
                # Legitimate no-input skip: cut has no text to align against.
                logger.debug("cut %s has no text, passing through without alignment", cut.id)
                out_cuts.append(cut)
                continue
            alignments = self._align(cut, text)
            custom = dict(cut.custom) if cut.custom else {}
            custom["word_alignments"] = alignments
            custom["forced_align_model"] = self.config.model
            out_cuts.append(cut.model_copy(update={"custom": custom}))
        return CutSet(out_cuts)

    def _align(self, cut: Cut, text: str) -> list[dict[str, Any]]:
        assert isinstance(self.config, ForcedAlignConfig)
        audio, sr = load_audio_for_cut(cut)
        # The aligner compares with full names ("japanese", "korean") to pick a
        # tokenizer and splits on spaces otherwise, so "ja" would go wrong.
        language = normalize_language(self.config.language) or self.config.language

        results = self._aligner.align(
            audio=(audio, sr),
            text=text,
            language=language.capitalize(),
        )

        word_alignments = []
        if results and len(results) > 0:
            for segment in results[0]:
                word_alignments.append(
                    {
                        "text": segment.text,
                        "start": round(segment.start_time, 3),
                        "end": round(segment.end_time, 3),
                    }
                )
        return word_alignments

    def teardown(self) -> None:
        self._aligner = None
