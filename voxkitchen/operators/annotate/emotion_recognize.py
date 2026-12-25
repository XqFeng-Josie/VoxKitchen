"""Emotion recognition operator using emotion2vec (via FunASR).

Recognizes speech emotions from audio and stores the predicted emotion
label and per-class scores in ``cut.custom``.

9 emotion classes: angry, disgusted, fearful, happy, neutral,
other, sad, surprised, unknown.
"""

from __future__ import annotations

from typing import Any, ClassVar

from voxkitchen.operators.annotate._common import load_mono
from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet

EMOTION_LABELS = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
]


def _canonical_label(label: str) -> str:
    """Map a label of the model, e.g. ``"生气/angry"`` or ``"<unk>"``, to EMOTION_LABELS."""
    name = label.rsplit("/", 1)[-1].strip().lower()
    return name if name in EMOTION_LABELS else "unknown"


class EmotionRecognizeConfig(OperatorConfig):
    model: str = "iic/emotion2vec_plus_large"
    granularity: str = "utterance"  # "utterance" or "frame"


@register_operator
class EmotionRecognizeOperator(Operator):
    """Recognize speech emotions using emotion2vec (9 classes: angry, happy, sad, ...)."""

    name = "emotion_recognize"
    config_cls = EmotionRecognizeConfig
    device = "gpu"
    produces_audio = False
    reads_audio_bytes = True
    required_extras = ["funasr"]
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = [
        "custom.emotion",
        "custom.emotion_label_idx",
        "custom.emotion_scores",
        "custom.emotion_model",
    ]

    _model: Any

    def setup(self) -> None:
        import torch
        from funasr import AutoModel

        assert isinstance(self.config, EmotionRecognizeConfig)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = AutoModel(
            model=self.config.model,
            device=device,
            disable_update=True,
        )

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, EmotionRecognizeConfig)
        out_cuts: list[Cut] = []
        for cut in cuts:
            # FunASR takes bare samples and assumes 16 kHz
            audio, _sr = load_mono(cut, 16000)

            result = self._model.generate(
                input=audio,
                input_len=len(audio),
                granularity=self.config.granularity,
                extract_embedding=False,
            )

            # Parse result
            custom = dict(cut.custom) if cut.custom else {}
            if result and len(result) > 0:
                entry = result[0]
                # Every label with its score, in the model's order, not best first.
                scores = {
                    _canonical_label(label): float(score)
                    for label, score in zip(
                        entry.get("labels", []), entry.get("scores", []), strict=True
                    )
                }
                if scores:
                    emotion = max(scores, key=lambda label: scores[label])
                    custom["emotion"] = emotion
                    custom["emotion_label_idx"] = EMOTION_LABELS.index(emotion)
                    custom["emotion_scores"] = {k: round(v, 4) for k, v in scores.items()}

            custom["emotion_model"] = self.config.model
            out_cuts.append(cut.model_copy(update={"custom": custom}))
        return CutSet(out_cuts)

    def teardown(self) -> None:
        self._model = None
