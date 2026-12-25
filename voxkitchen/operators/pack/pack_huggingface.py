"""Pack HuggingFace operator: write a HuggingFace Dataset with an audio column.

Saves the dataset to disk at ``<output_dir>``.  Each sample has fields:
  id, audio, text, speaker, language, duration   — first non-None across supervisions
  supervisions                                    — JSON string of all supervisions

``supervisions`` is a JSON-encoded list so downstream code can access per-model
results when multiple ASR or LangID operators have run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import cut_wav_bytes, spans_whole_file
from voxkitchen.utils.text import cut_text


class PackHuggingFaceConfig(OperatorConfig):
    """Configuration for pack_huggingface."""

    output_dir: str | None = None


@register_operator
class PackHuggingFaceOperator(Operator):
    """Export CutSet as a HuggingFace Dataset with audio column.

    .. warning::
       Recent HuggingFace ``datasets`` versions may require ``torchcodec``
       when decoding ``Audio`` rows into arrays. Install ``torchcodec`` in the
       training environment, or cast with ``Audio(decode=False)`` when reading
       metadata/embedded audio bytes only.
    """

    name = "pack_huggingface"
    config_cls = PackHuggingFaceConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False  # the cuts keep pointing at their existing audio
    reads_audio_bytes = True
    required_extras: ClassVar[list[str]] = ["pack"]
    # Text is the only optional field whose absence usually changes the
    # usefulness of a HuggingFace speech dataset. Other metadata is exported
    # opportunistically when present and should not make examples warn.
    optional_reads: ClassVar[list[str]] = ["supervisions.text"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackHuggingFaceConfig)
        from datasets import Audio, Dataset

        input_cuts = list(cuts)
        records = []
        for cut in input_cuts:
            audio: dict[str, object] | None = None
            if cut.recording is not None:
                audio = (
                    {"path": cut.recording.sources[0].source, "bytes": None}
                    if spans_whole_file(cut)
                    # A segment of a longer file: embed only its time range.
                    else {"path": f"{cut.id}.wav", "bytes": cut_wav_bytes(cut)}
                )
            records.append(
                {
                    "id": cut.id,
                    "audio": audio,
                    "text": cut_text(cut),
                    "speaker": next((s.speaker for s in cut.supervisions if s.speaker), None),
                    "language": next((s.language for s in cut.supervisions if s.language), None),
                    "duration": cut.duration,
                    "supervisions": json.dumps(
                        [
                            {
                                "id": s.id,
                                "text": s.text,
                                "language": s.language,
                                "speaker": s.speaker,
                                "gender": s.gender,
                                "custom": s.custom,
                            }
                            for s in cut.supervisions
                        ],
                        ensure_ascii=False,
                    ),
                }
            )

        ds = Dataset.from_list(records)
        ds = ds.cast_column("audio", Audio())
        out_dir = Path(self.config.output_dir or str(self.ctx.stage_dir / "hf_output"))
        ds.save_to_disk(str(out_dir))

        return CutSet(input_cuts)
