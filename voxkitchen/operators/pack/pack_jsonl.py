"""Pack JSONL operator: write a flat, human-readable JSONL manifest.

Each line is a JSON object with fields:
  id, audio_filepath, offset, duration        — NeMo-compatible audio reference
  origin_id, start, end                       — position in the original recording
  sample_rate, text, gender, speaker, language   — first non-None across supervisions
  supervisions                       — JSON array of all supervisions
  <metric>                           — one field per cut.metrics entry
  channels                           — channels of the file, only if not all are used

``text`` / ``language`` / ``speaker`` are the first non-None values across all
supervisions (backward-compatible shortcut for single-ASR pipelines).
``supervisions`` is a JSON-encoded array containing every Supervision on the
cut — use it to access per-model results when multiple ASR or LangID operators
have run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import origin_span, selected_channels
from voxkitchen.utils.text import cut_text


class PackJsonlConfig(OperatorConfig):
    output_path: str | None = None  # defaults to <stage_dir>/manifest.jsonl


def _derive_origin_id(cut: Cut) -> str:
    """Extract the original source filename from the cut id.

    Operator suffixes follow the ``__<op><idx>`` convention. We strip
    them all to recover the ingest-time name.

    Example: ``demo1__wav__svad3__wav`` → ``demo1``
    """
    import re

    base = cut.id
    # Strip all operator-appended suffixes: __wav, __svad3, __rs16000, __lufs23, etc.
    base = re.sub(r"(__[a-z]+\d*)+$", "", base)
    # Also strip leading "rec-" prefix if present
    base = re.sub(r"^rec-", "", base)
    return base or cut.id


def _audio_filepath(cut: Cut) -> str:
    """Path of the audio this cut points at; read ``duration`` s from ``offset``."""
    if cut.recording and cut.recording.sources:
        return cut.recording.sources[0].source
    return ""


_GENDER_MAP = {"m": "male", "f": "female", "o": "unknown"}


def _flatten_cut(cut: Cut) -> dict[str, object]:
    """Extract a flat dict from a Cut for JSONL output."""
    text = cut_text(cut) or ""
    raw_gender = next((s.gender for s in cut.supervisions if s.gender), "")
    gender = _GENDER_MAP.get(raw_gender, raw_gender or "unknown")
    speaker = next((s.speaker for s in cut.supervisions if s.speaker), "")
    language = next((s.language for s in cut.supervisions if s.language), "")
    sample_rate = cut.recording.sampling_rate if cut.recording else 0

    origin_start, origin_end = origin_span(cut)

    row: dict[str, object] = {
        "id": cut.id,
        "audio_filepath": _audio_filepath(cut),
        "offset": round(cut.start, 3),
        "origin_id": _derive_origin_id(cut),
        "start": round(origin_start, 3),
        "end": round(origin_end, 3),
        "duration": round(cut.duration, 3),
        "sample_rate": sample_rate,
        "text": text,
        "gender": gender,
        "speaker": speaker,
        "language": language,
        "supervisions": [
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
    }
    channels = selected_channels(cut)
    if channels is not None:
        row["channels"] = channels
    for k, v in cut.metrics.items():
        row[k] = round(v, 3) if isinstance(v, float) else v
    word_alignments = (cut.custom or {}).get("word_alignments")
    if word_alignments is not None:
        row["word_alignments"] = word_alignments
    return row


@register_operator
class PackJsonlOperator(Operator):
    """Write a flat JSONL manifest — one JSON object per line.

    Fields: id, audio_filepath, offset, duration, origin_id, start, end,
    sample_rate, text, gender (male/female/unknown), speaker, language,
    plus one field per metric (snr, pitch_mean, ...).

    ``audio_filepath`` + ``offset`` + ``duration`` locate the audio and match
    the NeMo manifest convention. ``start``/``end`` are the segment
    boundaries in the original recording, and ``origin_id`` traces back to
    the source filename.
    """

    name = "pack_jsonl"
    config_cls = PackJsonlConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False
    reads_audio_bytes = False
    exports_audio_paths = True
    contract_exempt: ClassVar[bool] = True
    # pack_jsonl opportunistically exports text/speaker/language/metrics when
    # present, but audio-only JSONL is a normal output shape. Do not declare
    # these as optional_reads, otherwise clean audio-only pipelines warn.
    optional_reads: ClassVar[list[str]] = []

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackJsonlConfig)
        input_cuts = list(cuts)
        out_path = Path(self.config.output_path or str(self.ctx.stage_dir / "manifest.jsonl"))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for cut in input_cuts:
                row = _flatten_cut(cut)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return CutSet(input_cuts)
