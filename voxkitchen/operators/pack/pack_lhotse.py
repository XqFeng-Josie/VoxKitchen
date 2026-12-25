"""Pack Lhotse operator: write manifests that Lhotse and k2/icefall recipes load.

Writes three files to the output directory, in Lhotse's own JSONL format:
  cuts.jsonl.gz          - CutSet; one self-contained cut per VoxKitchen cut
  recordings.jsonl.gz    - RecordingSet; every audio file the cuts point at, once
  supervisions.jsonl.gz  - SupervisionSet; the supervisions of all cuts

``cuts.jsonl.gz`` is all a training script needs. The other two are the pair that
``CutSet.from_manifests`` and icefall's feature extraction scripts start from.
They describe whole audio files, so segments without a supervision (plain VAD
output) exist only in ``cuts.jsonl.gz``.

The JSON is written directly, so Lhotse is not needed to run this operator.

Times follow Lhotse's conventions, which differ per object:
  supervision in a cut            - relative to the start of the cut
  supervision in supervisions     - relative to the start of the recording
  alignment item, in both files   - relative to the start of the recording

Audio is referenced, not copied: paths are written as recorded in the cut, so a
relative path is relative to the directory the pipeline ran in. To train from
another directory, use ``cut.with_recording_path_prefix(...)``.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.recording import Recording
from voxkitchen.schema.supervision import Supervision

logger = logging.getLogger(__name__)


class PackLhotseConfig(OperatorConfig):
    """Configuration for pack_lhotse."""

    output_dir: str | None = None  # defaults to <stage_dir>/lhotse_output


@register_operator
class PackLhotseOperator(Operator):
    """Export CutSet as Lhotse manifests (cuts, recordings, supervisions).

    The output loads with ``lhotse.load_manifest_lazy("cuts.jsonl.gz")`` and works
    in k2/icefall recipes. Metrics and custom fields become custom fields of the
    Lhotse cut, e.g. ``cut.snr``. Word alignments become the ``word`` alignment of
    the supervision they belong to.
    """

    name = "pack_lhotse"
    config_cls = PackLhotseConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False
    reads_audio_bytes = False
    exports_audio_paths = True
    contract_exempt: ClassVar[bool] = True
    # Like pack_jsonl: text, speaker and alignments are exported when present, but
    # audio-only cuts are a normal input. Declaring them would warn on every VAD
    # pipeline.
    optional_reads: ClassVar[list[str]] = []

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackLhotseConfig)
        input_cuts = list(cuts)
        out = Path(self.config.output_dir or str(self.ctx.stage_dir / "lhotse_output"))
        out.mkdir(parents=True, exist_ok=True)

        cut_ids, recording_ids, supervision_ids = _UniqueIds(), _UniqueIds(), _UniqueIds()
        recordings: dict[tuple[object, ...], dict[str, Any]] = {}
        empty: list[str] = []
        misplaced: list[str] = []

        with (
            gzip.open(out / "cuts.jsonl.gz", "wt", encoding="utf-8") as cuts_f,
            gzip.open(out / "recordings.jsonl.gz", "wt", encoding="utf-8") as recordings_f,
            gzip.open(out / "supervisions.jsonl.gz", "wt", encoding="utf-8") as supervisions_f,
        ):
            for cut in input_cuts:
                if cut.recording is None:
                    raise ValueError(f"cut {cut.id!r} has no embedded recording")
                start, duration = _span(cut, cut.recording)
                if duration <= 0:
                    empty.append(cut.id)
                    continue

                key = _content_key(cut.recording)
                recording = recordings.get(key)
                if recording is None:
                    recording = _recording(cut.recording, recording_ids.claim(cut.recording.id))
                    recordings[key] = recording
                    _write_line(recordings_f, recording)

                channel = _channel(cut, recording)
                custom = _custom(cut)
                aligned = _words_by_supervision(cut)
                if aligned:
                    del custom["word_alignments"]

                cut_supervisions = []
                for index, sup in enumerate(cut.supervisions):
                    offset, length = _span_in_cut(sup, cut, duration)
                    if length <= 0:
                        # Unknown times (text for TTS), or times that contradict
                        # the cut. The text still belongs to this cut.
                        if sup.duration > 0:
                            misplaced.append(sup.id)
                        offset, length = 0.0, duration
                    row = _supervision(sup, supervision_ids.claim(sup.id), recording["id"])
                    row.update(start=offset, duration=length)
                    row["channel"] = (
                        sup.channel
                        if sup.channel is not None and isinstance(channel, list)
                        else channel
                    )
                    if index in aligned:
                        row["alignment"] = {"word": _word_items(aligned[index], start, duration)}
                    cut_supervisions.append(row)
                    _write_line(supervisions_f, {**row, "start": round(start + offset, 8)})

                lhotse_cut: dict[str, Any] = {
                    "id": cut_ids.claim(cut.id),
                    "start": start,
                    "duration": duration,
                    "channel": channel,
                    "supervisions": cut_supervisions,
                    "recording": recording,
                    "type": "MultiCut" if isinstance(channel, list) else "MonoCut",
                }
                if custom:
                    lhotse_cut["custom"] = custom
                _write_line(cuts_f, lhotse_cut)

        if empty:
            logger.warning(
                "pack_lhotse: left out %d cut(s) without any audio, e.g. %s", len(empty), empty[0]
            )
        if misplaced:
            logger.warning(
                "pack_lhotse: %d supervision(s) lie entirely outside their cut, e.g. %s; "
                "exported them as covering the whole cut",
                len(misplaced),
                misplaced[0],
            )
        return CutSet(input_cuts)


class _UniqueIds:
    """Hands out ids, adding ``-1``, ``-2``, ... to those already taken.

    Lhotse looks objects up by id. VoxKitchen reuses recording ids when segments
    of one file are written to files of their own, and supervision ids when an
    augmentation stage copies a cut.
    """

    def __init__(self) -> None:
        self._taken: set[str] = set()
        self._copies: Counter[str] = Counter()

    def claim(self, wanted: str) -> str:
        candidate = wanted
        while candidate in self._taken:
            self._copies[wanted] += 1
            candidate = f"{wanted}-{self._copies[wanted]}"
        self._taken.add(candidate)
        return candidate


def _write_line(file: Any, row: dict[str, Any]) -> None:
    file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _span(cut: Cut, recording: Recording) -> tuple[float, float]:
    """Return the cut's start and duration in seconds, as whole numbers of samples.

    Lhotse rounds seconds to the nearest sample; ``load_audio_for_cut`` rounds
    down and stops at the end of the file. Written unchanged, a cut between two
    samples would load shifted, or with an extra sample.
    """
    sr = recording.sampling_rate
    first = int(cut.start * sr)
    count = min(int(cut.duration * sr), recording.num_samples - first)
    return first / sr, count / sr


def _content_key(recording: Recording) -> tuple[object, ...]:
    sources = tuple((s.type, s.source, tuple(s.channels)) for s in recording.sources)
    return (recording.id, sources, recording.sampling_rate, recording.num_samples)


def _recording(recording: Recording, unique_id: str) -> dict[str, Any]:
    return {
        "id": unique_id,
        "sources": [s.model_dump() for s in recording.sources],
        "sampling_rate": recording.sampling_rate,
        "num_samples": recording.num_samples,
        "duration": recording.num_samples / recording.sampling_rate,
    }


def _channel(cut: Cut, recording: dict[str, Any]) -> int | list[int]:
    """Return one channel for a Lhotse MonoCut, or several for a MultiCut."""
    channel = cut.channel
    if channel is None:
        channel = sorted(c for source in recording["sources"] for c in source["channels"])
    if isinstance(channel, list) and len(channel) == 1:
        return channel[0]
    return channel


def _custom(cut: Cut) -> dict[str, Any]:
    """Merge metrics into the custom fields; neither may hide the other."""
    custom = dict(cut.custom)
    for name, value in cut.metrics.items():
        custom[name if name not in custom else f"metric_{name}"] = value
    return custom


def _span_in_cut(sup: Supervision, cut: Cut, cut_duration: float) -> tuple[float, float]:
    """Return the supervision's start and duration relative to its cut.

    VoxKitchen stores supervision times relative to the recording. The result is
    clipped to the cut: ASR segments may end slightly after the audio does, and
    k2 datasets reject supervisions that reach outside their cut.
    """
    start = max(0.0, sup.start - cut.start)
    end = min(cut_duration, sup.start - cut.start + sup.duration)
    return round(start, 8), round(end - start, 8)


def _supervision(sup: Supervision, unique_id: str, recording_id: str) -> dict[str, Any]:
    row: dict[str, Any] = {"id": unique_id, "recording_id": recording_id}
    for field in ("text", "language", "speaker", "gender"):
        value = getattr(sup, field)
        if value is not None:
            row[field] = value
    custom = dict(sup.custom)
    if sup.age_range is not None:
        custom.setdefault("age_range", sup.age_range)
    if custom:
        row["custom"] = custom
    return row


def _words_by_supervision(cut: Cut) -> dict[int, list[dict[str, Any]]]:
    """Distribute ``custom["word_alignments"]`` over the supervisions they belong to.

    qwen3_asr aligns its own transcript, which may follow others on the cut.
    forced_align aligns the joined text of all ASR segments. If the words match
    neither, for example after the text was edited, the first transcript gets
    all of them.
    """
    words = cut.custom.get("word_alignments")
    texts = {i: _letters(s.text) for i, s in enumerate(cut.supervisions) if s.text}
    if not words or not texts:
        return {}
    spoken = [_letters(_word_text(w)) for w in words]
    for index, text in texts.items():
        if text == "".join(spoken):
            return {index: words}

    split: dict[int, list[dict[str, Any]]] = {}
    position = 0
    for index, text in texts.items():
        end, letters = position, ""
        while end < len(words) and len(letters) < len(text):
            letters += spoken[end]
            end += 1
        if letters == text and end > position:
            split[index] = words[position:end]
            position = end
    if position == len(words):
        return split
    return {next(iter(texts)): words}


def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _word_text(word: dict[str, Any]) -> str:
    return str(word["text"] if "text" in word else word["word"])


def _word_items(
    words: list[dict[str, Any]], cut_start: float, cut_duration: float
) -> list[list[Any]]:
    """Return Lhotse alignment items: ``[symbol, start, duration, score]``.

    VoxKitchen counts word times from the start of the cut, Lhotse from the start
    of the recording, even for the supervisions inside a cut.
    """
    items: list[list[Any]] = []
    for word in words:
        start = min(max(float(word["start"]), 0.0), cut_duration)
        end = min(max(float(word["end"]), start), cut_duration)
        items.append([_word_text(word), round(cut_start + start, 8), round(end - start, 8), None])
    return items
