"""SpeakerSegment operator: cut diarized recordings into single-speaker clips."""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise
from typing import Any, ClassVar, TypeVar

import numpy as np
from pydantic import model_validator

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.custom_fields import SEGMENT_DROPS, segment_custom
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import load_audio_for_cut
from voxkitchen.utils.time import now_utc

logger = logging.getLogger(__name__)

# Times are in seconds from the start of the recording.
_Span = tuple[float, float]  # start, end
_Word = tuple[float, float, dict[str, Any]]  # start, end, entry of word_alignments
_T = TypeVar("_T")

_EPS = 1e-6  # absorbs float noise when comparing seconds
_TEXT_TOLERANCE = 0.01  # operators round times to milliseconds
_QUIET_WINDOW = 0.1  # seconds over which loudness is averaged

# What pyannote-based diarizers call people. Every file starts again at 00.
_FILE_LOCAL_LABEL = re.compile(r"SPEAKER_\d+")


class SpeakerSegmentConfig(OperatorConfig):
    max_gap: float = 0.5  # join turns of one speaker separated by a pause up to this long
    min_duration: float = 2.0  # drop shorter clips
    max_duration: float = 15.0  # split longer clips

    @model_validator(mode="after")
    def _check_durations(self) -> SpeakerSegmentConfig:
        if self.max_gap < 0:
            raise ValueError("max_gap must not be negative")
        if not 0 < self.min_duration < self.max_duration:
            raise ValueError("min_duration must be above 0 and below max_duration")
        return self


@register_operator
class SpeakerSegmentOperator(Operator):
    """Cut diarized recordings into clips that each contain exactly one speaker.

    Run it after ``pyannote_diarize``, or on any input whose supervisions have
    ``speaker``. Every clip is a time range of the same recording; no new audio
    is written. Speech is left out only where

    - two speakers talk at the same time, or
    - a speaker's stretch is shorter than ``min_duration``. Turns of one speaker
      form one stretch when the pause between them is at most ``max_gap`` and
      nobody else speaks in it.

    A stretch longer than ``max_duration`` is split at the longest pause between
    turns, else between two words of ``custom["word_alignments"]``, else at the
    quietest point of the audio. The search covers the second half of the allowed
    length first, so clips do not get shorter than necessary. The audio is only
    read if no pause between turns can be used. If ``max_duration`` is less than
    twice ``min_duration``, a split can leave a rest that is too short to keep.

    Cuts without speaker labels produce no clips.

    **Order: diarize, then speaker_segment, then ASR.** Text that exists before
    this stage is kept only if it fits: when any transcript segment or aligned
    word reaches past the edge of a clip, part of it was cut off or belongs to
    somebody else, and the clip gets no text at all rather than a wrong one.
    Fields that describe the whole input, such as ``custom["reference_text"]`` and
    embeddings, are always removed.

    Speaker labels are passed on unchanged, so equal labels mean the same person,
    also across recordings. That holds for corpus speaker ids and for the labels of
    ``pyannote_diarize``, which contain the cut id. It does not hold for a manifest
    made from another diarizer's output, where every file has its own SPEAKER_00:
    put the file name into those labels first. The log warns about such labels.
    """

    name = "speaker_segment"
    config_cls = SpeakerSegmentConfig
    device = "cpu"
    produces_audio = False
    reads_audio_bytes = True
    reads: ClassVar[list[str]] = ["audio", "supervisions.speaker"]
    writes: ClassVar[list[str]] = ["supervisions.speaker"]
    # Text and custom.word_alignments are used when present. Declaring them as
    # optional_reads would warn about the recommended order, which has neither.
    clears: ClassVar[list[str]] = [
        "metrics.*",
        *(f"custom.{key}" for key in SEGMENT_DROPS if key != "word_alignments"),
    ]

    _warned_about_labels = False

    def process(self, cuts: CutSet) -> CutSet:
        out: list[Cut] = []
        for cut in cuts:
            out.extend(self._segment_cut(cut))
        for clip in out:
            speaker = clip.supervisions[0].speaker or ""
            if not self._warned_about_labels and _FILE_LOCAL_LABEL.fullmatch(speaker):
                self._warned_about_labels = True
                logger.warning(
                    "speaker label %r (cut %s) says nothing about the recording: if several "
                    "recordings use it, different people get the same label",
                    speaker,
                    clip.id,
                )
        return CutSet(out)

    def _segment_cut(self, cut: Cut) -> list[Cut]:
        assert isinstance(self.config, SpeakerSegmentConfig)
        turns = _speaker_turns(cut)
        if not turns:
            logger.warning("cut %s has no speaker labels, made no clips from it", cut.id)
            return []

        words = _aligned_words(cut)
        children: list[Cut] = []
        without_text = 0
        for speaker, speech in _single_speaker_stretches(turns, self.config.max_gap):
            for start, end in self._split(cut, speech, words):
                if end - start < self.config.min_duration - _EPS:
                    continue
                clip_id = f"{cut.id}__spkseg{len(children)}"
                child, lost_text = self._make_clip(cut, clip_id, speaker, start, end, words)
                children.append(child)
                without_text += lost_text

        if not children:
            logger.warning(
                "cut %s: nobody speaks alone for %g s, made no clips from it",
                cut.id,
                self.config.min_duration,
            )
        if without_text:
            logger.warning(
                "cut %s: %d of %d clips got no text because it reaches past the clip; "
                "run ASR after speaker_segment",
                cut.id,
                without_text,
                len(children),
            )
        return children

    def _split(self, cut: Cut, speech: list[_Span], words: list[_Word]) -> list[_Span]:
        """Divide one stretch, given as its speech intervals, into clips."""
        assert isinstance(self.config, SpeakerSegmentConfig)
        start, end = speech[0][0], speech[-1][1]
        if end - start <= self.config.max_duration + _EPS:
            return [(start, end)]

        spoken = [(a, b) for a, b, _ in words if b > start and a < end]
        # A pause is no good place to cut if the alignment has a word there.
        turn_pauses = [
            (a, b)
            for (_, a), (b, _) in pairwise(speech)
            if not any(word_start < b and word_end > a for word_start, word_end in spoken)
        ]
        word_pauses = []
        spoken_until = spoken[0][1] if spoken else 0.0
        for word_start, word_end in spoken[1:]:
            if word_start >= spoken_until:
                word_pauses.append((spoken_until, word_start))
            spoken_until = max(spoken_until, word_end)

        clips: list[_Span] = []
        while end - start > self.config.max_duration + _EPS:
            clip_end, next_start = self._find_pause(cut, start, end, turn_pauses, word_pauses)
            clips.append((start, clip_end))
            start = next_start
        clips.append((start, end))
        return clips

    def _find_pause(
        self,
        cut: Cut,
        start: float,
        end: float,
        turn_pauses: list[_Span],
        word_pauses: list[_Span],
    ) -> _Span:
        """Return where the clip that begins at ``start`` ends and the next one begins."""
        assert isinstance(self.config, SpeakerSegmentConfig)
        earliest = start + self.config.min_duration
        rest = end - self.config.min_duration  # the next clip must begin by then
        if rest < earliest:
            rest = end  # not enough for two clips
        latest = min(start + self.config.max_duration, rest)
        middle = max(earliest, start + self.config.max_duration / 2)

        for search_from in (middle, earliest):
            pauses = [
                (a, b) for a, b in turn_pauses if search_from <= a <= latest + _EPS and b <= rest
            ]
            if pauses:
                return _longest(pauses)
            pauses = [
                (max(a, search_from), min(b, latest))
                for a, b in word_pauses
                if b >= search_from and a <= latest
            ]
            if pauses:
                point = _quietest_point(cut, *_longest(pauses))
                return point, point
        point = _quietest_point(cut, middle, latest)
        return point, point

    def _make_clip(
        self, cut: Cut, clip_id: str, speaker: str, start: float, end: float, words: list[_Word]
    ) -> tuple[Cut, bool]:
        """Return the clip, and whether it had to go without the text it overlaps."""
        assert isinstance(self.config, SpeakerSegmentConfig)
        own = [
            s for s in cut.supervisions if s.speaker == speaker and _overlaps(_span(s), start, end)
        ]
        supervisions = [
            Supervision(
                id=f"{clip_id}__speaker",
                recording_id=cut.recording_id,
                start=start,
                duration=end - start,
                speaker=speaker,
                language=_agreed(s.language for s in own),
                gender=_agreed(s.gender for s in own),
                age_range=_agreed(s.age_range for s in own),
            )
        ]

        custom = segment_custom(cut)
        clip_words = [(a, b, word) for a, b, word in words if _overlaps((a, b), start, end)]
        texts = [
            s
            for s in cut.supervisions
            if s.text and s.text.strip() and _overlaps(_span(s), start, end)
        ]
        complete = all(
            a >= start - _TEXT_TOLERANCE and b <= end + _TEXT_TOLERANCE
            for a, b in [*(_span(s) for s in texts), *((a, b) for a, b, _ in clip_words)]
        )
        if complete:
            for sup in texts:
                text_start = max(sup.start, start)
                text_end = min(sup.start + sup.duration, end)
                supervisions.append(
                    sup.model_copy(
                        update={
                            "start": text_start,
                            "duration": text_end - text_start,
                            "speaker": speaker,
                        }
                    )
                )
            if clip_words:
                custom["word_alignments"] = [
                    {
                        **word,
                        "start": round(max(a, start) - start, 3),
                        "end": round(min(b, end) - start, 3),
                    }
                    for a, b, word in clip_words
                ]

        clip = cut.model_copy(
            update={
                "id": clip_id,
                "start": start,
                "duration": end - start,
                "supervisions": supervisions,
                "metrics": {},
                "provenance": Provenance(
                    source_cut_id=cut.id,
                    generated_by=(
                        f"speaker_segment@{self.config.min_duration}-{self.config.max_duration}s"
                    ),
                    stage_name=getattr(self.ctx, "stage_name", "unknown"),
                    created_at=now_utc(),
                    pipeline_run_id=getattr(self.ctx, "pipeline_run_id", "unknown"),
                ),
                "custom": custom,
            }
        )
        return clip, bool(texts) and not complete


def _speaker_turns(cut: Cut) -> list[tuple[float, float, str]]:
    """Return ``(start, end, speaker)`` of all labelled supervisions, clipped to the cut.

    Rounding makes touching turns meet exactly. Without it, ``start + duration``
    can end up just before a sample that belongs to somebody else.
    """
    turns = []
    for sup in cut.supervisions:
        start = round(max(sup.start, cut.start), 6)
        end = round(min(sup.start + sup.duration, cut.start + cut.duration), 6)
        if sup.speaker and end > start:
            turns.append((start, end, sup.speaker))
    return turns


def _single_speaker_stretches(
    turns: list[tuple[float, float, str]], max_gap: float
) -> list[tuple[str, list[_Span]]]:
    """Return ``(speaker, speech intervals)`` for every stretch with a single speaker.

    The intervals of a stretch are at most ``max_gap`` apart. Time in which two
    speakers overlap is in no stretch and separates the ones around it.
    """
    changes: defaultdict[float, list[tuple[str, int]]] = defaultdict(list)
    for start, end, speaker in turns:
        changes[start].append((speaker, 1))
        changes[end].append((speaker, -1))

    stretches: list[tuple[str, list[_Span]]] = []
    active: Counter[str] = Counter()
    joinable = False  # False after an overlap
    for start, end in pairwise(sorted(changes)):
        for speaker, step in changes[start]:
            active[speaker] += step
        speaking = [speaker for speaker, count in active.items() if count > 0]
        if len(speaking) > 1:
            joinable = False
        if len(speaking) != 1:
            continue

        speech = stretches[-1][1] if joinable and stretches[-1][0] == speaking[0] else []
        if speech and start == speech[-1][1]:
            speech[-1] = (speech[-1][0], end)
        elif speech and start - speech[-1][1] <= max_gap + _EPS:
            speech.append((start, end))
        else:
            stretches.append((speaking[0], [(start, end)]))
        joinable = True
    return stretches


def _quietest_point(cut: Cut, start: float, end: float) -> float:
    """Return the middle of the quietest 0.1 s between ``start`` and ``end``."""
    if end - start <= _QUIET_WINDOW:
        return (start + end) / 2
    audio, sr = load_audio_for_cut(cut.model_copy(update={"start": start, "duration": end - start}))
    power = np.square(audio, dtype=np.float64)
    if power.ndim == 2:
        power = power.mean(axis=1)
    width = int(_QUIET_WINDOW * sr)
    total = np.concatenate(([0.0], np.cumsum(power)))
    quietest = int(np.argmin(total[width:] - total[:-width]))
    return start + (quietest + width / 2) / sr


def _aligned_words(cut: Cut) -> list[_Word]:
    """Return the aligned words in order. The cut stores their times relative to itself."""
    words = [
        (cut.start + word["start"], cut.start + word["end"], word)
        for word in cut.custom.get("word_alignments") or []
    ]
    return sorted(words, key=lambda word: word[:2])


def _span(sup: Supervision) -> _Span:
    return sup.start, sup.start + sup.duration


def _overlaps(span: _Span, start: float, end: float) -> bool:
    return span[1] > start + _TEXT_TOLERANCE and span[0] < end - _TEXT_TOLERANCE


def _longest(pauses: list[_Span]) -> _Span:
    """Return the longest pause, and among equal ones the last."""
    return max(pauses, key=lambda pause: (pause[1] - pause[0], pause[0]))


def _agreed(values: Iterable[_T | None]) -> _T | None:
    """Return the value if all that are set are the same, else None."""
    found = {value for value in values if value is not None}
    return found.pop() if len(found) == 1 else None
