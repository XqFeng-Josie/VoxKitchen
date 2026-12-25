"""Unit tests for speaker_segment.

Every speaker has their own noise signal, and a recording is the sum of what its
speakers say. A clip is right if it equals the signal of its speaker sample by
sample: anybody else's voice in it would show.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from voxkitchen.operators.registry import get_operator
from voxkitchen.operators.segment import speaker_segment
from voxkitchen.operators.segment.speaker_segment import (
    SpeakerSegmentConfig,
    SpeakerSegmentOperator,
)
from voxkitchen.pipeline.loader import load_pipeline_spec
from voxkitchen.pipeline.preflight import preflight_spec
from voxkitchen.pipeline.runner import run_pipeline
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.io import SCHEMA_VERSION, HeaderRecord
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.recording import AudioSource, Recording
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import load_audio_for_cut
from voxkitchen.utils.text import cut_text

_SR = 2000
_NOW = datetime(2026, 4, 11, tzinfo=timezone.utc)

_Turn = tuple[str, float, float]  # speaker, start, end
_Tracks = dict[str, np.ndarray[Any, Any]]


def _record(
    path: Path,
    turns: Sequence[_Turn],
    duration: float,
    *,
    start: float = 0.0,
    dips: Sequence[tuple[float, float]] = (),
) -> tuple[Cut, _Tracks]:
    """Write a recording of ``turns`` and return a cut of it with each speaker's signal.

    The cut begins at ``start`` seconds. Everybody whispers during ``dips``.
    """
    n = round(duration * _SR)
    tracks: _Tracks = {}
    for speaker in {speaker for speaker, _, _ in turns}:
        voice = np.random.default_rng(ord(speaker[-1])).uniform(-0.3, 0.3, n)
        speaks = np.zeros(n, dtype=bool)
        for who, begin, end in turns:
            if who == speaker:
                speaks[round(begin * _SR) : round(end * _SR)] = True
        tracks[speaker] = np.where(speaks, voice, 0).astype(np.float32)
    for begin, end in dips:
        for track in tracks.values():
            track[round(begin * _SR) : round(end * _SR)] *= 0.01
    mix = np.sum(list(tracks.values()), axis=0) if tracks else np.zeros(n)
    sf.write(path, mix.astype(np.float32), _SR, subtype="FLOAT")

    recording = Recording(
        id=path.stem,
        sources=[AudioSource(type="file", channels=[0], source=str(path))],
        sampling_rate=_SR,
        num_samples=n,
        duration=duration,
        num_channels=1,
    )
    cut = Cut(
        id=path.stem,
        recording_id=path.stem,
        start=start,
        duration=duration - start,
        recording=recording,
        supervisions=[
            _sup(f"turn{i}", begin, end, speaker=speaker)
            for i, (speaker, begin, end) in enumerate(turns)
        ],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=_NOW,
            pipeline_run_id="run-test",
        ),
    )
    return cut, tracks


def _sup(id_: str, start: float, end: float, **fields: Any) -> Supervision:
    return Supervision(id=id_, recording_id="rec", start=start, duration=end - start, **fields)


def _segment(cut: Cut, **config: Any) -> list[Cut]:
    op = SpeakerSegmentOperator(SpeakerSegmentConfig(**config), ctx=object())  # type: ignore[arg-type]
    return list(op.process(CutSet([cut])))


def _spans(clips: list[Cut]) -> list[tuple[str | None, float, float]]:
    return [
        (c.supervisions[0].speaker, round(c.start, 6), round(c.start + c.duration, 6))
        for c in clips
    ]


def _assert_only_own_voice(clip: Cut, tracks: _Tracks) -> None:
    audio, _ = load_audio_for_cut(clip)
    first = int(clip.start * _SR)
    speaker = clip.supervisions[0].speaker
    assert speaker is not None
    # The loader rounds down to whole samples, so float noise can add the one
    # before the clip.
    np.testing.assert_array_equal(audio[1:], tracks[speaker][first + 1 : first + len(audio)])


@pytest.fixture
def no_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_cut: Cut) -> None:
        raise AssertionError("read the audio although the pauses are known")

    monkeypatch.setattr(speaker_segment, "load_audio_for_cut", fail)


def test_is_registered() -> None:
    assert get_operator("speaker_segment") is SpeakerSegmentOperator


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        pytest.param(
            [("A", 1, 4), ("B", 5, 9)],
            [("A", 1, 4), ("B", 5, 9)],
            id="silence between speakers",
        ),
        pytest.param(
            [("A", 0, 3), ("B", 3, 6), ("A", 6, 9)],
            [("A", 0, 3), ("B", 3, 6), ("A", 6, 9)],
            id="touching turns",
        ),
        pytest.param(
            [("A", 0, 5), ("B", 4, 8)],
            [("A", 0, 4), ("B", 5, 8)],
            id="partial overlap",
        ),
        pytest.param(
            [("A", 0, 9), ("B", 3, 6)],
            [("A", 0, 3), ("A", 6, 9)],
            id="nested turn",
        ),
        pytest.param(
            [("A", 0, 5), ("A", 3, 8), ("A", 4, 4.5)],
            [("A", 0, 8)],
            id="overlapping turns of one speaker",
        ),
        pytest.param(
            [("A", 0, 1.5), ("A", 2, 4)],
            [("A", 0, 4)],
            id="pause of max_gap",
        ),
        pytest.param(
            [("A", 0, 2), ("A", 2.6, 5)],
            [("A", 0, 2), ("A", 2.6, 5)],
            id="pause above max_gap",
        ),
        pytest.param(
            [("A", 0, 2.5), ("B", 2.6, 2.8), ("A", 2.9, 5)],
            [("A", 0, 2.5), ("A", 2.9, 5)],
            id="somebody else in the pause",
        ),
        pytest.param(
            [("A", 0, 2.5), ("B", 2.6, 2.8), ("C", 2.6, 2.8), ("A", 2.9, 5)],
            [("A", 0, 2.5), ("A", 2.9, 5)],
            id="two others in the pause",
        ),
        pytest.param(
            [("A", 0, 1.9), ("B", 3, 5)],
            [("B", 3, 5)],
            id="below and at min_duration",
        ),
    ],
)
def test_turns_become_single_speaker_clips(
    tmp_path: Path, no_audio: None, turns: list[_Turn], expected: list[_Turn]
) -> None:
    cut, tracks = _record(tmp_path / "ep.wav", turns, 10)
    clips = _segment(cut)

    assert _spans(clips) == expected
    for clip in clips:
        assert clip.recording == cut.recording
        assert clip.provenance.source_cut_id == cut.id
        _assert_only_own_voice(clip, tracks)


def test_float_noise_does_not_move_a_boundary(tmp_path: Path) -> None:
    """Loading rounds down, so 2.9999999999999996 s would begin with B's last sample."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 8)], 8)
    noisy = _sup("b", 2.1, 3, speaker="B").model_copy(update={"duration": 0.8999999999999995})
    assert noisy.start + noisy.duration < 3
    clips = _segment(cut.model_copy(update={"supervisions": [*cut.supervisions, noisy]}))
    assert _spans(clips) == [("A", 0, 2.1), ("A", 3, 8)]
    assert clips[1].start == 3


@pytest.mark.parametrize("seed", range(25))
def test_no_speech_is_lost_or_mixed(tmp_path: Path, seed: int) -> None:
    """Random conversations, compared with the owner of every 10 ms."""
    rng = np.random.default_rng(seed)
    step = 0.01
    turns: list[_Turn] = []
    now = 0.0
    for _ in range(40):
        begin = max(0.0, round(now + rng.uniform(-3, 1.5), 2))
        end = round(begin + rng.choice([rng.uniform(0.1, 3), rng.uniform(3, 45)]), 2)
        turns.append((str(rng.choice(["A", "B", "C"])), begin, end))
        now = end
    duration = max(end for _, _, end in turns) + 1
    cut, tracks = _record(tmp_path / "ep.wav", turns, duration)
    config = SpeakerSegmentConfig()
    clips = _segment(cut)

    n = round(duration / step)
    speaking = {s: np.zeros(n, dtype=bool) for s in tracks}
    for speaker, begin, end in turns:
        speaking[speaker][round(begin / step) : round(end / step)] = True
    count = np.sum(list(speaking.values()), axis=0)
    # Clips may also be cut between two grid points.
    centers = (np.arange(n) + 0.5) * step
    covered = {s: np.zeros(n, dtype=bool) for s in tracks}
    for clip in clips:
        assert clip.duration >= config.min_duration - 1e-6
        assert clip.duration <= config.max_duration + 1e-6
        _assert_only_own_voice(clip, tracks)
        inside = (centers >= clip.start) & (centers < clip.start + clip.duration)
        assert not (inside & (count > 1)).any()
        assert not any((inside & c).any() for c in covered.values()), "clips overlap"
        covered[clip.supervisions[0].speaker or ""] |= inside

    # Whoever speaks alone for min_duration must be in a clip from start to end.
    for speaker, active in speaking.items():
        alone = np.concatenate(([False], active & (count == 1), [False]))
        edges = np.flatnonzero(np.diff(alone.astype(int)))
        for first, last in zip(edges[::2], edges[1::2], strict=True):
            if (last - first) * step >= config.min_duration:
                assert covered[speaker][first:last].all(), (speaker, first * step, last * step)


def test_monologue_is_cut_where_it_is_quietest(tmp_path: Path) -> None:
    """Without any known pause. The dip at 3 s is too early to be used."""
    cut, tracks = _record(
        tmp_path / "ep.wav", [("A", 0, 32)], 32, dips=[(3, 3.3), (11, 11.2), (22, 22.2)]
    )
    clips = _segment(cut)

    assert len(clips) == 3
    assert 11 < clips[1].start < 11.2
    assert 22 < clips[2].start < 22.2
    assert clips[0].start == 0
    assert clips[-1].start + clips[-1].duration == pytest.approx(32)
    for before, after in pairwise(clips):
        assert before.start + before.duration == pytest.approx(after.start)
    for clip in clips:
        _assert_only_own_voice(clip, tracks)


def test_quietest_point_considers_all_channels(tmp_path: Path) -> None:
    """The first channel is silent at 9 s, but the voice is on the second one."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 20)], 20)
    rng = np.random.default_rng(0)
    audio = rng.uniform(-0.3, 0.3, (20 * _SR, 2))
    audio[9 * _SR : 10 * _SR, 0] = 0
    audio[round(12 * _SR) : round(12.2 * _SR)] = 0
    sf.write(tmp_path / "ep.wav", audio, _SR)
    clips = _segment(cut)
    assert 12 < clips[1].start < 12.2


def test_monologue_is_cut_in_the_longest_pause_between_turns(
    tmp_path: Path, no_audio: None
) -> None:
    turns = [("A", 0, 4), ("A", 4.5, 9), ("A", 9.4, 13), ("A", 13.2, 20)]
    cut, tracks = _record(tmp_path / "ep.wav", turns, 20)
    clips = _segment(cut)

    # 4-4.5 s is longer, but would make the first clip needlessly short. The
    # pause itself is in neither clip.
    assert _spans(clips) == [("A", 0, 9), ("A", 9.4, 20)]
    for clip in clips:
        _assert_only_own_voice(clip, tracks)


def test_early_pause_is_better_than_cutting_speech(tmp_path: Path, no_audio: None) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 4), ("A", 4.5, 19)], 19)
    assert _spans(_segment(cut)) == [("A", 0, 4), ("A", 4.5, 19)]


@pytest.mark.parametrize("duration", [15.0, 15.1, 16.9, 17.1, 30.05, 31.0])
def test_splitting_leaves_no_rest_below_min_duration(tmp_path: Path, duration: float) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, duration)], duration)
    clips = _segment(cut)
    assert sum(c.duration for c in clips) == pytest.approx(duration)
    assert all(2 <= c.duration <= 15 for c in clips)


def test_pause_too_close_to_the_end_is_not_used(tmp_path: Path) -> None:
    """Cutting at 13.9 s would leave 1.6 s, too short to keep."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 13.9), ("A", 14.4, 16)], 16)
    clips = _segment(cut)
    assert sum(c.duration for c in clips) == pytest.approx(16)


def test_min_duration_close_to_max_duration(tmp_path: Path) -> None:
    """9 s cannot become two clips of 5 to 8 s. One is kept."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 9)], 9)
    clips = _segment(cut, min_duration=5, max_duration=8)
    assert len(clips) == 1
    assert 5 <= clips[0].duration <= 8


def test_monologue_is_cut_between_words(tmp_path: Path) -> None:
    """The input cut starts at 10 s; word times count from there."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 10, 30)], 30, start=10, dips=[(22.3, 22.5)])
    # Words of 0.9 s. The pause after "w12" (ends 22.9) is longer than the others.
    words = [{"text": f"w{i}", "start": float(i), "end": i + 0.9} for i in range(20)]
    words[12]["end"] = 12.7
    cut = cut.model_copy(update={"custom": {"word_alignments": words, "show": "x"}})
    first, second = _segment(cut)

    assert 22.7 <= second.start <= 23.0  # not in the dip, which is inside a word
    assert first.start + first.duration == second.start
    assert [w["text"] for w in first.custom["word_alignments"]] == [f"w{i}" for i in range(13)]
    assert second.custom["show"] == "x"
    word = second.custom["word_alignments"][0]
    assert word["text"] == "w13"
    assert second.start + word["start"] == pytest.approx(23, abs=1e-3)
    assert second.start + word["end"] == pytest.approx(23.9, abs=1e-3)


def test_pause_between_turns_is_not_used_if_a_word_is_there(tmp_path: Path) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 9), ("A", 9.4, 18)], 18)
    words = [{"text": "a", "start": 0, "end": 10.2}, {"text": "b", "start": 10.3, "end": 18}]
    cut = cut.model_copy(update={"custom": {"word_alignments": words}})
    _, second = _segment(cut)
    assert 10.2 <= second.start <= 10.3


def test_cut_that_does_not_start_at_zero(tmp_path: Path) -> None:
    """Turns outside of the cut are ignored, and those at its edge end there."""
    turns = [("A", 0, 3), ("A", 4, 9), ("B", 9, 14)]
    cut, tracks = _record(tmp_path / "ep.wav", turns, 14, start=5)
    cut = cut.model_copy(update={"duration": 7.0, "custom": {"origin_start": 100.0}})
    clips = _segment(cut)

    assert _spans(clips) == [("A", 5, 9), ("B", 9, 12)]
    for clip in clips:
        assert clip.custom == {"origin_start": 100.0}  # where the file starts, not the clip
        assert clip.supervisions[0].start == clip.start
        assert clip.supervisions[0].duration == clip.duration
        _assert_only_own_voice(clip, tracks)


@pytest.mark.parametrize("supervisions", [[], [_sup("vad", 0, 5), _sup("asr", 0, 5, text="hi")]])
def test_cut_without_speakers_makes_no_clips(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, supervisions: list[Supervision]
) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [], 5)
    with caplog.at_level(logging.WARNING):
        assert _segment(cut.model_copy(update={"supervisions": supervisions})) == []
    assert "ep has no speaker labels" in caplog.text


def _with_text(cut: Cut, *texts: Supervision) -> Cut:
    return cut.model_copy(update={"supervisions": [*cut.supervisions, *texts]})


def test_text_inside_a_clip_is_kept(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 5), ("B", 5, 9)], 9)
    cut = _with_text(
        cut,
        _sup("ep__asr_0", 0, 2, text="one", language="en"),
        _sup("ep__asr_1", 2, 4.99, text="two", language="en"),
        _sup("ep__asr_2", 4.995, 9.004, text="three"),
    )
    with caplog.at_level(logging.WARNING):
        first, second = _segment(cut)

    assert not caplog.records
    assert cut_text(first) == "one two"
    assert cut_text(second) == "three"
    assert {s.speaker for s in first.supervisions} == {"A"}
    assert [s.language for s in first.supervisions] == [None, "en", "en"]
    # Rounding differences are removed: nothing reaches out of the clip.
    assert (second.supervisions[1].start, second.supervisions[1].duration) == (5, 4)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(_sup("t", 3, 7, text="mine and yours"), id="shared by two speakers"),
        pytest.param(_sup("t", 3, 5.2, text="cut off"), id="reaches past the clip"),
    ],
)
def test_text_that_does_not_fit_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, text: Supervision
) -> None:
    """The sentence that would fit is left out too: it is not the whole transcript."""
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 5), ("B", 5.1, 9)], 9)
    with caplog.at_level(logging.WARNING):
        clips = _segment(_with_text(cut, _sup("t0", 0, 3, text="fits"), text))
    assert _spans(clips) == [("A", 0, 5), ("B", 5.1, 9)]
    assert [s.text for c in clips for s in c.supervisions] == [None, None]
    assert "2 of 2 clips got no text" in caplog.text


def test_turns_with_their_own_text(tmp_path: Path) -> None:
    """Corpus manifests have speaker and text in one supervision."""
    cut, _ = _record(tmp_path / "ep.wav", [], 40)
    details: dict[str, Any] = {"gender": "f", "language": "en"}
    cut = _with_text(
        cut,
        _sup("s0", 0, 3, speaker="p225", text="whole", **details),
        _sup("s1", 4, 24, speaker="p225", text="split into two", **details),
        _sup("s2", 25, 29, speaker="p226", text="loses its end", gender="m"),
        _sup("s3", 28, 32, speaker="p225", text="loses its start"),
    )
    clips = _segment(cut)

    assert [c.supervisions[0].speaker for c in clips] == ["p225"] * 3 + ["p226", "p225"]
    assert [cut_text(c) for c in clips] == ["whole", None, None, None, None]
    # What describes the speaker and not the words survives.
    assert [c.supervisions[0].gender for c in clips] == ["f", "f", "f", "m", None]
    assert clips[1].supervisions[0].language == "en"


def test_word_cut_in_half_invalidates_text_and_alignment(tmp_path: Path) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 5), ("B", 5, 9)], 9)
    words = [
        {"text": "one", "start": 1, "end": 2},
        {"text": "two", "start": 4.8, "end": 5.2},
        {"text": "three", "start": 6, "end": 7},
    ]
    cut = _with_text(cut, _sup("t0", 1, 5, text="one two"), _sup("t1", 6, 7, text="three"))
    for clip in _segment(cut.model_copy(update={"custom": {"word_alignments": words}})):
        assert cut_text(clip) is None
        assert "word_alignments" not in clip.custom


def test_fields_about_the_whole_input_are_removed(tmp_path: Path) -> None:
    cut, _ = _record(tmp_path / "ep.wav", [("A", 0, 5)], 5)
    custom = {"reference_text": "everything", "speaker_embedding": [0.1], "episode": 7}
    (clip,) = _segment(cut.model_copy(update={"metrics": {"snr": 9.0}, "custom": custom}))
    assert clip.metrics == {}
    assert clip.custom == {"episode": 7}


@pytest.mark.parametrize(
    ("label", "warns"), [("p225", False), ("ep__SPEAKER_00", False), ("SPEAKER_00", True)]
)
def test_labels_are_kept_and_file_local_ones_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, label: str, warns: bool
) -> None:
    """A corpus speaker who appears in many files must stay one person."""
    cut, _ = _record(tmp_path / "ep.wav", [(label, 0, 5)], 5)
    with caplog.at_level(logging.WARNING):
        (clip,) = _segment(cut)
    assert clip.supervisions[0].speaker == label
    assert ("different people" in caplog.text) == warns


def test_ids_do_not_depend_on_the_shard(tmp_path: Path) -> None:
    turns = [("A", 0, 20), ("B", 19, 25), ("A", 25, 30)]
    cuts = [_record(tmp_path / f"ep{i}.wav", turns, 30)[0] for i in range(3)]
    op = SpeakerSegmentOperator(SpeakerSegmentConfig(), ctx=object())  # type: ignore[arg-type]
    together = [c.id for c in op.process(CutSet(cuts))]
    apart = [c.id for cut in reversed(cuts) for c in op.process(CutSet([cut]))]

    assert sorted(together) == sorted(apart)
    assert len(set(together)) == len(together) == 12
    assert together[0] == "ep0__spkseg0"


@pytest.mark.parametrize(
    "config",
    [{"max_gap": -0.1}, {"min_duration": 0}, {"min_duration": 5, "max_duration": 5}],
)
def test_invalid_durations_are_rejected(config: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        SpeakerSegmentConfig(**config)  # type: ignore[arg-type]


def test_pipeline_exports_only_the_speakers_own_voice(tmp_path: Path) -> None:
    """Manifest → speaker_segment → files → pack_jsonl, compared with the source."""
    recorded = {
        "one": _record(
            tmp_path / "one.wav", [("A", 0, 20), ("B", 18, 24), ("A", 24.5, 25)], 30, start=1
        ),
        "two": _record(tmp_path / "two.wav", [("B", 0, 3), ("C", 3, 7), ("B", 4, 4.5)], 8),
        "silent": _record(tmp_path / "silent.wav", [], 3),
    }
    CutSet(cut for cut, _ in recorded.values()).to_jsonl_gz(
        tmp_path / "in.jsonl.gz",
        HeaderRecord(
            schema_version=SCHEMA_VERSION,
            created_at=_NOW,
            pipeline_run_id="run-test",
            stage_name="ingest",
        ),
    )
    (tmp_path / "pipeline.yaml").write_text(
        f"""
version: "0.1"
name: speaker-segment-e2e
work_dir: {tmp_path}/work
num_cpu_workers: 2
ingest: {{ source: manifest, args: {{ path: {tmp_path}/in.jsonl.gz }} }}
stages:
  - {{ name: turns, op: speaker_segment }}
  - {{ name: clips, op: resample, args: {{ target_sr: {_SR} }} }}
  - {{ name: pack, op: pack_jsonl }}
""",
        encoding="utf-8",
    )
    spec = load_pipeline_spec(tmp_path / "pipeline.yaml", run_id="run-test")
    assert preflight_spec(spec).errors == []
    run_pipeline(spec)

    lines = (tmp_path / "work" / "02_pack" / "manifest.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert sorted((r["origin_id"], r["speaker"]) for r in rows) == [
        ("one", "A"),
        ("one", "A"),
        ("one", "B"),
        ("two", "B"),
        ("two", "C"),
    ]
    assert len({r["audio_filepath"] for r in rows}) == len(rows)
    for row in rows:
        audio, sr = sf.read(row["audio_filepath"], dtype="float32")
        assert (sr, row["offset"]) == (_SR, 0)
        assert len(audio) / sr == pytest.approx(row["duration"], abs=1e-3)
        first = int(row["start"] * _SR)
        track = recorded[row["origin_id"]][1][row["speaker"]]
        # Positions are exported in whole milliseconds, which is two samples here.
        assert any(
            np.array_equal(audio, track[first + shift : first + shift + len(audio)])
            for shift in (-2, -1, 0, 1, 2)
            if first + shift >= 0
        ), row
