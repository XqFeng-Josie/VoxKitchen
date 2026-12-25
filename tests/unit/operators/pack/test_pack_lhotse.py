"""Unit tests for pack_lhotse operator.

Only the last tests need the ``lhotse`` package; the others check the written JSON.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.pack.pack_lhotse import PackLhotseConfig, PackLhotseOperator
from voxkitchen.operators.registry import get_operator
from voxkitchen.pipeline.context import RunContext
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.recording import AudioSource, Recording
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import load_audio_for_cut, recording_from_file

SR = 16000
Pack = Callable[..., dict[str, list[dict[str, Any]]]]


def _recording(rec_id: str = "rec", seconds: float = 20.0, channels: int = 1) -> Recording:
    return Recording(
        id=rec_id,
        sources=[
            AudioSource(type="file", channels=list(range(channels)), source=f"work/{rec_id}.wav")
        ],
        sampling_rate=SR,
        num_samples=int(SR * seconds),
        duration=seconds,
        num_channels=channels,
    )


def _sup(sup_id: str, start: float, duration: float, **fields: Any) -> Supervision:
    return Supervision(id=sup_id, recording_id="rec", start=start, duration=duration, **fields)


def _cut(
    cut_id: str,
    start: float,
    duration: float,
    recording: Recording | None = None,
    **fields: Any,
) -> Cut:
    recording = recording or _recording()
    return Cut(
        id=cut_id,
        recording_id=recording.id,
        start=start,
        duration=duration,
        recording=recording,
        supervisions=fields.pop("supervisions", []),
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
        **fields,
    )


@pytest.fixture
def pack(tmp_path: Path, make_run_context: Callable[..., RunContext]) -> Pack:
    """Run the operator on some cuts and return the rows of each written manifest."""

    def _pack(*cuts: Cut) -> dict[str, list[dict[str, Any]]]:
        out = tmp_path / "lhotse"
        op = PackLhotseOperator(PackLhotseConfig(output_dir=str(out)), ctx=make_run_context())
        assert [c.id for c in op.process(CutSet(cuts))] == [c.id for c in cuts]
        rows = {}
        for name in ("cuts", "recordings", "supervisions"):
            with gzip.open(out / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
                rows[name] = [json.loads(line) for line in f]
        return rows

    return _pack


def test_registered_and_runs_once_over_the_whole_set() -> None:
    assert get_operator("pack_lhotse") is PackLhotseOperator
    assert PackLhotseOperator.parallelizable is False
    assert PackLhotseOperator.required_extras == []


def test_default_output_goes_to_the_stage_directory(
    make_run_context: Callable[..., RunContext],
) -> None:
    ctx = make_run_context()
    PackLhotseOperator(PackLhotseConfig(), ctx=ctx).process(CutSet([_cut("c", 0.0, 1.0)]))
    assert (ctx.stage_dir / "lhotse_output" / "cuts.jsonl.gz").is_file()


def test_cut_row_matches_lhotse_format(pack: Pack) -> None:
    sup = _sup("s", 4.5, 1.0, text="你好", speaker="spk1", language="zh", gender="f")
    rows = pack(_cut("c", 4.0, 2.0, supervisions=[sup]))
    recording = {
        "id": "rec",
        "sources": [{"type": "file", "channels": [0], "source": "work/rec.wav"}],
        "sampling_rate": SR,
        "num_samples": 20 * SR,
        "duration": 20.0,
    }
    supervision = {
        "id": "s",
        "recording_id": "rec",
        "start": 0.5,
        "duration": 1.0,
        "channel": 0,
        "text": "你好",
        "speaker": "spk1",
        "language": "zh",
        "gender": "f",
    }
    assert rows["cuts"] == [
        {
            "id": "c",
            "start": 4.0,
            "duration": 2.0,
            "channel": 0,
            "supervisions": [supervision],
            "recording": recording,
            "type": "MonoCut",
        }
    ]
    assert rows["recordings"] == [recording]
    # The same supervision, but counted from the start of the recording.
    assert rows["supervisions"] == [{**supervision, "start": 4.5}]


def test_word_alignment_counts_from_the_recording(pack: Pack) -> None:
    words = [{"text": "hello", "start": 0.1, "end": 0.4}, {"text": "world", "start": 0.5, "end": 9}]
    cut = _cut(
        "c",
        4.0,
        2.0,
        supervisions=[_sup("s", 4.0, 2.0, text="Hello, world!")],
        custom={"word_alignments": words, "forced_align_model": "m"},
    )
    rows = pack(cut)
    want = {"word": [["hello", 4.1, 0.3, None], ["world", 4.5, 1.5, None]]}
    assert rows["cuts"][0]["supervisions"][0]["alignment"] == want
    assert rows["supervisions"][0]["alignment"] == want
    # Moved, not duplicated: a copy in custom would go stale once Lhotse trims the cut.
    assert rows["cuts"][0]["custom"] == {"forced_align_model": "m"}
    assert "word_alignments" in cut.custom


def test_word_alignment_goes_to_the_transcript_it_spells(pack: Pack) -> None:
    sups = [_sup("lang", 0, 1, language="en"), _sup("a", 0, 1, text="held"), _sup("b", 0, 1)]
    sups.append(_sup("c", 0, 1, text="hello"))
    words = [{"text": "hel", "start": 0.0, "end": 0.4}, {"text": "lo", "start": 0.4, "end": 0.9}]
    rows = pack(_cut("c", 0.0, 1.0, supervisions=sups, custom={"word_alignments": words}))
    assert [s["id"] for s in rows["supervisions"] if "alignment" in s] == ["c"]


def test_word_alignment_without_a_transcript_stays_custom(pack: Pack) -> None:
    custom = {"word_alignments": [{"text": "hi", "start": 0.0, "end": 0.4}]}
    assert pack(_cut("c", 0.0, 1.0, custom=custom))["cuts"][0]["custom"] == custom


def test_metrics_and_custom_survive(pack: Pack) -> None:
    sup = _sup("s", 0.0, 1.0, custom={"emotion": "happy"}, age_range="20-30")
    rows = pack(
        _cut(
            "c",
            0.0,
            1.0,
            metrics={"snr": 21.123456, "score": 1.0},
            custom={"origin_start": 3.0, "score": "mine"},
            supervisions=[sup],
        )
    )
    cut = rows["cuts"][0]
    assert cut["custom"] == {
        "snr": 21.123456,
        "origin_start": 3.0,
        "score": "mine",
        "metric_score": 1.0,
    }
    assert cut["supervisions"][0]["custom"] == {"emotion": "happy", "age_range": "20-30"}


def test_supervisions_are_clipped_to_the_cut(pack: Pack) -> None:
    rows = pack(_cut("c", 4.0, 2.0, supervisions=[_sup("s", 5.5, 3.0, text="late")]))
    assert rows["cuts"][0]["supervisions"][0]["start"] == 1.5
    assert rows["cuts"][0]["supervisions"][0]["duration"] == 0.5


def test_supervision_with_unusable_times_covers_the_cut(
    pack: Pack, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        rows = pack(
            _cut("tts", 0.0, 2.0, supervisions=[_sup("text", 0.0, 0.0, text="synthesised")]),
            _cut("stale", 0.0, 2.0, supervisions=[_sup("old", 15.0, 1.0, text="moved")]),
        )
    for cut in rows["cuts"]:
        assert (cut["supervisions"][0]["start"], cut["supervisions"][0]["duration"]) == (0.0, 2.0)
    # Text without a duration is how TTS input looks, not a mistake.
    assert "1 supervision(s)" in caplog.text
    assert "e.g. old" in caplog.text


def test_recordings_are_written_once_and_ids_stay_unique(pack: Pack) -> None:
    shared = _recording("shared")
    # Segments written to their own files keep the id of the file they came from.
    first, second = _recording("clip"), _recording("clip")
    second.sources[0].source = "work/other.wav"
    sup = _sup("s", 0.0, 1.0, text="hi")
    rows = pack(
        _cut("a", 0.0, 1.0, shared),
        _cut("b", 1.0, 1.0, shared),
        _cut("c", 0.0, 1.0, first, supervisions=[sup]),
        _cut("d", 0.0, 1.0, second, supervisions=[sup]),
    )
    paths = {r["id"]: r["sources"][0]["source"] for r in rows["recordings"]}
    assert paths == {
        "shared": "work/shared.wav",
        "clip": "work/clip.wav",
        "clip-1": "work/other.wav",
    }
    assert [s["id"] for s in rows["supervisions"]] == ["s", "s-1"]
    assert [s["recording_id"] for s in rows["supervisions"]] == ["clip", "clip-1"]
    assert rows["cuts"][3]["recording"]["id"] == "clip-1"


def test_multi_channel_recording_becomes_a_multi_cut(pack: Pack) -> None:
    stereo = _recording("stereo", channels=2)
    sups = [_sup("both", 0.0, 1.0), _sup("right", 0.0, 1.0, channel=1)]
    rows = pack(
        _cut("all", 0.0, 1.0, stereo, supervisions=sups),
        _cut("one", 0.0, 1.0, stereo, channel=1, supervisions=sups[:1]),
    )
    assert [(c["type"], c["channel"]) for c in rows["cuts"]] == [
        ("MultiCut", [0, 1]),
        ("MonoCut", 1),
    ]
    assert [s["channel"] for s in rows["supervisions"]] == [[0, 1], 1, 1]


def test_cut_without_audio_is_left_out(pack: Pack, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        rows = pack(_cut("empty", 1.0, 0.0), _cut("past-end", 21.0, 1.0), _cut("ok", 0.0, 1.0))
    assert [c["id"] for c in rows["cuts"]] == ["ok"]
    assert "left out 2 cut(s)" in caplog.text


def test_cut_without_recording_is_an_error(pack: Pack) -> None:
    with pytest.raises(ValueError, match="'c' has no embedded recording"):
        pack(_cut("c", 0.0, 1.0).model_copy(update={"recording": None}))


@pytest.fixture
def awkward_cuts(tmp_path: Path) -> list[Cut]:
    """Segments whose times fall between samples or reach the end of the file."""
    rng = np.random.default_rng(0)
    cuts = []
    for sr, channels in ((16000, 1), (22050, 1), (44100, 2)):
        audio = rng.uniform(-1, 1, (sr * 3 + 7, channels)).astype(np.float32)
        path = tmp_path / f"noise{sr}.wav"
        sf.write(path, audio, sr, subtype="FLOAT")
        rec = recording_from_file(path)
        spans = [(0.0, rec.duration), (0.57, 1.13), (1 / 3, 2 / 3), (2.5, 9.0), (2.9999, 0.00049)]
        spans += [(float(s), float(d)) for s, d in rng.uniform(0, 1.4, (40, 2))]
        cuts += [_cut(f"{sr}-{i}", s, d, rec) for i, (s, d) in enumerate(spans)]
    return cuts


def test_times_select_the_samples_voxkitchen_reads(pack: Pack, awkward_cuts: list[Cut]) -> None:
    for cut, row in zip(awkward_cuts, pack(*awkward_cuts)["cuts"], strict=True):
        want, sr = load_audio_for_cut(cut)
        # Lhotse converts both times to the nearest number of samples.
        first, count = round(row["start"] * sr), round(row["duration"] * sr)
        path = row["recording"]["sources"][0]["source"]
        got = sf.read(path, start=first, frames=count, dtype="float32")[0]
        np.testing.assert_array_equal(got, want)
        assert row["start"] * sr == pytest.approx(first, abs=1e-6)
        assert row["duration"] * sr == pytest.approx(len(want), abs=1e-6)


def test_lhotse_loads_the_same_audio(pack: Pack, awkward_cuts: list[Cut], tmp_path: Path) -> None:
    lhotse = pytest.importorskip("lhotse")
    pack(*awkward_cuts)
    loaded = list(lhotse.load_manifest_lazy(tmp_path / "lhotse" / "cuts.jsonl.gz"))
    for cut, got in zip(awkward_cuts, loaded, strict=True):
        lhotse.validate(got, read_data=True)
        want, _ = load_audio_for_cut(cut)
        np.testing.assert_array_equal(got.load_audio(), np.atleast_2d(want.T))


def test_lhotse_reads_and_rewrites_the_manifests(pack: Pack, tmp_path: Path) -> None:
    lhotse = pytest.importorskip("lhotse")
    path = tmp_path / "rec.wav"
    # Each sample encodes its position, so a loaded word shows where it came from.
    ramp = np.arange(10 * SR, dtype=np.float32) / (10 * SR)
    sf.write(path, ramp, SR, subtype="FLOAT")
    cut = _cut(
        "c",
        4.0,
        3.0,
        recording_from_file(path),
        supervisions=[_sup("s", 4.5, 2.0, text="hi there", speaker="spk", language="en")],
        metrics={"snr": 20.5},
        custom={
            "word_alignments": [
                {"text": "hi", "start": 0.5, "end": 1.0},
                {"text": "there", "start": 1.5, "end": 2.5},
            ]
        },
    )
    rows = pack(cut)
    out = tmp_path / "lhotse"

    cuts = lhotse.load_manifest(out / "cuts.jsonl.gz")
    (loaded,) = cuts
    assert loaded.snr == 20.5
    # Lhotse itself writes back what we wrote, so no field was misread or dropped.
    # It adds channel_ids, which it derives from the sources.
    rewritten = json.loads(json.dumps(loaded.to_dict()))
    assert rewritten["recording"].pop("channel_ids") == [0]
    assert rewritten == rows["cuts"][0]

    words = [w.load_audio()[0] for w in loaded.trim_to_alignments("word")]
    np.testing.assert_array_equal(words[0], ramp[int(4.5 * SR) : 5 * SR])
    np.testing.assert_array_equal(words[1], ramp[int(5.5 * SR) : int(6.5 * SR)])

    recordings = lhotse.load_manifest(out / "recordings.jsonl.gz")
    supervisions = lhotse.load_manifest(out / "supervisions.jsonl.gz")
    lhotse.qa.validate_recordings_and_supervisions(recordings, supervisions, read_data=True)
    pair = lhotse.CutSet.from_manifests(recordings=recordings, supervisions=supervisions)
    (utterance,) = pair.trim_to_supervisions()
    assert utterance.supervisions[0].text == "hi there"
    np.testing.assert_array_equal(utterance.load_audio()[0], ramp[int(4.5 * SR) : int(6.5 * SR)])


def test_word_alignment_is_split_over_the_asr_segments(pack: Pack) -> None:
    """forced_align joins the segments, so its words span several supervisions."""
    words = [
        {"text": w, "start": i / 10, "end": (i + 1) / 10}
        for i, w in enumerate(["Hello", "there", "general", "Kenobi"])
    ]
    sups = [
        _sup("asr_0", 0.0, 0.2, text="Hello there."),
        _sup("asr_1", 0.2, 0.2, text="General Kenobi!"),
    ]
    rows = pack(_cut("c", 0.0, 1.0, supervisions=sups, custom={"word_alignments": words}))
    spoken = [
        [item[0] for item in sup["alignment"]["word"]] for sup in rows["cuts"][0]["supervisions"]
    ]
    assert spoken == [["Hello", "there"], ["general", "Kenobi"]]
