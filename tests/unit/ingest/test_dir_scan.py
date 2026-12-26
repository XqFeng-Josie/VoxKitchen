"""Unit tests for voxkitchen.ingest.dir_scan.DirScanIngestSource."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.ingest.dir_scan import DirScanConfig, DirScanIngestSource, assign_unique_ids
from voxkitchen.operators.pack.pack_finetune import PackFinetuneConfig, PackFinetuneOperator
from voxkitchen.schema.cutset import CutSet


def test_dir_scan_finds_all_audio_files(audio_dir: Path, tmp_path: Path, make_run_context) -> None:
    ingest = DirScanIngestSource(
        DirScanConfig(root=str(audio_dir), recursive=True),
        ctx=make_run_context("ingest", stage_index=0),
    )
    cuts = ingest.run()
    assert len(cuts) == 3


def test_dir_scan_creates_cuts_with_embedded_recordings(
    audio_dir: Path, tmp_path: Path, make_run_context
) -> None:
    ingest = DirScanIngestSource(
        DirScanConfig(root=str(audio_dir), recursive=True),
        ctx=make_run_context("ingest", stage_index=0),
    )
    cuts = ingest.run()
    for cut in cuts:
        assert cut.recording is not None
        assert cut.recording.sampling_rate > 0
        assert cut.recording.sources[0].type == "file"
        assert Path(cut.recording.sources[0].source).exists()
        assert cut.duration > 0
        assert cut.recording_id == cut.recording.id


def test_dir_scan_non_recursive(audio_dir: Path, tmp_path: Path, make_run_context) -> None:
    ingest = DirScanIngestSource(
        DirScanConfig(root=str(audio_dir), recursive=False),
        ctx=make_run_context("ingest", stage_index=0),
    )
    cuts = ingest.run()
    assert len(cuts) == 2


def test_dir_scan_rejects_nonexistent_directory(tmp_path: Path, make_run_context) -> None:
    ingest = DirScanIngestSource(
        DirScanConfig(root=str(tmp_path / "nope")),
        ctx=make_run_context("ingest", stage_index=0),
    )
    with pytest.raises(FileNotFoundError):
        ingest.run()


def test_dir_scan_empty_directory(tmp_path: Path, make_run_context) -> None:
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    ingest = DirScanIngestSource(
        DirScanConfig(root=str(empty)),
        ctx=make_run_context("ingest", stage_index=0),
    )
    cuts = ingest.run()
    assert len(cuts) == 0


def _scan(root: Path, make_run_context, **config) -> list:
    source = DirScanIngestSource(
        DirScanConfig(root=str(root), **config), ctx=make_run_context("ingest", stage_index=0)
    )
    return list(source.run())


def test_dir_scan_gives_same_named_files_distinct_ids(
    tmp_path: Path, mono_wav_16k: Path, make_run_context
) -> None:
    """Regression: spk1/001.wav and spk2/001.wav shared the id `001`, so stages
    writing `{id}.wav` overwrote one speaker with the other."""
    root = tmp_path / "corpus"
    for rel in ("spk1/001.wav", "spk2/001.wav", "spk2/only.wav"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(mono_wav_16k, root / rel)

    assert [c.id for c in _scan(root, make_run_context)] == ["spk1-001", "spk2-001", "only"]


def test_assign_unique_ids_never_collides() -> None:
    root = Path("/r")
    files = [root / p for p in ("a/b.wav", "a/b.flac", "a-b.wav", "c/b.wav", "a/b.mp3")]
    ids = assign_unique_ids(files, root)
    assert len(set(ids.values())) == len(files)
    assert ids[root / "a-b.wav"] == "a-b"


def test_dir_scan_pairs_reference_text_by_name(
    tmp_path: Path, mono_wav_16k: Path, make_run_context
) -> None:
    """Regression: every file in a folder got the alphabetically first transcript."""
    root = tmp_path / "corpus"
    root.mkdir()
    for name in ("a", "b", "c"):
        shutil.copy(mono_wav_16k, root / f"{name}.wav")
    (root / "a.txt").write_text("text a")
    (root / "b.ref.txt").write_text("text b")

    refs = {
        c.id: c.custom.get("reference_text")
        for c in _scan(root, make_run_context, reference_text_glob="*.txt")
    }
    assert refs == {"a": "text a", "b": "text b", "c": None}


def test_dir_scan_skips_unreadable_files(
    tmp_path: Path, mono_wav_16k: Path, make_run_context
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    shutil.copy(mono_wav_16k, root / "ok.wav")
    (root / "broken.wav").write_bytes(b"not audio")
    assert [c.id for c in _scan(root, make_run_context)] == ["ok"]

    (root / "ok.wav").unlink()
    with pytest.raises(ValueError, match="could be read"):
        _scan(root, make_run_context)


def test_pair_reference_texts(tmp_path: Path) -> None:
    from voxkitchen.ingest.dir_scan import pair_reference_texts

    audio = [tmp_path / n for n in ("utt1.wav", "utt1.far.wav", "utt2.wav", "utt3.wav")]
    # utt1.wav has no reference of its own: utt1.far.txt belongs to utt1.far.wav.
    for name in ("utt1.far.txt", "utt2.ref.txt", "utt2.txt", "other.txt"):
        (tmp_path / name).touch()
    pairs = {a.name: t.name for a, t in pair_reference_texts(audio, "*.txt").items()}
    assert pairs == {"utt1.far.wav": "utt1.far.txt", "utt2.wav": "utt2.txt"}


def test_transcript_glob_makes_text_files_supervisions(
    tmp_path: Path, mono_wav_16k: Path, make_run_context, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    for name in ("a", "b", "c"):
        shutil.copy(mono_wav_16k, root / f"{name}.wav")
    (root / "a.txt").write_text("\ufeffhello\n", encoding="utf-8")
    (root / "b.txt").write_text(" \n")

    cuts = _scan(root, make_run_context, transcript_glob="*.txt")
    assert [(c.id, [(s.text, s.start, s.duration) for s in c.supervisions]) for c in cuts] == [
        ("a", [("hello", 0.0, 1.0)]),
        ("b", []),
        ("c", []),
    ]
    assert "2 of 3 recording(s) have no text" in caplog.text


def _subtitle(*cues: tuple[str, str, str]) -> str:
    return "".join(f"{i}\n00:00:{a} --> 00:00:{b}\n{t}\n\n" for i, (a, b, t) in enumerate(cues, 1))


def test_transcript_glob_makes_a_cut_per_cue(
    tmp_path: Path, make_run_context, caplog: pytest.LogCaptureFixture
) -> None:
    """The exported audio must be the part of the recording in which the cue is spoken."""
    root = tmp_path / "corpus"
    root.mkdir()
    ramp = np.arange(4 * 8000, dtype=np.int16)  # every sample tells where it comes from
    sf.write(root / "talk.wav", ramp, 8000)
    (root / "talk.en.SRT").write_text(
        _subtitle(
            ("01,000", "02,500", "one"),
            ("02,500", "03,000", "<i></i>"),
            ("03,000", "09,000", "two"),  # ends after the recording
            ("05,000", "06,000", "credits"),
            ("02,000", "01,000", "backwards"),
        )
    )

    cuts = _scan(root, make_run_context, transcript_glob="*.SRT")
    assert [(c.id, c.start, c.duration) for c in cuts] == [
        ("talk__cue0001", 1.0, 1.5),
        ("talk__cue0003", 3.0, 1.0),
    ]
    assert "dropped 2 cue(s)" in caplog.text
    assert "have no text" not in caplog.text

    export = PackFinetuneOperator(
        PackFinetuneConfig(target="voxcpm"), make_run_context("export", stage_index=1)
    )
    export.process(CutSet(cuts))
    rows = [
        json.loads(line) for line in next(tmp_path.rglob("train.jsonl")).read_text().splitlines()
    ]
    first_samples = [sf.read(row["audio"], dtype="int16")[0][0] for row in rows]
    assert [row["text"] for row in rows] == ["one", "two"]
    assert first_samples == [8000, 24000]


def test_cue_cut_ids_are_unique_and_sort_by_time(
    tmp_path: Path, mono_wav_16k: Path, make_run_context
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    # Clips of an earlier export next to their source.
    for name in ("a", "a__cue0002"):
        shutil.copy(mono_wav_16k, root / f"{name}.wav")
    (root / "a.srt").write_text(_subtitle(*[("00,000", "00,500", "x")] * 3))
    ids = [c.id for c in _scan(root, make_run_context, transcript_glob="*.srt")]
    assert len(set(ids)) == 4

    (root / "a.srt").write_text(_subtitle(*[("00,000", "00,500", "x")] * 10001))
    ids = [c.id for c in _scan(root, make_run_context, transcript_glob="*.srt")][:-1]
    assert ids == sorted(ids)


def test_reference_of_the_recording_is_not_that_of_a_cue(
    tmp_path: Path, mono_wav_16k: Path, make_run_context
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    shutil.copy(mono_wav_16k, root / "a.wav")
    (root / "a.txt").write_text("one two")
    (root / "a.srt").write_text(_subtitle(("00,000", "00,500", "one"), ("00,500", "01,000", "two")))
    globs = {"transcript_glob": "*.srt", "reference_text_glob": "*.txt"}
    cuts = _scan(root, make_run_context, **globs)
    assert [c.custom for c in cuts] == [{}, {}]


def test_subtitles_without_a_usable_cue_keep_the_recording(
    tmp_path: Path, mono_wav_16k: Path, make_run_context, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    shutil.copy(mono_wav_16k, root / "a.wav")
    (root / "a.vtt").write_text("WEBVTT\n\n00:10.000 --> 00:11.000\nlate\n")
    cuts = _scan(root, make_run_context, transcript_glob="*.vtt")
    assert [(c.id, c.duration, c.supervisions) for c in cuts] == [("a", 1.0, [])]
    assert "1 of 1 recording(s) have no text" in caplog.text
