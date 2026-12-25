"""Unit tests for voxkitchen.ingest.dir_scan.DirScanIngestSource."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from voxkitchen.ingest.dir_scan import DirScanConfig, DirScanIngestSource, assign_unique_ids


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
