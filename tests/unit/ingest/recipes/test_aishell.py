"""Tests for the AISHELL-1 ingest recipe."""

from __future__ import annotations

import io
import shutil
import tarfile
from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import get_recipe


def test_aishell_recipe_is_registered() -> None:
    recipe = get_recipe("aishell")
    assert recipe.name == "aishell"


def test_aishell_parses_mock_data(mock_aishell: Path, make_run_context) -> None:
    recipe = get_recipe("aishell")
    cutset = recipe.prepare(mock_aishell, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    assert sorted(by_id) == ["BAC009S0002W0122", "BAC009S0002W0123", "BAC009S0724W0121"]
    assert by_id["BAC009S0724W0121"].custom["subset"] == "dev"
    assert by_id["BAC009S0724W0121"].supervisions[0].speaker == "S0724"


def test_aishell_transcript_joined(mock_aishell: Path, make_run_context) -> None:
    recipe = get_recipe("aishell")
    cutset = recipe.prepare(mock_aishell, ["train"], make_run_context("ingest", stage_index=0))
    texts = {c.supervisions[0].text for c in cutset}
    # The words of the transcript are joined without spaces.
    assert texts == {"而对楼市成交", "也成为地方政府"}


def _tar_gz(path: Path, directory: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        tar.add(directory, arcname=directory.name)


@pytest.fixture
def aishell_archives(mock_aishell: Path, tmp_path: Path) -> dict[str, Path]:
    """Repack the fixture like the published archives: one more tar.gz per speaker."""
    corpus = mock_aishell / "data_aishell"
    for speaker_dir in sorted(corpus.glob("wav/*/*")):
        speaker_tar = corpus / "wav" / f"{speaker_dir.name}.tar.gz"
        with tarfile.open(speaker_tar, "w:gz") as tar:
            tar.add(speaker_dir, arcname=f"{speaker_dir.parent.name}/{speaker_dir.name}")
    for subset in ("train", "dev"):
        shutil.rmtree(corpus / "wav" / subset)
    resource = tmp_path / "resource_aishell"
    resource.mkdir()
    (resource / "speaker.info").write_text("0002 M\n")
    archives = {}
    for directory in (corpus, resource):
        archives[f"{directory.name}.tgz"] = tmp_path / "remote" / f"{directory.name}.tgz"
        _tar_gz(archives[f"{directory.name}.tgz"], directory)
        shutil.rmtree(directory)
    return archives


def _serve(monkeypatch, archives: dict[str, Path]) -> None:
    import voxkitchen.utils.download as dl

    def fake_download_file(url, dest, *, desc=""):  # type: ignore[no-untyped-def]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(archives[dest.name], dest)
        return dest

    monkeypatch.setattr(dl, "download_file", fake_download_file)


def test_aishell_download_unpacks_the_speaker_archives(
    aishell_archives: dict[str, Path], tmp_path: Path, monkeypatch, make_run_context
) -> None:
    """The audio is in wav/S0002.tar.gz etc. inside data_aishell.tgz."""
    _serve(monkeypatch, aishell_archives)
    root = tmp_path / "root"
    recipe = get_recipe("aishell")
    recipe.download(root, None)

    cutset = recipe.prepare(root, None, make_run_context("ingest", stage_index=0))
    assert len(cutset) == 3
    assert not list(root.rglob("S*.tar.gz"))  # 15 GB that data_aishell.tgz still has


def test_aishell_resource_download_leaves_speaker_archives_alone(
    aishell_archives: dict[str, Path], tmp_path: Path, monkeypatch
) -> None:
    """They may be the only copy of the audio if the corpus was unpacked by hand."""
    _serve(monkeypatch, aishell_archives)
    root = tmp_path / "root"
    with tarfile.open(aishell_archives["data_aishell.tgz"]) as tar:
        tar.extractall(root, filter="data")
    get_recipe("aishell").download(root, ["resource_aishell"])
    assert len(list(root.rglob("S*.tar.gz"))) == 2


def test_aishell_speaker_archive_cannot_write_outside_root(
    aishell_archives: dict[str, Path], tmp_path: Path, monkeypatch
) -> None:
    corpus = tmp_path / "evil" / "data_aishell"
    (corpus / "wav").mkdir(parents=True)
    with tarfile.open(corpus / "wav" / "S0002.tar.gz", "w:gz") as tar:
        info = tarfile.TarInfo("../../../escaped.txt")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"oops"))
    _tar_gz(aishell_archives["data_aishell.tgz"], corpus)
    _serve(monkeypatch, aishell_archives)

    with pytest.raises(tarfile.OutsideDestinationError):
        get_recipe("aishell").download(tmp_path / "root", None)
    assert not list(tmp_path.rglob("escaped.txt"))


def test_aishell_unextracted_speaker_archives_are_an_error(
    aishell_archives: dict[str, Path], tmp_path: Path, make_run_context
) -> None:
    """Unpacking only the outer archive by hand is easy to do, and leaves no audio."""
    with tarfile.open(aishell_archives["data_aishell.tgz"]) as tar:
        tar.extractall(tmp_path / "root", filter="data")
    with pytest.raises(FileNotFoundError, match=r"2 speaker archive.*S0002\.tar\.gz"):
        get_recipe("aishell").prepare(
            tmp_path / "root", None, make_run_context("ingest", stage_index=0)
        )


def test_aishell_kept_speaker_archives_are_fine(mock_aishell: Path, make_run_context) -> None:
    """Archives left next to their extracted content do not get in the way."""
    for speaker in ("S0002", "S0724"):
        (mock_aishell / "data_aishell" / "wav" / f"{speaker}.tar.gz").touch()
    cutset = get_recipe("aishell").prepare(
        mock_aishell, None, make_run_context("ingest", stage_index=0)
    )
    assert len(cutset) == 3


def test_aishell_audio_without_transcript_is_reported(
    mock_aishell: Path, make_run_context, caplog
) -> None:
    speaker_dir = mock_aishell / "data_aishell" / "wav" / "train" / "S0002"
    shutil.copy(speaker_dir / "BAC009S0002W0122.wav", speaker_dir / "BAC009S0002W0999.wav")
    cutset = get_recipe("aishell").prepare(
        mock_aishell, ["train"], make_run_context("ingest", stage_index=0)
    )
    assert len(cutset) == 2
    assert "no transcript: 1" in caplog.text
