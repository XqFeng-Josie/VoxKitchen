"""Tests for the Recipe base class behaviour shared across recipes."""

from __future__ import annotations

import io
import logging
import shutil
import tarfile
from pathlib import Path

import pytest
from voxkitchen.ingest.recipes.base import Recipe
from voxkitchen.schema.cutset import CutSet


class _DummyRecipe(Recipe):
    """Minimal Recipe stub that exercises the download() path without I/O."""

    name = "dummy"
    download_urls = {
        "small": ["https://example.invalid/small.tar.gz"],
        "big": ["https://example.invalid/big.tar.gz"],
    }
    download_sizes = {
        "small": 500 * 1024 * 1024,  # 500 MB
        "big": 5 * 1024**3,  # 5 GB
    }

    def prepare(self, root, subsets, ctx):
        return CutSet([])


def test_download_announces_total_size_when_known(tmp_path: Path, monkeypatch, caplog) -> None:
    """`Recipe.download()` must log the total compressed size *before* any fetch.

    The whole point of `download_sizes` is letting users see "you're about
    to fetch N GB" before the network starts moving. We assert that log
    line appears with the correctly formatted total.
    """
    calls: list[str] = []

    def fake_download_file(url, dest, *, desc=""):  # type: ignore[no-untyped-def]
        calls.append(url)
        # Create an empty placeholder so extract_tar isn't tempted; we
        # also stub extract_tar below so this never gets opened.
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).touch()
        return dest

    def fake_extract_tar(archive, dest):  # type: ignore[no-untyped-def]
        pass

    import voxkitchen.utils.download as dl

    monkeypatch.setattr(dl, "download_file", fake_download_file)
    monkeypatch.setattr(dl, "extract_tar", fake_extract_tar)

    recipe = _DummyRecipe()
    with caplog.at_level(logging.INFO, logger="voxkitchen.ingest.recipes.base"):
        recipe.download(tmp_path, ["small", "big"])

    log = "\n".join(r.getMessage() for r in caplog.records)
    # 500 MB + 5 GB = 5.49 GB total; format_bytes rounds GB to 1 decimal.
    assert "5.5 GB" in log
    assert "dummy" in log
    assert "small" in log and "big" in log

    # Both URLs were fetched (recipe didn't short-circuit).
    assert len(calls) == 2


def test_download_skips_total_announcement_when_sizes_missing(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """No statically-known sizes → no misleading "0 B" total in the log.

    Some future recipe may have download_urls but leave download_sizes
    empty (e.g. while size data is being collected). The base class must
    not advertise a fabricated size in that case.
    """

    class _NoSize(_DummyRecipe):
        download_sizes: dict[str, int] = {}

    def fake_download_file(url, dest, *, desc=""):  # type: ignore[no-untyped-def]
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).touch()
        return dest

    def fake_extract_tar(archive, dest):  # type: ignore[no-untyped-def]
        pass

    import voxkitchen.utils.download as dl

    monkeypatch.setattr(dl, "download_file", fake_download_file)
    monkeypatch.setattr(dl, "extract_tar", fake_extract_tar)

    with caplog.at_level(logging.INFO, logger="voxkitchen.ingest.recipes.base"):
        _NoSize().download(tmp_path, ["small"])

    log = "\n".join(r.getMessage() for r in caplog.records)
    assert "about to download" not in log


class _TarRecipe(_DummyRecipe):
    download_urls = {"small": ["https://example.invalid/small.tar.gz"]}
    download_sizes: dict[str, int] = {}


def _tar_gz(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


@pytest.fixture
def remote(tmp_path: Path, monkeypatch) -> Path:
    """Serve small.tar.gz from a local file; existing files count as downloaded."""
    import voxkitchen.utils.download as dl

    archive = tmp_path / "remote" / "small.tar.gz"
    _tar_gz(archive, {"corpus/a.txt": b"a", "corpus/b.txt": b"b"})

    def fake_urlretrieve(url, filename, reporthook=None):  # type: ignore[no-untyped-def]
        shutil.copy(archive, filename)

    monkeypatch.setattr(dl, "urlretrieve", fake_urlretrieve)
    return archive


def test_truncated_archive_is_not_a_finished_download(remote: Path, tmp_path: Path) -> None:
    """E.g. from an interrupted wget. The user may want to resume it, so keep the file."""

    class _Sized(_TarRecipe):
        download_sizes = {"small": remote.stat().st_size}

    root = tmp_path / "root"
    root.mkdir()
    archive = root / "small.tar.gz"
    archive.write_bytes(remote.read_bytes()[:50])
    with pytest.raises(OSError, match="incomplete: it has 50 of"):
        _Sized().download(root, None)
    assert archive.stat().st_size == 50

    archive.write_bytes(b"")  # nothing to resume: download_file() replaces it
    _Sized().download(root, None)
    assert (root / "corpus" / "b.txt").read_text() == "b"


def test_interrupted_unpacking_is_not_a_complete_corpus(
    remote: Path, tmp_path: Path, monkeypatch
) -> None:
    """Half an archive looks like a small corpus, so prepare() has to refuse it."""
    import voxkitchen.utils.download as dl

    recipe = _TarRecipe()
    root = tmp_path / "root"

    def interrupted(archive, dest):  # type: ignore[no-untyped-def]
        (dest / "corpus").mkdir()
        (dest / "corpus" / "a.txt").write_text("a")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(dl, "extract_tar", interrupted)
        recipe.download(root, None)

    for given in (root, root / "corpus"):
        with pytest.raises(FileNotFoundError, match=r"'small' into .* did not finish"):
            recipe._corpus_dir(given, "corpus")
    # An archive that is not wanted does not matter.
    assert recipe._corpus_dir(root, "corpus", subsets=["big"]) == root / "corpus"

    recipe.download(root, None)
    assert recipe._corpus_dir(root, "corpus") == root / "corpus"


def test_download_cannot_write_outside_root(remote: Path, tmp_path: Path) -> None:
    _tar_gz(remote, {"../escaped.txt": b"oops"})
    with pytest.raises(tarfile.OutsideDestinationError):
        _TarRecipe().download(tmp_path / "root", None)
    assert not (tmp_path / "escaped.txt").exists()


def test_download_checks_all_subset_names_first(remote: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown subset 'typo'"):
        _TarRecipe().download(tmp_path / "root", ["small", "typo"])
    assert not (tmp_path / "root").exists()
