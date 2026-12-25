"""Unit tests for FLEURS recipe."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import soundfile as sf

datasets = pytest.importorskip("datasets")

from voxkitchen.ingest.recipes import get_recipe  # noqa: E402

VALIDATION_IDS = {
    "fleurs-en_us-validation-1590-15158676295442294624",
    "fleurs-en_us-validation-1590-12952903060751652532",
}


def test_fleurs_recipe_is_registered() -> None:
    recipe = get_recipe("fleurs")
    assert recipe.name == "fleurs"


def test_fleurs_recipe_has_no_download_urls() -> None:
    """FLEURS uses custom download() via HuggingFace, not download_urls."""
    recipe = get_recipe("fleurs")
    assert recipe.download_urls == {}


def test_fleurs_ids_tell_the_speakers_of_a_sentence_apart(
    mock_fleurs: Path, make_run_context
) -> None:
    cutset = get_recipe("fleurs").prepare(
        mock_fleurs, ["en_us"], make_run_context("ingest", stage_index=0)
    )
    ids = [c.id for c in cutset]
    assert len(ids) == 3
    assert set(ids) == VALIDATION_IDS | {"fleurs-en_us-train-903-12006362228706452498"}


def test_fleurs_audio_becomes_files(mock_fleurs: Path, make_run_context) -> None:
    """The dataset stores the audio in Arrow files; a Recording needs a file of its own."""
    cutset = get_recipe("fleurs").prepare(
        mock_fleurs, None, make_run_context("ingest", stage_index=0)
    )
    for cut in cutset:
        name = cut.id.rsplit("-", 1)[1]
        path = mock_fleurs / "en_us" / "audio" / cut.custom["subset"] / f"{name}.wav"
        assert cut.recording.sources[0].source == str(path)
        # Each recording has the audio of its own row.
        original = mock_fleurs.parent / "source" / f"{name}.wav"
        assert path.read_bytes() == original.read_bytes()
        assert cut.duration == sf.info(str(path)).duration == 0.1


def test_fleurs_reads_a_directory_it_cannot_write_to(mock_fleurs: Path, make_run_context) -> None:
    """Once the audio files exist, a read-only copy of the data is enough."""
    recipe = get_recipe("fleurs")
    ctx = make_run_context("ingest", stage_index=0)
    before = [c.id for c in recipe.prepare(mock_fleurs, None, ctx)]
    directories = [p for p in mock_fleurs.rglob("*") if p.is_dir()]
    for directory in directories:
        directory.chmod(0o555)
    try:
        assert [c.id for c in recipe.prepare(mock_fleurs, None, ctx)] == before
    finally:
        for directory in directories:
            directory.chmod(0o755)


def test_fleurs_text_language_and_gender(mock_fleurs: Path, make_run_context) -> None:
    cutset = get_recipe("fleurs").prepare(
        mock_fleurs, None, make_run_context("ingest", stage_index=0)
    )
    by_id = {c.id: c for c in cutset}
    male = by_id["fleurs-en_us-validation-1590-15158676295442294624"]
    female = by_id["fleurs-en_us-validation-1590-12952903060751652532"]
    assert (male.supervisions[0].gender, female.supervisions[0].gender) == ("m", "f")
    assert male.supervisions[0].language == "en"
    assert male.supervisions[0].text == "the main local beer is number one"
    assert male.custom == {
        "subset": "validation",
        "fleurs_language": "en_us",
        "sentence_id": 1590,
        "raw_text": "The main local beer is 'Number One'.",
    }


def test_fleurs_all_configuration_names_the_language_of_each_row(
    mock_fleurs: Path, make_run_context
) -> None:
    (mock_fleurs / "en_us").rename(mock_fleurs / "all")
    cutset = get_recipe("fleurs").prepare(
        mock_fleurs, ["all"], make_run_context("ingest", stage_index=0)
    )
    assert {c.id for c in cutset} >= VALIDATION_IDS
    assert {c.supervisions[0].language for c in cutset} == {"en"}
    # File names are only known to be unique within a language.
    assert {Path(c.recording.sources[0].source).parent.name for c in cutset} == {"en_us"}


def test_fleurs_old_download_on_a_read_only_mount(mock_fleurs: Path, make_run_context) -> None:
    """Docker mounts are read-only, and old downloads have no audio files yet."""
    if os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    (mock_fleurs / "en_us").chmod(0o555)
    try:
        with pytest.raises(FileNotFoundError, match="cannot be written"):
            get_recipe("fleurs").prepare(
                mock_fleurs, None, make_run_context("ingest", stage_index=0)
            )
    finally:
        (mock_fleurs / "en_us").chmod(0o755)


def test_fleurs_missing_language_raises(mock_fleurs: Path, make_run_context) -> None:
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises(FileNotFoundError, match="subset 'fr_fr' not found"):
        get_recipe("fleurs").prepare(mock_fleurs, ["en_us", "fr_fr"], ctx)


def test_fleurs_download_stores_the_audio_files(
    mock_fleurs: Path, tmp_path: Path, monkeypatch, make_run_context
) -> None:
    published = datasets.load_from_disk(str(mock_fleurs / "en_us"))
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: published)
    root = tmp_path / "download"
    recipe = get_recipe("fleurs")
    recipe.download(root, ["en_us"])
    assert len(list((root / "en_us" / "audio").rglob("*.wav"))) == 3
    assert len(recipe.prepare(root, None, make_run_context("ingest", stage_index=0))) == 3


def test_fleurs_interrupted_download_is_not_complete(
    mock_fleurs: Path, tmp_path: Path, monkeypatch, make_run_context
) -> None:
    published = datasets.load_from_disk(str(mock_fleurs / "en_us"))
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: published)
    recipe = get_recipe("fleurs")

    def interrupted(row, directory):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt

    root = tmp_path / "download"
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(recipe, "_audio_file", interrupted)
        recipe.download(root, ["en_us"])
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises(FileNotFoundError, match="did not finish"):
        recipe.prepare(root, ["en_us"], ctx)

    recipe.download(root, ["en_us"])
    assert len(recipe.prepare(root, ["en_us"], ctx)) == 3
