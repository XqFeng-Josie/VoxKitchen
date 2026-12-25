"""Tests for the LibriSpeech ingest recipe."""

from __future__ import annotations

from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import get_recipe


def test_librispeech_recipe_is_registered() -> None:
    recipe = get_recipe("librispeech")
    assert recipe.name == "librispeech"


def test_librispeech_parses_mock_data(
    mock_librispeech: Path, tmp_path: Path, make_run_context
) -> None:
    recipe = get_recipe("librispeech")
    cutset = recipe.prepare(
        mock_librispeech, ["train-clean-100"], make_run_context("ingest", stage_index=0)
    )
    assert len(cutset) == 2
    ids = {c.id for c in cutset}
    assert "1089-134686-0001" in ids
    assert "1089-134686-0002" in ids
    texts = {c.supervisions[0].text for c in cutset}
    assert "HELLO WORLD" in texts
    assert "GOODBYE WORLD" in texts


def test_librispeech_cuts_have_speaker(
    mock_librispeech: Path, tmp_path: Path, make_run_context
) -> None:
    recipe = get_recipe("librispeech")
    cutset = recipe.prepare(
        mock_librispeech, ["train-clean-100"], make_run_context("ingest", stage_index=0)
    )
    for cut in cutset:
        assert cut.supervisions[0].speaker == "1089"
        assert cut.supervisions[0].language == "en"


def test_librispeech_subset_filter(
    mock_librispeech: Path, tmp_path: Path, make_run_context
) -> None:
    recipe = get_recipe("librispeech")
    with pytest.raises(FileNotFoundError):
        recipe.prepare(mock_librispeech, ["nonexistent"], make_run_context("ingest", stage_index=0))


def test_librispeech_discovery_takes_only_subsets(mock_librispeech: Path, make_run_context) -> None:
    """Other directories next to the subsets are not subsets."""
    (mock_librispeech / "original-mp3" / "mp3" / "1089").mkdir(parents=True)
    ctx = make_run_context("ingest", stage_index=0)
    cutset = get_recipe("librispeech").prepare(mock_librispeech, None, ctx)
    assert {c.custom["subset"] for c in cutset} == {"train-clean-100"}


def test_librispeech_wrong_root_raises(mock_librispeech: Path, make_run_context) -> None:
    """A root inside a subset must not silently give an empty CutSet."""
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises(FileNotFoundError, match="no subset found"):
        get_recipe("librispeech").prepare(
            mock_librispeech / "train-clean-100" / "1089" / "134686", None, ctx
        )


def test_librispeech_missing_audio_is_reported(
    mock_librispeech: Path, make_run_context, caplog
) -> None:
    chapter = mock_librispeech / "train-clean-100" / "1089" / "134686"
    (chapter / "1089-134686-0001.flac").unlink()
    ctx = make_run_context("ingest", stage_index=0)
    cutset = get_recipe("librispeech").prepare(mock_librispeech, None, ctx)
    assert [c.id for c in cutset] == ["1089-134686-0002"]
    assert "audio file missing: 1" in caplog.text
