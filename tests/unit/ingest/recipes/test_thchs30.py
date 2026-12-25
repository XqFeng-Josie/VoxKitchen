"""Tests for the THCHS-30 ingest recipe."""

from __future__ import annotations

from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import get_recipe


def test_thchs30_recipe_is_registered() -> None:
    recipe = get_recipe("thchs30")
    assert recipe.name == "thchs30"


def test_thchs30_parses_mock_data(mock_thchs30: Path, make_run_context) -> None:
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, None, make_run_context("ingest", stage_index=0))
    ids = sorted(c.id for c in cutset)
    assert ids == ["A11_0", "A11_1", "B22_250", "D22_750"]


def test_thchs30_transcript_is_read_from_the_data_directory(
    mock_thchs30: Path, make_run_context
) -> None:
    """``train/A11_0.wav.trn`` holds the path ``../data/A11_0.wav.trn``, not the text."""
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    assert {i: c.supervisions[0].text for i, c in by_id.items()} == {
        "A11_0": "绿 是 阳春 烟 景",
        "A11_1": "再 见",
        "B22_250": "你好 世界",
        "D22_750": "早上 好",
    }
    assert by_id["B22_250"].custom == {
        "subset": "dev",
        "pinyin": "ni3 hao3 shi4 jie4",
        "phonemes": "n i3 h ao3 sh ix4 j ie4",
    }
    assert by_id["B22_250"].supervisions[0].language == "zh"


def test_thchs30_transcript_in_the_split_directory(mock_thchs30: Path, make_run_context) -> None:
    """Copies of the corpus may have the pointers resolved, or be symlinks."""
    corpus = mock_thchs30 / "data_thchs30"
    pointer = corpus / "train" / "A11_0.wav.trn"
    pointer.unlink()
    pointer.symlink_to("../data/A11_0.wav.trn")
    (corpus / "train" / "A11_1.wav.trn").write_text("再 见 了\n", encoding="utf-8")
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, ["train"], make_run_context("ingest", stage_index=0))
    assert [c.supervisions[0].text for c in cutset] == ["绿 是 阳春 烟 景", "再 见 了"]


def test_thchs30_missing_transcript_is_reported(
    mock_thchs30: Path, make_run_context, caplog
) -> None:
    (mock_thchs30 / "data_thchs30" / "data" / "A11_0.wav.trn").unlink()
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, ["train"], make_run_context("ingest", stage_index=0))
    assert [c.id for c in cutset] == ["A11_1"]
    assert "no transcript: 1" in caplog.text


def test_thchs30_speaker_inferred_from_filename(mock_thchs30: Path, make_run_context) -> None:
    """``A11_0.wav`` → speaker ``A11``; ``B22_250.wav`` → speaker ``B22``."""
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    assert by_id["A11_0"].supervisions[0].speaker == "A11"
    assert by_id["A11_1"].supervisions[0].speaker == "A11"
    assert by_id["B22_250"].supervisions[0].speaker == "B22"


def test_thchs30_short_trn_tolerated(mock_thchs30: Path, make_run_context) -> None:
    """A 1-line trn (text only, missing pinyin/phonemes) must NOT skip the cut."""
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    a11_1 = by_id["A11_1"]
    # pinyin / phonemes fall back to "" rather than dropping the row.
    assert a11_1.custom["pinyin"] == ""
    assert a11_1.custom["phonemes"] == ""


def test_thchs30_explicit_subset(mock_thchs30: Path, make_run_context) -> None:
    """Asking for only ``train`` yields the two train utts, not the others."""
    recipe = get_recipe("thchs30")
    cutset = recipe.prepare(mock_thchs30, ["train"], make_run_context("ingest", stage_index=0))
    ids = sorted(c.id for c in cutset)
    assert ids == ["A11_0", "A11_1"]


def test_thchs30_unknown_subset_raises(mock_thchs30: Path, make_run_context) -> None:
    recipe = get_recipe("thchs30")
    with pytest.raises(ValueError, match="unknown subset"):
        recipe.prepare(mock_thchs30, ["bogus"], make_run_context("ingest", stage_index=0))


def test_thchs30_downloads_only_the_corpus_by_default(tmp_path: Path, monkeypatch) -> None:
    """The recipe does not read the two add-on archives (2 GB)."""
    recipe = get_recipe("thchs30")
    fetched: list[str] = []
    monkeypatch.setattr(recipe, "_fetch", lambda url, *args, **kwargs: fetched.append(url))
    recipe.download(tmp_path, None)
    assert [url.rsplit("/", 1)[-1] for url in fetched] == ["data_thchs30.tgz"]
