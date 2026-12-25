"""Tests for the Hi-Fi TTS ingest recipe."""

from __future__ import annotations

from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import get_recipe


def test_hifitts_recipe_is_registered() -> None:
    recipe = get_recipe("hifitts")
    assert recipe.name == "hifitts"


def test_hifitts_parses_clean_train(mock_hifitts: Path, make_run_context, caplog) -> None:
    """Both readers' clean-train manifests are aggregated; the row without
    audio file is left out and reported."""
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(
        mock_hifitts, ["clean-train"], make_run_context("ingest", stage_index=0)
    )
    assert sorted(c.id for c in cutset) == [
        "nada_lily_00_haggard_0003",
        "secretagent_01_conrad_0001",
        "secretagent_01_conrad_0002",
    ]
    assert "audio file missing: 1, e.g." in caplog.text
    assert "secretagent_01_conrad_0003.flac" in caplog.text


def test_hifitts_labels(mock_hifitts: Path, make_run_context) -> None:
    """The reader comes from the manifest name; the rows do not have it."""
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(mock_hifitts, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    cut = by_id["secretagent_01_conrad_0001"]
    assert cut.custom == {"subset": "clean-train", "reader_id": "92"}
    assert (cut.supervisions[0].speaker, cut.supervisions[0].language) == ("92", "en")
    assert by_id["nada_lily_00_haggard_0003"].supervisions[0].speaker == "6097"
    other = by_id["master_girl_11_wallis_0188"]
    assert (other.supervisions[0].speaker, other.custom["subset"]) == ("6097", "other-train")


def test_hifitts_prefers_normalized_text(mock_hifitts: Path, make_run_context) -> None:
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(
        mock_hifitts, ["clean-train"], make_run_context("ingest", stage_index=0)
    )
    by_id = {c.id: c for c in cutset}
    assert by_id["secretagent_01_conrad_0001"].supervisions[0].text == "Mr. Verloc,"
    # 0002 has no text_normalized → falls back to text.
    assert by_id["secretagent_01_conrad_0002"].supervisions[0].text == "plain text"


def test_hifitts_dev_subset_selectable(mock_hifitts: Path, make_run_context) -> None:
    """Asking only for clean-dev yields just the dev manifest row."""
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(mock_hifitts, ["clean-dev"], make_run_context("ingest", stage_index=0))
    assert [c.id for c in cutset] == ["secretagent_01_conrad_0085"]


def test_hifitts_default_subsets(mock_hifitts: Path, make_run_context) -> None:
    """No subset arg → every subset that has a manifest."""
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(mock_hifitts, None, make_run_context("ingest", stage_index=0))
    assert {c.custom["subset"] for c in cutset} == {"clean-train", "clean-dev", "other-train"}
    assert len(cutset) == 5


def test_hifitts_unusable_manifest_rows_are_reported(
    mock_hifitts: Path, make_run_context, caplog
) -> None:
    manifest = mock_hifitts / "hi_fi_tts_v0" / "92_manifest_clean_dev.json"
    manifest.write_text(manifest.read_text() + '{"text": "no path"}\n{"audio_filep\n')
    recipe = get_recipe("hifitts")
    cutset = recipe.prepare(mock_hifitts, ["clean-dev"], make_run_context("ingest", stage_index=0))
    assert len(cutset) == 1
    assert "unusable manifest row: 2" in caplog.text


def test_hifitts_unknown_subset_raises(mock_hifitts: Path, make_run_context) -> None:
    recipe = get_recipe("hifitts")
    with pytest.raises(ValueError, match="unknown subset"):
        recipe.prepare(mock_hifitts, ["bogus"], make_run_context("ingest", stage_index=0))
