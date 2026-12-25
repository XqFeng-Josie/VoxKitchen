"""Tests for the Thorsten-Voice ingest recipe."""

from __future__ import annotations

from pathlib import Path

from voxkitchen.ingest.recipes import get_recipe


def test_thorsten_recipe_is_registered() -> None:
    recipe = get_recipe("thorsten_voice")
    assert recipe.name == "thorsten_voice"


def test_thorsten_parses_mock_data(mock_thorsten_voice: Path, make_run_context) -> None:
    """The archive thorsten-de_v02.tgz extracts to ``thorsten-de/``."""
    recipe = get_recipe("thorsten_voice")
    cutset = recipe.prepare(mock_thorsten_voice, None, make_run_context("ingest", stage_index=0))
    assert {c.id: c.supervisions[0].text for c in cutset} == {
        "7b3580790ba321f4f97a82d24d49695d": "In Afghanistan gilt kein generelles Tempolimit.",
        "388be97830d5c101d47435671813bfde": "Das ist doch viel witziger.",
        "c471284d09361904a5f75a75fbd67018": "Hi Doktor Meier.",
    }


def test_thorsten_raw_text_preserved_in_custom(mock_thorsten_voice: Path, make_run_context) -> None:
    """When a row has a normalized text, raw is kept in cut.custom['raw_text']."""
    recipe = get_recipe("thorsten_voice")
    cutset = recipe.prepare(mock_thorsten_voice, None, make_run_context("ingest", stage_index=0))
    by_id = {c.id: c for c in cutset}
    assert "raw_text" not in by_id["388be97830d5c101d47435671813bfde"].custom
    assert by_id["c471284d09361904a5f75a75fbd67018"].custom == {"raw_text": "Hi Dr. Meier."}


def test_thorsten_speaker_language_gender(mock_thorsten_voice: Path, make_run_context) -> None:
    """Mono-speaker corpus: single speaker label + de + male voice."""
    recipe = get_recipe("thorsten_voice")
    cutset = recipe.prepare(mock_thorsten_voice, None, make_run_context("ingest", stage_index=0))
    for c in cutset:
        sup = c.supervisions[0]
        assert sup.speaker == "thorsten"
        assert sup.language == "de"
        assert sup.gender == "m"


def test_thorsten_missing_metadata_raises(tmp_path: Path, make_run_context) -> None:
    """Empty root → FileNotFoundError with a clear hint to extract the tarball."""
    import pytest

    recipe = get_recipe("thorsten_voice")
    with pytest.raises(FileNotFoundError):
        recipe.prepare(tmp_path, None, make_run_context("ingest", stage_index=0))
