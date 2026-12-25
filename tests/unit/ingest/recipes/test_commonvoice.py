"""Tests for the CommonVoice ingest recipe."""

from __future__ import annotations

from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import get_recipe


def _prepare(root: Path, subsets: list[str] | None, make_run_context):  # type: ignore[no-untyped-def]
    ctx = make_run_context("ingest", stage_index=0)
    return {c.id: c for c in get_recipe("commonvoice").prepare(root, subsets, ctx)}


def test_commonvoice_recipe_is_registered() -> None:
    recipe = get_recipe("commonvoice")
    assert recipe.name == "commonvoice"


def test_commonvoice_default_is_every_validated_clip_once(
    mock_commonvoice: Path, make_run_context
) -> None:
    """validated.tsv repeats the clips of the splits; other TSVs list no clips at all.

    A clip is labelled with its split. Rejected and unreviewed clips are left out.
    """
    cuts = _prepare(mock_commonvoice, None, make_run_context)
    assert {cut_id: c.custom["subset"] for cut_id, c in cuts.items()} == {
        "cv_en_1": "train",
        "cv_en_2": "dev",
        "cv_en_3": "test",
        "cv_en_4": "validated",
    }


def test_commonvoice_overlapping_subsets_give_each_clip_once(
    mock_commonvoice: Path, make_run_context
) -> None:
    """The split label wins, whatever the order of the request."""
    ctx = make_run_context("ingest", stage_index=0)
    cutset = get_recipe("commonvoice").prepare(mock_commonvoice, ["validated", "train"], ctx)
    subsets = sorted((c.id, c.custom["subset"]) for c in cutset)
    assert subsets == [
        ("cv_en_1", "train"),
        ("cv_en_2", "validated"),
        ("cv_en_3", "validated"),
        ("cv_en_4", "validated"),
    ]


def test_commonvoice_unreviewed_clips_on_request(mock_commonvoice: Path, make_run_context) -> None:
    cuts = _prepare(mock_commonvoice, ["other", "invalidated"], make_run_context)
    assert sorted(cuts) == ["cv_en_5", "cv_en_6"]


def test_commonvoice_quotation_marks_are_plain_text(
    mock_commonvoice: Path, make_run_context
) -> None:
    """A sentence that starts with a quotation mark must not swallow the next rows."""
    cuts = _prepare(mock_commonvoice, ["validated"], make_run_context)
    assert {cut_id: c.supervisions[0].text for cut_id, c in cuts.items()} == {
        "cv_en_1": '"Stop',
        "cv_en_2": "go on",
        "cv_en_3": 'he said "no"',
        "cv_en_4": "wait",
    }


def test_commonvoice_metadata(mock_commonvoice: Path, make_run_context) -> None:
    cut = _prepare(mock_commonvoice, ["train"], make_run_context)["cv_en_1"]
    sup = cut.supervisions[0]
    assert (sup.speaker, sup.language, sup.gender, sup.age_range) == ("spk1", "en", "m", "twenties")
    assert cut.custom == {
        "subset": "train",
        "up_votes": 3,
        "down_votes": 0,
        "accents": "United States English",
    }


def test_commonvoice_first_releases(
    tmp_path: Path, mock_commonvoice: Path, make_run_context
) -> None:
    """They spell genders without suffix, have no locale column, and omit ``.mp3``."""
    (mock_commonvoice / "train.tsv").write_text(
        "client_id\tpath\tsentence\tup_votes\tdown_votes\tage\tgender\taccent\n"
        "a\tcv_en_1\thello\t2\t0\tfifties\tfemale\tus\n"
        "b\tcv_en_2.mp3\tworld\t2\t0\t\tmale\t\n",
        encoding="utf-8",
    )
    cuts = _prepare(mock_commonvoice, ["train"], make_run_context)
    assert {i: c.supervisions[0].gender for i, c in cuts.items()} == {
        "cv_en_1": "f",
        "cv_en_2": "m",
    }
    assert cuts["cv_en_1"].custom["accents"] == "us"


def test_commonvoice_missing_subset_raises(mock_commonvoice: Path, make_run_context) -> None:
    with pytest.raises(FileNotFoundError, match=r"subset 'trian' not found.*'train'"):
        _prepare(mock_commonvoice, ["trian"], make_run_context)
    with pytest.raises(ValueError, match=r"clip_durations\.tsv is not a list of clips"):
        _prepare(mock_commonvoice, ["clip_durations"], make_run_context)


def test_commonvoice_root_above_the_language_raises(
    mock_commonvoice: Path, make_run_context
) -> None:
    with pytest.raises(FileNotFoundError, match="directory of one language"):
        _prepare(mock_commonvoice.parent, None, make_run_context)


def test_commonvoice_missing_clips_are_reported(
    mock_commonvoice: Path, make_run_context, caplog
) -> None:
    (mock_commonvoice / "clips" / "cv_en_2.mp3").unlink()
    (mock_commonvoice / "clips" / "cv_en_3.mp3").write_bytes(b"")
    cuts = _prepare(mock_commonvoice, None, make_run_context)
    assert sorted(cuts) == ["cv_en_1", "cv_en_4"]
    assert "audio file missing: 1" in caplog.text
    assert "audio file unreadable: 1" in caplog.text
