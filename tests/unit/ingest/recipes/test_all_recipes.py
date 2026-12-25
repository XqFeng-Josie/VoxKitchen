"""What every recipe has to guarantee, checked on a small copy of each corpus."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from voxkitchen.ingest.recipes import _RECIPES, get_recipe

# Recipe → fixture with its corpus. The subsets are the largest selection the
# fixture offers, overlapping ones included.
CORPORA: dict[str, tuple[str, list[str] | None]] = {
    "aishell": ("mock_aishell", None),
    "aishell3": ("mock_aishell3", None),
    "cnceleb": ("mock_cnceleb", ["data", "dev", "eval"]),
    "commonvoice": (
        "mock_commonvoice",
        ["validated", "train", "dev", "test", "other", "invalidated"],
    ),
    "fleurs": ("mock_fleurs", None),
    "hifitts": ("mock_hifitts", None),
    "librispeech": ("mock_librispeech", None),
    "libritts": ("mock_libritts", None),
    "libritts_r": ("mock_libritts_r", None),
    "ljspeech": ("mock_ljspeech", None),
    "musan": ("mock_musan", None),
    "thchs30": ("mock_thchs30", None),
    "thorsten_voice": ("mock_thorsten_voice", None),
}


def test_every_recipe_is_covered() -> None:
    assert set(CORPORA) == set(_RECIPES)


@pytest.mark.parametrize("all_subsets", [False, True])
@pytest.mark.parametrize("name", sorted(CORPORA))
def test_ids_are_unique_stable_and_safe(
    name: str, all_subsets: bool, request: pytest.FixtureRequest, make_run_context
) -> None:
    fixture, subsets = CORPORA[name]
    root = request.getfixturevalue(fixture)
    ctx = make_run_context("ingest", stage_index=0)

    def prepare():  # type: ignore[no-untyped-def]
        return list(get_recipe(name).prepare(root, subsets if all_subsets else None, ctx))

    cuts = prepare()
    assert cuts
    ids = [c.id for c in cuts]
    assert len(set(ids)) == len(ids)
    assert [c.id for c in prepare()] == ids
    # Stages name files after the ids.
    assert all(re.fullmatch(r"[A-Za-z0-9][\w.-]*", i) for i in ids)

    # One recording per audio file, and supervisions that lie within it.
    sources = [c.recording.sources[0].source for c in cuts]
    assert len(set(sources)) == len(sources) == len({c.recording.id for c in cuts})
    assert all(Path(s).is_file() for s in sources)
    for cut in cuts:
        assert cut.recording_id == cut.recording.id
        for sup in cut.supervisions:
            assert sup.recording_id == cut.recording.id
            assert (sup.start, sup.duration) == (0.0, cut.recording.duration)


@pytest.mark.parametrize("name", sorted(CORPORA))
def test_unknown_subset_raises(name: str, request: pytest.FixtureRequest, make_run_context) -> None:
    root = request.getfixturevalue(CORPORA[name][0])
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises((ValueError, FileNotFoundError), match="subset 'nope'"):
        get_recipe(name).prepare(root, ["nope"], ctx)


@pytest.mark.parametrize("name", sorted(CORPORA))
def test_directory_without_the_corpus_raises(name: str, tmp_path: Path, make_run_context) -> None:
    if name == "fleurs":
        pytest.importorskip("datasets")
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises(FileNotFoundError):
        get_recipe(name).prepare(tmp_path, None, ctx)
    with pytest.raises(FileNotFoundError):
        get_recipe(name).prepare(tmp_path / "typo", None, ctx)


@pytest.mark.parametrize("name", sorted(CORPORA))
def test_corpus_without_audio_raises(
    name: str, request: pytest.FixtureRequest, make_run_context
) -> None:
    root = request.getfixturevalue(CORPORA[name][0])
    if name == "fleurs":
        shutil.rmtree(root / "en_us" / "validation")  # its audio is in the Arrow files
    for path in [*root.rglob("*.wav"), *root.rglob("*.flac"), *root.rglob("*.mp3")]:
        path.unlink()
    ctx = make_run_context("ingest", stage_index=0)
    with pytest.raises(FileNotFoundError):
        get_recipe(name).prepare(root, None, ctx)
