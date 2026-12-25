"""LibriTTS recipe: parse a local LibriTTS directory into a CutSet.

LibriTTS is a multi-speaker English TTS corpus derived from LibriSpeech
audiobooks, but resegmented at sentence boundaries and shipped with
TTS-friendly text normalization. The canonical mirror is OpenSLR
resource 60. Subset sizes (compressed): dev-clean 1.3 GB, dev-other 1.3
GB, test-clean 1.2 GB, test-other 1.4 GB, train-clean-100 6.0 GB,
train-clean-360 24 GB, train-other-500 33 GB.

Each subset's tarball expands to::

    LibriTTS/<subset>/<speaker_id>/<chapter_id>/
        <utt>.wav
        <utt>.normalized.txt       # TTS-normalized text
        <utt>.original.txt         # original LibriSpeech text
    LibriTTS/speakers.tsv          # READER\tGENDER\tSUBSET\tNAME

The recipe emits one Cut per ``*.wav`` and prefers the **normalized**
text (matching the convention from the LJSpeech recipe). Speaker IDs
are taken from the directory hierarchy; gender is enriched from
``speakers.tsv`` when present.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

logger = logging.getLogger(__name__)

_LANGUAGE = "en"


class LibriTTSRecipe(Recipe):
    """Parse LibriTTS into a CutSet."""

    name = "libritts"
    # Top-level directory name inside the extracted tarballs. Overridden by
    # ``LibriTTS-R`` (which produces ``LibriTTS_R/``) — the per-subset
    # layout, ``speakers.tsv`` schema, and ``*.normalized.txt`` /
    # ``*.original.txt`` filenames are identical, so the subclass reuses
    # everything else.
    _top_dir: str = "LibriTTS"
    # Same OpenSLR mirror as LibriSpeech; resource 60.
    download_urls = {
        "dev-clean": ["https://www.openslr.org/resources/60/dev-clean.tar.gz"],
        "dev-other": ["https://www.openslr.org/resources/60/dev-other.tar.gz"],
        "test-clean": ["https://www.openslr.org/resources/60/test-clean.tar.gz"],
        "test-other": ["https://www.openslr.org/resources/60/test-other.tar.gz"],
        "train-clean-100": ["https://www.openslr.org/resources/60/train-clean-100.tar.gz"],
        "train-clean-360": ["https://www.openslr.org/resources/60/train-clean-360.tar.gz"],
        "train-other-500": ["https://www.openslr.org/resources/60/train-other-500.tar.gz"],
    }
    # HEAD-probed Content-Length values (2026-05) — compressed tarball
    # size per subset.
    download_sizes = {
        "dev-clean": 1_291_469_655,
        "dev-other": 924_804_676,
        "test-clean": 1_230_670_113,
        "test-other": 964_502_297,
        "train-clean-100": 7_723_686_890,
        "train-clean-360": 27_504_073_644,
        "train-other-500": 44_565_031_479,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, self._top_dir, subsets=subsets)
        spk_gender = self._parse_speakers_tsv(corpus / "speakers.tsv")

        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(
            subsets, found=self._discover_subsets(corpus, subsets), where=corpus
        ):
            for audio_path in find_files(corpus / subset_name, "*.wav"):
                text = self._read_text(audio_path)
                if text is None:
                    cuts.skip("no transcript", audio_path)
                    continue
                # Directory layout: <subset>/<speaker>/<chapter>/<utt>.wav
                chapter_dir = audio_path.parent
                speaker = chapter_dir.parent.name
                cuts.add(
                    audio_path.stem,
                    audio_path,
                    text=text,
                    speaker=speaker,
                    language=_LANGUAGE,
                    gender=spk_gender.get(speaker),
                    custom={"subset": subset_name, "chapter": chapter_dir.name},
                )
        return cuts.finish(corpus)

    @staticmethod
    def _read_text(audio_path: Path) -> str | None:
        """Prefer the normalized transcript; fall back to the original."""
        normalized = audio_path.with_suffix(".normalized.txt")
        if normalized.is_file():
            return normalized.read_text(encoding="utf-8").strip()
        original = audio_path.with_suffix(".original.txt")
        if original.is_file():
            return original.read_text(encoding="utf-8").strip()
        return None

    def _discover_subsets(self, corpus: Path, requested: list[str] | None) -> list[str]:
        """Return the subset directories present in *corpus*.

        Only official names, so unrelated directories are not picked up, plus
        those the user asked for.
        """
        names = dict.fromkeys([*sorted(self.download_urls), *(requested or [])])
        return [n for n in names if (corpus / n).is_dir()]

    @staticmethod
    def _parse_speakers_tsv(path: Path) -> dict[str, Literal["m", "f"]]:
        """Return ``{speaker_id: gender}`` from speakers.tsv when present.

        The official file is tab-separated: ``READER\tGENDER\tSUBSET\tNAME``.
        We accept either ``M`` / ``F`` or full words and normalize to the
        schema's ``m`` / ``f`` codes. Rows we can't parse are skipped. The
        return type uses the same ``Literal`` shape as
        ``Supervision.gender`` so the value can be passed through without
        a runtime cast.
        """
        if not path.is_file():
            logger.warning("%s not found, so cuts will have no gender", path)
            return {}
        result: dict[str, Literal["m", "f"]] = {}
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            # Skip an optional header row that uses the literal field names.
            if i == 0 and line.upper().startswith("READER"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            spk, raw_gender = parts[0], parts[1].lower()
            if raw_gender.startswith("m"):
                result[spk] = "m"
            elif raw_gender.startswith("f"):
                result[spk] = "f"
        return result


register_recipe(LibriTTSRecipe())
