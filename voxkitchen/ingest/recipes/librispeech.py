"""LibriSpeech recipe: parse a local LibriSpeech directory into a CutSet."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext


class LibriSpeechRecipe(Recipe):
    name = "librispeech"
    download_urls = {
        "dev-clean": ["https://www.openslr.org/resources/12/dev-clean.tar.gz"],
        "dev-other": ["https://www.openslr.org/resources/12/dev-other.tar.gz"],
        "test-clean": ["https://www.openslr.org/resources/12/test-clean.tar.gz"],
        "test-other": ["https://www.openslr.org/resources/12/test-other.tar.gz"],
        "train-clean-100": ["https://www.openslr.org/resources/12/train-clean-100.tar.gz"],
        "train-clean-360": ["https://www.openslr.org/resources/12/train-clean-360.tar.gz"],
        "train-other-500": ["https://www.openslr.org/resources/12/train-other-500.tar.gz"],
    }
    # HEAD-probed Content-Length values (2026-05) — compressed tarball
    # size per subset.
    download_sizes = {
        "dev-clean": 337_926_286,
        "dev-other": 314_305_928,
        "test-clean": 346_663_984,
        "test-other": 328_757_843,
        "train-clean-100": 6_387_309_499,
        "train-clean-360": 23_049_477_885,
        "train-other-500": 30_593_501_606,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        # openslr tarballs extract to root/LibriSpeech/<subset>/...
        corpus = self._corpus_dir(root, "LibriSpeech", subsets=subsets)
        # No fixed list of names: Mini LibriSpeech has the same layout.
        found = sorted(
            p.name for p in corpus.iterdir() if p.is_dir() and any(p.glob("*/*/*.trans.txt"))
        )

        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(subsets, found=found, where=corpus):
            for trans_file in find_files(corpus / subset_name, "*.trans.txt"):
                for utt_id, text in self._parse_transcript(trans_file).items():
                    cuts.add(
                        utt_id,
                        trans_file.with_name(f"{utt_id}.flac"),
                        text=text,
                        speaker=utt_id.split("-")[0],
                        language="en",
                        custom={"subset": subset_name},
                    )
        return cuts.finish(corpus)

    def _parse_transcript(self, path: Path) -> dict[str, str]:
        result: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            utt_id, _, text = line.partition(" ")
            result[utt_id] = text
        return result


register_recipe(LibriSpeechRecipe())
