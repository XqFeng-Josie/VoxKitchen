"""AISHELL-1 recipe: parse a local AISHELL-1 directory into a CutSet."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_SUBSETS = ("train", "dev", "test")


class AishellRecipe(Recipe):
    name = "aishell"
    download_urls = {
        "data_aishell": [
            "https://www.openslr.org/resources/33/data_aishell.tgz",
        ],
        "resource_aishell": [
            "https://www.openslr.org/resources/33/resource_aishell.tgz",
        ],
    }
    # HEAD-probed Content-Length values (2026-05). The bulk is in
    # data_aishell (~14.5 GB); resource_aishell is metadata under 2 MB.
    download_sizes = {
        "data_aishell": 15_582_913_665,
        "resource_aishell": 1_246_920,
    }

    def _unpack(self, archive: Path, root: Path) -> None:
        """Extract an archive, then the per-speaker archives inside it.

        ``data_aishell.tgz`` holds the audio as ``wav/S0002.tar.gz``,
        ``wav/S0003.tar.gz``, …, each with ``<subset>/<speaker>/*.wav`` inside.
        """
        from voxkitchen.utils.download import extract_tar

        super()._unpack(archive, root)
        if archive.name != "data_aishell.tgz":
            return
        wav_dir = root / "data_aishell" / "wav"
        for speaker_archive in find_files(wav_dir, "S*.tar.gz"):
            extract_tar(speaker_archive, wav_dir)
            speaker_archive.unlink()  # 15 GB in total, still in data_aishell.tgz

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "data_aishell", subsets=["data_aishell"])
        wav_dir = corpus / "wav"
        packed = [
            archive
            for archive in find_files(wav_dir, "S*.tar.gz")
            if not any((wav_dir / s / archive.name.split(".")[0]).is_dir() for s in _SUBSETS)
        ]
        if packed:
            raise FileNotFoundError(
                f"aishell: {len(packed)} speaker archive(s) in {wav_dir} are not extracted yet, "
                f"e.g. {packed[0].name}. Extract each one there (tar -xzf)."
            )
        transcripts = self._parse_transcript(corpus / "transcript")

        found = [s for s in _SUBSETS if (wav_dir / s).is_dir()]
        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(subsets, known=_SUBSETS, found=found, where=wav_dir):
            for audio_path in find_files(wav_dir / subset_name, "*.wav"):
                utt_id = audio_path.stem
                if utt_id not in transcripts:
                    cuts.skip("no transcript", audio_path)
                    continue
                cuts.add(
                    utt_id,
                    audio_path,
                    text=transcripts[utt_id],
                    speaker=audio_path.parent.name,
                    language="zh",
                    custom={"subset": subset_name},
                )
        return cuts.finish(corpus)

    def _parse_transcript(self, trans_dir: Path) -> dict[str, str]:
        trans_files = sorted(trans_dir.glob("aishell_transcript*.txt"))
        if not trans_files:
            raise FileNotFoundError(f"aishell: no aishell_transcript*.txt in {trans_dir}")
        result: dict[str, str] = {}
        for line in trans_files[0].read_text(encoding="utf-8").splitlines():
            # The text is split into words by spaces.
            utt_id, *words = line.split() or [""]
            if utt_id:
                result[utt_id] = "".join(words)
        return result


register_recipe(AishellRecipe())
