"""FLEURS recipe: download and parse Google's 102-language speech dataset.

FLEURS (Few-shot Learning Evaluation of Universal Representations of Speech)
is available on HuggingFace. This recipe uses the ``datasets`` library to
download audio and transcriptions, then converts them into a CutSet.

Subsets are the language configurations of https://huggingface.co/datasets/google/fleurs,
such as ``en_us``, ``cmn_hans_cn`` (Mandarin) or ``yue_hant_hk`` (Cantonese).

Usage::

    # Download
    vkit docker download --tag slim fleurs --root ./data/fleurs --subsets en_us,cmn_hans_cn

    # In pipeline YAML
    ingest:
      source: recipe
      recipe: fleurs
      args:
        root: ./data/fleurs
        subsets: [en_us]

On disk::

    <root>/en_us/
      dataset_dict.json, train/, validation/, test/   # the Arrow dataset
      audio/<split>/<number>.wav                      # its recordings as files

Several speakers read each sentence, so the sentence id does not identify a
recording. Cut ids are ``fleurs-<language>-<split>-<sentence id>-<file name>``,
e.g. ``fleurs-en_us-validation-1548-10010138729160973689``. FLEURS does not say
who the speaker is, only the gender.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Gender, Recipe
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

logger = logging.getLogger(__name__)

# Class labels of the ``gender`` column: male, female, other.
_GENDERS: tuple[Gender, ...] = ("m", "f", "o")


class FleursRecipe(Recipe):
    name = "fleurs"

    def download(self, root: Path, subsets: list[str] | None) -> None:
        """Download FLEURS via HuggingFace datasets library."""
        from datasets import load_dataset

        root.mkdir(parents=True, exist_ok=True)
        for lang in subsets or ["en_us"]:
            logger.info("downloading FLEURS language: %s", lang)
            ds = load_dataset("google/fleurs", lang, cache_dir=str(root / ".cache"))
            with self._unpacking(root, lang):
                ds.save_to_disk(str(root / lang))
                for _ in self._rows(ds, lang, root / lang):
                    pass  # writes the audio files
            logger.info("saved %s to %s", lang, root / lang)

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        """Parse downloaded FLEURS data into CutSet."""
        from datasets import load_from_disk

        self._corpus_dir(root, subsets=subsets)
        found = sorted(p.parent.name for p in root.glob("*/dataset_dict.json"))
        cuts = CutCollector(self.name, ctx)
        for config in self._pick_subsets(subsets, found=found, where=root):
            ds = load_from_disk(str(root / config))
            for lang, split, row, audio_path in self._rows(ds, config, root / config):
                cuts.add(
                    f"fleurs-{lang}-{split}-{row['id']}-{audio_path.stem}",
                    audio_path,
                    text=row["transcription"] or row["raw_transcription"],
                    language=lang.split("_")[0],  # en_us → en
                    gender=_GENDERS[row["gender"]],
                    custom={
                        "subset": split,
                        "fleurs_language": lang,
                        "sentence_id": row["id"],
                        "raw_text": row["raw_transcription"],
                    },
                )
        return cuts.finish(root)

    def _rows(
        self, ds: Any, config: str, directory: Path
    ) -> Iterator[tuple[str, str, dict[str, Any], Path]]:
        """Yield ``(language, split, row, audio file)``, creating missing audio files."""
        from datasets import Audio

        # By default ``datasets`` decodes every recording it hands out, which
        # needs torchcodec from version 4 on. This gives file name and bytes.
        for split, rows in ds.cast_column("audio", Audio(decode=False)).items():
            for row in rows:
                lang, folder = config, directory / "audio" / split
                if config == "all":
                    # One configuration with the rows of every language. File
                    # names are only known to be unique within a language.
                    lang = rows.features["lang_id"].int2str(row["lang_id"])
                    folder = folder / lang
                yield lang, split, row, self._audio_file(row, folder)

    @staticmethod
    def _audio_file(row: dict[str, Any], directory: Path) -> Path:
        """Return the recording of a row as a file in *directory*, writing it if needed.

        The dataset keeps the audio inside its Arrow files, next to a bare file
        name, while a Recording needs a file it can point to.
        """
        source = Path(row["audio"]["path"])
        content = row["audio"]["bytes"]
        if content is None:
            return source
        path = directory / source.name
        if not path.is_file() or path.stat().st_size != len(content):
            partial = path.with_name(f"{path.name}.partial")
            try:
                directory.mkdir(parents=True, exist_ok=True)
                partial.write_bytes(content)
                partial.replace(path)
            except OSError as exc:
                raise FileNotFoundError(
                    f"fleurs: {path} does not exist yet and cannot be written ({exc}). Data from "
                    "an older download needs one run with write access to that directory."
                ) from exc
        return path


register_recipe(FleursRecipe())
