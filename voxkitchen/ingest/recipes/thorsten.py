"""Thorsten-Voice recipe: parse the German single-speaker TTS corpus.

Thorsten-Voice is a ~23-hour single-speaker German read-speech corpus
recorded by Thorsten Müller for open TTS training, released under CC0-1.0
(2021.02 "neutral" release on OpenSLR resource 95). It is the de facto
open German TTS dataset — used by Coqui, Piper, and Home Assistant.

Directory layout inside ``thorsten-de_v02.tgz``, whose top directory does
not carry the version of the archive name::

    thorsten-de/
      metadata.csv         # LJSpeech-style: id|text
      metadata_train.csv   # a part of it, for training
      wavs/<id>.wav        # 22.05 kHz mono, single male speaker; the id is a hash

We emit one Cut per ``metadata.csv`` row. A third column, if there is one, is
the normalized transcript and preferred, as in the LJSpeech recipe. The speaker
label is constant (``thorsten``) because the corpus is mono-speaker by design.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_SPEAKER_ID = "thorsten"
_LANGUAGE = "de"


class ThorstenVoiceRecipe(Recipe):
    """Parse Thorsten-Voice (2021.02 neutral) into a CutSet."""

    name = "thorsten_voice"
    # OpenSLR resource 95, 2021.02 neutral release. Single tarball; no
    # native subset partitioning, mirroring ``ljspeech``.
    download_urls = {
        "default": ["https://www.openslr.org/resources/95/thorsten-de_v02.tgz"],
    }
    # HEAD-probed Content-Length (2026-05).
    download_sizes = {
        "default": 3_002_716_611,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "thorsten-de", "thorsten-de_v02")
        metadata = corpus / "metadata.csv"
        if not metadata.is_file():
            raise FileNotFoundError(
                f"thorsten-voice metadata.csv not found under {corpus}. "
                "Extract thorsten-de_v02.tgz into the recipe root first."
            )
        # The corpus has no partitions; "default" is the name of its download.
        self._pick_subsets(subsets, known=["default"], found=["default"], where=corpus)

        cuts = CutCollector(self.name, ctx)
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fields = line.strip().split("|")
            if len(fields) < 2:
                cuts.skip("metadata.csv row without id|text", line)
                continue
            utt_id, raw_text = fields[:2]
            normalized_text = (fields[2] if len(fields) > 2 else "") or raw_text
            cuts.add(
                utt_id,
                corpus / "wavs" / f"{utt_id}.wav",
                text=normalized_text,
                speaker=_SPEAKER_ID,
                language=_LANGUAGE,
                gender="m",
                custom={"raw_text": raw_text} if raw_text != normalized_text else {},
            )
        return cuts.finish(corpus)


register_recipe(ThorstenVoiceRecipe())
