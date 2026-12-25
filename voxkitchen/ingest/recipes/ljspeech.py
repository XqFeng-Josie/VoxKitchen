"""LJSpeech recipe: parse a local LJSpeech-1.1 directory into a CutSet.

LJSpeech is the canonical single-speaker English TTS dataset (~24 hours,
13,100 utterances read by one female speaker). The recipe targets the
v1.1 release distributed by keithito.com.

Directory layout produced by extracting ``LJSpeech-1.1.tar.bz2``::

    LJSpeech-1.1/
      metadata.csv         # pipe-separated: id|raw_text|normalized_text
      wavs/
        LJ001-0001.wav
        LJ001-0002.wav
        ...

The recipe emits one Cut per row of ``metadata.csv``. Each Cut carries
the **normalized** text as the supervision (preferred for TTS training);
the original raw text is preserved in ``cut.custom["raw_text"]``.

All cuts share a single speaker label (``LJ``) because the dataset is
mono-speaker by design.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_SPEAKER_ID = "LJ"
_LANGUAGE = "en"


class LJSpeechRecipe(Recipe):
    """Parse LJSpeech-1.1 into a CutSet."""

    name = "ljspeech"
    # The dataset ships as a single ~2.6 GB archive; no per-subset selection.
    # Using the canonical mirror at data.keithito.com.
    download_urls = {
        "default": ["https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"],
    }
    download_sizes = {
        # HEAD-probed Content-Length on data.keithito.com (2026-05).
        "default": 2_748_572_632,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "LJSpeech-1.1")
        metadata = corpus / "metadata.csv"
        if not metadata.is_file():
            raise FileNotFoundError(
                f"LJSpeech metadata.csv not found under {corpus}. "
                "Extract LJSpeech-1.1.tar.bz2 into the recipe root first."
            )
        # The corpus has no partitions; "default" is the name of its download.
        self._pick_subsets(subsets, known=["default"], found=["default"], where=corpus)

        cuts = CutCollector(self.name, ctx)
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            fields = line.strip().split("|")
            if len(fields) < 3:
                cuts.skip("metadata.csv row without id|text|normalized text", line)
                continue
            utt_id, raw_text, normalized_text = fields[:3]
            cuts.add(
                utt_id,
                corpus / "wavs" / f"{utt_id}.wav",
                text=normalized_text or raw_text,
                speaker=_SPEAKER_ID,
                language=_LANGUAGE,
                custom={"raw_text": raw_text} if raw_text != normalized_text else {},
            )
        return cuts.finish(corpus)


register_recipe(LJSpeechRecipe())
