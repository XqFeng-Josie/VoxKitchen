"""MUSAN recipe: parse a local MUSAN directory into a CutSet of background-audio cuts.

MUSAN (Music, Speech, and Noise) is a 109-hour open corpus of
non-transcribed audio specifically curated as a source of distractor
and augmentation material for speech systems. The standard reference
is Snyder, Chen, and Povey (2015); the corpus is distributed from
OpenSLR resource 17 as a single ~11 GB tarball.

The recipe pairs naturally with VoxKitchen's ``noise_augment`` operator:
download MUSAN once via ``vkit docker download musan``, then point a
``noise_augment`` stage at the resulting ``./data/musan/noise/`` (or
the whole corpus) to mix it into your speech pipeline.

Directory layout produced by extracting ``musan.tar.gz``::

    musan/
      noise/
        free-sound/noise-free-sound-0000.wav, …
        sound-bible/noise-sound-bible-0000.wav, …
      music/
        fma/, fma-western-art/, hd-classical/, jamendo/, rfm/
      speech/
        librivox/, us-gov/
      ANNOTATIONS, BACKGROUND_NOISE, LICENSE, README

The three top-level directories — ``noise``, ``music``, ``speech`` —
are the recipe's selectable "subsets". MUSAN has **no transcripts** by
design, so each Cut is emitted with an empty supervisions list. The
category and subcategory are preserved on ``cut.custom`` so downstream
operators (and `vkit inspect cuts`) can filter:

- ``cut.custom["musan_category"]`` ∈ {"noise", "music", "speech"}
- ``cut.custom["musan_subcategory"]`` is the immediate parent directory
  (e.g. ``"free-sound"``, ``"fma"``, ``"librivox"``)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_CATEGORIES: tuple[str, ...] = ("noise", "music", "speech")


class MusanRecipe(Recipe):
    """Parse the MUSAN augmentation corpus into a CutSet."""

    name = "musan"
    download_urls = {
        # MUSAN ships as one ~10.3 GB tarball. Single-archive design — no
        # per-category download split is offered by OpenSLR.
        "musan": ["https://www.openslr.org/resources/17/musan.tar.gz"],
    }
    # HEAD-probed Content-Length (2026-05).
    download_sizes = {
        "musan": 11_086_114_085,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "musan")
        # Subsets are the top-level categories. A user may have extracted only
        # the ``noise`` subtree, so without a request take what is there.
        found = [c for c in _CATEGORIES if (corpus / c).is_dir()]
        cuts = CutCollector(self.name, ctx)
        for category in self._pick_subsets(subsets, known=_CATEGORIES, found=found, where=corpus):
            for wav in find_files(corpus / category, "*.wav"):
                cuts.add(
                    wav.stem,  # e.g. noise-free-sound-0000: names carry both categories
                    wav,
                    custom={
                        "musan_category": category,
                        "musan_subcategory": wav.parent.name,  # free-sound, fma, librivox, …
                    },
                )
        return cuts.finish(corpus)


register_recipe(MusanRecipe())
