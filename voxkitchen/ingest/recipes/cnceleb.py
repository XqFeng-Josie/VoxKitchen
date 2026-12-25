"""CN-Celeb 1 recipe: parse a local CN-Celeb directory into a CutSet.

CN-Celeb (Fan et al., 2020; v2 dataset card on OpenSLR resource 82) is
the standard open Chinese speaker-recognition benchmark and the
counterpart to the gated VoxCeleb. It contains roughly 130k utterances
from ~1000 speakers across 11 genres (interview, vlog, singing, drama,
…). The dataset is distributed as a single ~21 GB tarball
(``cn-celeb_v2.tar.gz``).

The recipe is intentionally lean: CN-Celeb is **non-transcribed**
(speaker-identity research target, not ASR), so each Cut is emitted
with an empty-text Supervision that carries only speaker + language
tags. Subset selection follows the canonical splits the corpus ships:

- ``data`` (default) — every FLAC under ``data/``. Useful for
  speaker-embedding extraction across the whole corpus.
- ``dev`` — the development split for training speaker-embedding
  models. ``dev/dev.lst`` lists ~800 **speaker IDs** (one per line);
  the recipe expands each ID to that speaker's utterances under
  ``data/<spk>/*.flac``. Note: dev shares audio with ``data`` — it is
  a filter on the same recordings, not a separate audio store.
- ``eval`` — the verification eval set. The corpus stores eval audio
  in ``eval/enroll/`` (one enrollment recording per eval speaker) and
  ``eval/test/`` (~17k test recordings); both directories are
  **separate** FLAC files from ``data/``, not pointers into it.

Directory layout produced by extracting ``cn-celeb_v2.tar.gz``::

    CN-Celeb_flac/
      README.TXT
      1911.01799.pdf                  # the CN-Celeb paper
      data/                           # training-side audio
        id00000/
          singing-01-001.flac, vlog-01-001.flac, …
        …
        id00999/
      dev/
        dev.lst                       # speaker IDs only (e.g. ``id00000``)
      eval/
        enroll/                       # flat dir of enrollment FLACs
          id00800-enroll.flac, …
        test/                         # flat dir of test trial FLACs
          id00800-singing-01-001.flac, …
        lists/
          enroll.lst                  # "<utt-id> <relative-path>" per line
          test.lst                    # "<relative-path>" per line
          trials.lst                  # speaker-verification trial pairs

Speakers are extracted from the path layout: under
``data/<spk>/<utt>.flac`` the parent dir name is the speaker id;
under ``eval/enroll/`` and ``eval/test/`` the speaker id is the
dash-prefix of the filename (``id00800-enroll.flac`` → ``id00800``).

Cut ids are ``data-<spk>-<utt>`` for ``data/`` (``data-id00000-singing-01-001``,
the same for the ``data`` and ``dev`` subsets) and the file name for ``eval/``
(``id00800-singing-01-001``), which is how ``trials.lst`` refers to them. The
prefix keeps the two apart: ``eval/test/`` names its files ``<spk>-<utt>`` too,
and ``dev.lst`` exists because ``data/`` holds more than the dev speakers.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_LANGUAGE = "zh"
_SUBSETS = ("data", "dev", "eval")


class CnCelebRecipe(Recipe):
    """Parse CN-Celeb 1 into a CutSet for speaker-identity work."""

    name = "cnceleb"
    download_urls = {
        "cn-celeb_v2": [
            "https://www.openslr.org/resources/82/cn-celeb_v2.tar.gz",
        ],
    }
    # HEAD-probed Content-Length (2026-05); 20.74 GB compressed.
    download_sizes = {
        "cn-celeb_v2": 22_264_439_915,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        # The tarball historically extracts to a top-level directory whose
        # exact name has varied between releases.
        corpus = self._corpus_dir(root, "CN-Celeb_flac", "CN-Celeb", "CN-Celeb_v2")
        data_dir = corpus / "data"
        dev_list = corpus / "dev" / "dev.lst"
        eval_dirs = [
            d for d in (corpus / "eval" / "enroll", corpus / "eval" / "test") if d.is_dir()
        ]

        found = []
        if data_dir.is_dir():
            found.append("data")
            if dev_list.is_file():
                found.append("dev")
        if eval_dirs:
            found.append("eval")

        cuts = CutCollector(self.name, ctx)
        # dev is a selection of data/, so asking for both must not add it twice.
        seen: set[str] = set()
        picked = self._pick_subsets(subsets or ["data"], known=_SUBSETS, found=found, where=corpus)
        # dev first, so that its speakers keep the more specific label.
        for subset_name in sorted(picked, key=lambda s: s != "dev"):
            if subset_name == "eval":
                # The eval/lists/*.lst files spell the names with ``.wav`` while
                # the files are ``.flac``, so list the directories instead.
                for eval_dir in eval_dirs:
                    for flac in find_files(eval_dir, "*.flac"):
                        # id00800-enroll, id00800-singing-01-001
                        self._add(cuts, flac.stem, flac, flac.stem.split("-")[0], subset_name)
                continue

            if subset_name == "dev":
                speakers = dev_list.read_text(encoding="utf-8").split()
            else:
                speakers = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
            for speaker in speakers:
                if speaker in seen:
                    continue
                seen.add(speaker)
                files = find_files(data_dir / speaker, "*.flac")
                if not files:
                    cuts.skip("speaker without audio", data_dir / speaker)
                for flac in files:
                    # The file name alone (singing-01-001) repeats for every
                    # speaker, and <speaker>-<name> is what eval/test/ uses.
                    self._add(cuts, f"data-{speaker}-{flac.stem}", flac, speaker, subset_name)
        return cuts.finish(corpus)

    @staticmethod
    def _add(cuts: CutCollector, cut_id: str, flac: Path, speaker: str, subset: str) -> None:
        cuts.add(
            cut_id,
            flac,
            text="",  # speaker-id corpus: no transcripts
            speaker=speaker,
            language=_LANGUAGE,
            label="speaker",
            custom={"subset": subset},
        )


register_recipe(CnCelebRecipe())
