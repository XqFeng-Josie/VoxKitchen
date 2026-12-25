"""Hi-Fi TTS recipe: parse the Hi-Fi Multi-Speaker English TTS corpus.

Hi-Fi TTS is a ~292-hour 44.1 kHz English TTS corpus from 10 LibriVox
audiobook readers, published on OpenSLR resource 109 under CC BY 4.0. It is
the standard open multi-speaker English TTS dataset.

Directory layout inside ``hi_fi_tts_v0.tar.gz``::

    hi_fi_tts_v0/
      audio/<reader_id>_<partition>/<book_id>/<utt>.flac   # partition: clean, other
      <reader_id>_manifest_clean_train.json
      <reader_id>_manifest_clean_dev.json
      <reader_id>_manifest_clean_test.json
      <reader_id>_manifest_other_train.json   # only for "other" readers
      ...

Each manifest is JSON Lines; one utterance per line with keys::

    {
      "audio_filepath": "audio/92_clean/10425/secretagent_01_conrad_0085.flac",
      "text": "which",
      "duration": 0.6,
      "text_no_preprocessing": "which,",
      "text_normalized": "which,"
    }

The reader is only named by the manifest file and the audio directory.

We expose three subsets — ``clean-train`` / ``clean-dev`` / ``clean-test``
— plus their ``other-*`` siblings (books with more noise or less bandwidth).
The recipe globs across all per-reader manifests for the chosen subset
and emits one Cut per JSONL line.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_LANGUAGE = "en"
# Subset names follow the LibriTTS-style hyphenated convention so the
# CLI stays consistent. They map to the upstream ``<partition>_<split>``
# manifest suffixes (``clean_train`` etc.).
_OFFICIAL_SUBSETS = (
    "clean-train",
    "clean-dev",
    "clean-test",
    "other-train",
    "other-dev",
    "other-test",
)

# Manifest filename pattern: ``<reader_id>_manifest_<partition>_<split>.json``
# reader_id is a numeric LibriVox ID.
_MANIFEST_RE = re.compile(
    r"^(?P<reader>\d+)_manifest_(?P<partition>clean|other)_(?P<split>train|dev|test)\.json$"
)


class HiFiTTSRecipe(Recipe):
    """Parse Hi-Fi TTS into a CutSet."""

    name = "hifitts"
    # OpenSLR resource 109. Single tarball (~41 GB) — no per-subset
    # selection at the download level, so we expose one entry.
    download_urls = {
        "default": ["https://www.openslr.org/resources/109/hi_fi_tts_v0.tar.gz"],
    }
    # HEAD-probed Content-Length (2026-05).
    download_sizes = {
        "default": 41_352_291_414,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "hi_fi_tts_v0")

        # Index manifest files once: subset → list of (reader_id, manifest_path).
        manifests: dict[str, list[tuple[str, Path]]] = {}
        for path in sorted(corpus.glob("*.json")):
            m = _MANIFEST_RE.match(path.name)
            if m:
                key = f"{m['partition']}-{m['split']}"
                manifests.setdefault(key, []).append((m["reader"], path))

        found = [s for s in _OFFICIAL_SUBSETS if s in manifests]
        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(
            subsets, known=_OFFICIAL_SUBSETS, found=found, where=corpus
        ):
            for reader_id, manifest_path in manifests[subset_name]:
                for line in manifest_path.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        audio_path = corpus / row["audio_filepath"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        cuts.skip("unusable manifest row", f"{manifest_path.name}: {line[:80]}")
                        continue
                    cuts.add(
                        # e.g. secretagent_01_conrad_0085: book, chapter, author, number
                        audio_path.stem,
                        audio_path,
                        text=row.get("text_normalized") or row.get("text") or "",
                        speaker=reader_id,
                        language=_LANGUAGE,
                        custom={"subset": subset_name, "reader_id": reader_id},
                    )
        return cuts.finish(corpus)


register_recipe(HiFiTTSRecipe())
