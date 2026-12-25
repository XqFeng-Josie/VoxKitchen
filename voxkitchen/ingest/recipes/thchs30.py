"""THCHS-30 recipe: parse the Tsinghua Chinese 30-hour Database into a CutSet.

THCHS-30 is a 30-hour Mandarin read-speech corpus from CSLT Tsinghua
University, published on OpenSLR resource 18. It is the canonical small,
permissive (Apache-2.0) Mandarin ASR baseline — 13,388 utterances at 16 kHz,
with word / pinyin / phoneme transcripts.

The corpus ships as three archives:

* ``data_thchs30.tgz`` — main 30-hour speech corpus (~6.4 GB).
* ``test-noise.tgz``   — noisy test conditions (~1.9 GB; *not* parsed
  here — the recipe targets the main clean corpus).
* ``resource.tgz``     — language model + lexicon resources (~24 MB).

Directory layout inside ``data_thchs30.tgz``::

    data_thchs30/
      data/                # all *.wav and the transcripts, *.wav.trn
      train/ dev/ test/    # the official splits, see below
      lm_word/ lm_phone/   # language model files

Each transcript ``data/<utt>.wav.trn`` is three lines:

    1. The text, as Chinese words separated by spaces
    2. Pinyin (with tone digits)
    3. Phoneme sequence

The split directories hold copies of the audio, but **not** of the
transcripts: ``train/A11_0.wav.trn`` is a text file that contains the path
``../data/A11_0.wav.trn``.

Utterance IDs encode the speaker (e.g. ``A11_0.wav`` → speaker ``A11``), as in
the Kaldi recipe of the corpus authors. The letter is the group of sentences
that was read, so one person may appear under more than one label.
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
_OFFICIAL_SUBSETS = ("train", "dev", "test")


class Thchs30Recipe(Recipe):
    """Parse THCHS-30 into a CutSet."""

    name = "thchs30"
    # OpenSLR resource 18. We only fetch the main corpus by default (see download());
    # ``test-noise`` and ``resource`` are optional add-ons exposed as
    # explicit subset names so users can ``--subsets test-noise`` if
    # they actually need them.
    download_urls = {
        "main": ["https://www.openslr.org/resources/18/data_thchs30.tgz"],
        "test-noise": ["https://www.openslr.org/resources/18/test-noise.tgz"],
        "resource": ["https://www.openslr.org/resources/18/resource.tgz"],
    }
    # HEAD-probed Content-Length values (2026-05).
    download_sizes = {
        "main": 6_453_425_169,
        "test-noise": 1_971_460_210,
        "resource": 24_813_708,
    }

    def download(self, root: Path, subsets: list[str] | None) -> None:
        super().download(root, subsets or ["main"])

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root, "data_thchs30", subsets=["main"])
        found = [s for s in _OFFICIAL_SUBSETS if (corpus / s).is_dir()]
        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(
            subsets, known=_OFFICIAL_SUBSETS, found=found, where=corpus
        ):
            for audio_path in find_files(corpus / subset_name, "*.wav"):
                transcript = self._read_trn(audio_path.with_suffix(".wav.trn"), corpus / "data")
                if transcript is None:
                    cuts.skip("no transcript", audio_path)
                    continue
                text, pinyin, phonemes = transcript
                cuts.add(
                    audio_path.stem,
                    audio_path,
                    text=text,
                    # Filenames like ``A11_0.wav`` → speaker ``A11``.
                    speaker=audio_path.stem.split("_", 1)[0],
                    language=_LANGUAGE,
                    custom={"subset": subset_name, "pinyin": pinyin, "phonemes": phonemes},
                )
        return cuts.finish(corpus)

    @classmethod
    def _read_trn(cls, path: Path, data_dir: Path) -> tuple[str, str, str] | None:
        """Read a ``*.wav.trn`` and return ``(text, pinyin, phonemes)``.

        Returns ``None`` if there is no transcript. The words of the text line
        stay separated by spaces, as the corpus ships them (the canonical form
        for downstream LM building).
        """
        if not path.is_file():
            return None
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            return None
        if lines[0].endswith(".wav.trn"):
            # In the split directories the file only names the one in data/.
            target = data_dir / Path(lines[0]).name
            return cls._read_trn(target, data_dir) if target != path else None
        text, pinyin, phonemes = [*lines, "", ""][:3]
        return text, pinyin, phonemes


register_recipe(Thchs30Recipe())
