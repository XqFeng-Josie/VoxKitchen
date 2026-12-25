"""Common Voice recipe: parse one language of a Common Voice release into a CutSet.

Each language archive extracts to ``cv-corpus-<version>-<date>/<lang>/``, and
that language directory is the recipe root::

    <lang>/
      clips/common_voice_<lang>_<number>.mp3
      train.tsv, dev.tsv, test.tsv     # benchmark splits, all taken from validated
      validated.tsv                    # clips more listeners accepted than rejected
      invalidated.tsv                  # rejected clips: the text does not match
      other.tsv                        # clips without enough votes yet
      reported.tsv, clip_durations.tsv, *_sentences.tsv   # not lists of clips

(https://github.com/common-voice/cv-dataset/tree/main/datasets/scripted-speech)

Without ``subsets`` the recipe takes every **validated** clip once and labels it
with its split: ``custom["subset"]`` is ``train``, ``dev`` or ``test``, or
``validated`` for the clips in no split. Rejected and unreviewed clips have to
be asked for (``subsets: [other]``). When several requested subsets contain the
same clip, it is also taken once, and the split wins over ``validated``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Gender, Recipe
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_DEFAULT_SUBSETS = ("train", "dev", "test", "validated")
# Every clip is in exactly one of these; the splits are drawn from the first.
_REVIEW_STATES = ("validated", "invalidated", "other")

_GENDER_MAP: dict[str, Gender] = {
    "male": "m",  # older releases
    "female": "f",
    "male_masculine": "m",
    "female_feminine": "f",
    "other": "o",
    "intersex": "o",
    "transgender": "o",
    "non-binary": "o",
}


class CommonVoiceRecipe(Recipe):
    name = "commonvoice"

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        corpus = self._corpus_dir(root)
        if not (corpus / "clips").is_dir():
            raise FileNotFoundError(
                f"commonvoice: no clips/ directory in {corpus}. The root must be the directory "
                "of one language, e.g. cv-corpus-17.0-2024-03-15/en."
            )
        names = dict.fromkeys([*_DEFAULT_SUBSETS, *(subsets or [])])
        found = [s for s in names if (corpus / f"{s}.tsv").is_file()]
        picked = self._pick_subsets(subsets, found=found, where=corpus)

        cuts = CutCollector(self.name, ctx)
        seen: set[str] = set()
        # Splits first, so that a clip keeps the more specific of its labels.
        for subset_name in sorted(picked, key=lambda s: s in _REVIEW_STATES):
            for row in self._read_clips(corpus / f"{subset_name}.tsv"):
                clip = row["path"]
                if not clip:
                    cuts.skip("row without path", f"{subset_name}.tsv: {row}")
                    continue
                if clip in seen:
                    continue
                seen.add(clip)
                if not Path(clip).suffix:  # the first releases left it out
                    clip += ".mp3"
                audio_path = corpus / "clips" / clip
                cuts.add(
                    audio_path.stem,
                    audio_path,
                    text=row.get("sentence"),
                    speaker=row.get("client_id"),
                    language=row.get("locale") or None,
                    gender=_GENDER_MAP.get(row.get("gender") or ""),
                    age_range=row.get("age") or None,
                    custom={"subset": subset_name, **self._extras(row)},
                )
        return cuts.finish(corpus)

    @staticmethod
    def _read_clips(tsv: Path) -> list[dict[str, str]]:
        # The files are written without any quoting. Reading them with csv's
        # default would join all rows after a sentence that starts with a
        # quotation mark, up to the next one, into a single sentence.
        with tsv.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
            if "path" not in (reader.fieldnames or []):
                raise ValueError(f"commonvoice: {tsv.name} is not a list of clips (no path column)")
            return list(reader)

    @staticmethod
    def _extras(row: dict[str, str]) -> dict[str, str | int]:
        """Return the columns without a field of their own, if they have a value."""
        extras: dict[str, str | int] = {
            key: int(row[key])
            for key in ("up_votes", "down_votes")
            if (row.get(key) or "").isdigit()
        }
        extras.update(
            {key: row[key] for key in ("accents", "variant", "sentence_domain") if row.get(key)}
        )
        if row.get("accent"):  # name of the accents column before Corpus 17
            extras["accents"] = row["accent"]
        return extras


register_recipe(CommonVoiceRecipe())
