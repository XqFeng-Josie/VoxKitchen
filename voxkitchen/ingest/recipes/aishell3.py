"""AISHELL-3 recipe: parse a local AISHELL-3 directory into a CutSet.

AISHELL-3 is a multi-speaker Mandarin TTS corpus: 218 speakers across
roughly 85 hours / 88k utterances of clean studio recordings. Distinct
from AISHELL-1 (read ASR, single channel) — AISHELL-3 is purpose-built
for TTS and voice cloning research.

Directory layout produced by extracting ``data_aishell3.tgz`` from
OpenSLR resource 93. The real tarball extracts **flat** into the
current directory — there is no ``data_aishell3/`` wrapper, despite
the archive name suggesting otherwise::

    <extract_root>/
      spk-info.txt              # voice-file name; age group; gender; accent
                                # (header lines start with ``#``)
      ReadMe.txt
      ChangeLog
      phone_set.txt
      train/
        wav/
          SSB0005/SSB00050001.wav
          SSB0005/SSB00050002.wav
          ...
        content.txt             # utt_id<TAB>char1 pinyin1 char2 pinyin2 ...
        label_train-set.txt
      test/
        wav/
          SSBNNNN/SSBNNNNNNNN.wav
          ...
        content.txt

For backward compatibility with users who unpacked the archive into a
``data_aishell3/`` subdirectory by hand, the recipe also accepts that
layout transparently.

Each row of ``content.txt`` interleaves a Mandarin character with its
pinyin token, e.g. ``SSB00050001.wav<TAB>请 qing3 选 xuan3 ...``.
The recipe peels the characters off as the supervision text and stores
the pinyin sequence in ``cut.custom["pinyin"]`` for downstream operators
that want phonetic input (e.g. CosyVoice zero-shot).

Speaker IDs are taken from the directory name (``SSB0005`` →
``SSB0005``); gender is enriched from ``spk-info.txt`` when present
and normalized from ``male`` / ``female`` to the schema's ``m`` / ``f``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from voxkitchen.ingest.recipes import register_recipe
from voxkitchen.ingest.recipes.base import CutCollector, Recipe, find_files
from voxkitchen.schema.cutset import CutSet

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

_SUBSETS = ("train", "test")
_LANGUAGE = "zh"


class Aishell3Recipe(Recipe):
    """Parse AISHELL-3 into a CutSet."""

    name = "aishell3"
    download_urls = {
        "data_aishell3": [
            "https://www.openslr.org/resources/93/data_aishell3.tgz",
        ],
    }
    # HEAD-probed Content-Length (2026-05); 17.75 GB compressed.
    download_sizes = {
        "data_aishell3": 19_057_141_777,
    }

    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        # The real OpenSLR/93 tarball extracts FLAT into <root>/ — see the
        # module docstring. The probe for ``<root>/data_aishell3/`` is a
        # back-compat affordance for users who manually unpacked into a
        # subdirectory of that name.
        corpus = self._corpus_dir(root, "data_aishell3")
        spk_gender = self._parse_speaker_info(corpus / "spk-info.txt")

        found = [s for s in _SUBSETS if (corpus / s / "wav").is_dir()]
        cuts = CutCollector(self.name, ctx)
        for subset_name in self._pick_subsets(subsets, known=_SUBSETS, found=found, where=corpus):
            transcripts = self._parse_content(corpus / subset_name / "content.txt")
            for audio_path in find_files(corpus / subset_name / "wav", "*.wav"):
                entry = transcripts.get(audio_path.name)  # transcripts are keyed by filename
                if entry is None:
                    cuts.skip("no transcript", audio_path)
                    continue
                text, pinyin = entry
                speaker = audio_path.parent.name
                custom = {"subset": subset_name}
                if pinyin:
                    custom["pinyin"] = pinyin
                cuts.add(
                    audio_path.stem,
                    audio_path,
                    text=text,
                    speaker=speaker,
                    language=_LANGUAGE,
                    gender=spk_gender.get(speaker),
                    custom=custom,
                )
        return cuts.finish(corpus)

    @staticmethod
    def _parse_content(path: Path) -> dict[str, tuple[str, str]]:
        """Return ``{wav_filename: (characters, pinyin)}`` from content.txt.

        Each row looks like ``SSB00050001.wav<TAB>请 qing3 选 xuan3 ...``.
        We split on whitespace after the tab and take every even index as
        the character and every odd index as the pinyin token.
        """
        if not path.is_file():
            raise FileNotFoundError(f"aishell3: transcript file not found: {path}")
        result: dict[str, tuple[str, str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "\t" not in line:
                continue
            wav_name, body = line.split("\t", 1)
            tokens = body.split()
            chars = "".join(tokens[0::2])
            pinyin = " ".join(tokens[1::2])
            result[wav_name] = (chars, pinyin)
        return result

    @staticmethod
    def _parse_speaker_info(path: Path) -> dict[str, Literal["m", "f"]]:
        """Return ``{speaker_id: gender}`` from spk-info.txt when present.

        File is tab-separated; the gender column uses ``male`` / ``female``
        — we map to the schema's compact codes ``m`` / ``f``. Missing or
        unparseable rows are silently skipped. The return type uses the
        same ``Literal`` shape as ``Supervision.gender`` so the value can
        be passed through without a runtime cast.
        """
        if not path.is_file():
            return {}
        result: dict[str, Literal["m", "f"]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                # Some releases use space separation; fall back.
                parts = line.split()
            if len(parts) < 3:
                continue
            spk = parts[0]
            raw_gender = parts[2].lower()
            if raw_gender.startswith("m"):
                result[spk] = "m"
            elif raw_gender.startswith("f"):
                result[spk] = "f"
        return result


register_recipe(Aishell3Recipe())
