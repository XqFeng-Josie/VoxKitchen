"""NormalizeText operator: clean ASR transcripts before export.

Removes model markup (e.g. SenseVoice ``<|zh|><|HAPPY|>`` tags), collapses
whitespace (e.g. Paraformer's inter-character spaces in CJK), and optionally
lowercases. CPU-only, no models, no audio.
"""

from __future__ import annotations

import re
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.text import CJK_CHARS

_TAG_RE = re.compile(r"<\|[^|>]*\|>")
_WS_RE = re.compile(r"\s+")
# A run of Chinese/Japanese characters separated by single spaces, e.g.
# Paraformer's inter-character spacing. Dashes, quotes and ellipses belong to a
# run too, but other languages use them as well, so they do not make one.
_CJK_RE = re.compile(f"[{CJK_CHARS}]")
_CJK_OR_PUNCT = f"[{CJK_CHARS}\u00b7\u2014\u2018\u2019\u201c\u201d\u2026]"
_CJK_RUN_RE = re.compile(f"{_CJK_OR_PUNCT}(?: ?{_CJK_OR_PUNCT})+")


class NormalizeTextConfig(OperatorConfig):
    strip_tags: bool = True
    collapse_spaces: bool = True
    lowercase: bool = False


def _drop_cjk_spaces(run: re.Match[str]) -> str:
    return run[0].replace(" ", "") if _CJK_RE.search(run[0]) else run[0]


def _normalize(text: str, *, strip_tags: bool, collapse_spaces: bool, lowercase: bool) -> str:
    if strip_tags:
        text = _TAG_RE.sub("", text)
    if collapse_spaces:
        text = _WS_RE.sub(" ", text).strip()
        text = _CJK_RUN_RE.sub(_drop_cjk_spaces, text)
    if lowercase:
        text = text.lower()
    return text


@register_operator
class NormalizeTextOperator(Operator):
    """Normalize ``supervisions[].text`` in place: strip tags, collapse spaces.

    Spaces between Chinese or Japanese characters are removed. Every other
    language, Korean included, keeps one space between words.
    """

    name = "normalize_text"
    config_cls = NormalizeTextConfig
    device = "cpu"
    produces_audio = False
    reads_audio_bytes = False
    reads: ClassVar[list[str]] = ["supervisions.text"]
    writes: ClassVar[list[str]] = ["supervisions.text"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, NormalizeTextConfig)
        out = []
        for cut in cuts:
            new_sups = []
            for s in cut.supervisions:
                if s.text:
                    new_text = _normalize(
                        s.text,
                        strip_tags=self.config.strip_tags,
                        collapse_spaces=self.config.collapse_spaces,
                        lowercase=self.config.lowercase,
                    )
                    new_sups.append(s.model_copy(update={"text": new_text}))
                else:
                    new_sups.append(s)
            out.append(cut.model_copy(update={"supervisions": new_sups}))
        return CutSet(out)
