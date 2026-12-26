"""CER/WER operator: compute character and word error rates.

Compares ASR hypothesis text (from supervisions) against a reference
text (from cut.custom). Writes ``metrics["cer"]`` and ``metrics["wer"]``.

Text normalization (enabled by default via ``normalize=True``) removes
model-specific tags, collapses whitespace, strips punctuation, and
lowercases — so Paraformer's space-separated output and SenseVoice's
``<|lang|><|emotion|>`` tags do not inflate error rates.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.text import cut_text

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<\|[^|]*\|>")
# One CJK ideograph or kana, or a run of anything else. These scripts are written
# without spaces, so a sentence would otherwise count as a single word.
_CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df"
_CJK_OR_WORD_RE = re.compile(rf"[{_CJK}]|[^{_CJK}]+")


def normalize_text(text: str) -> str:
    """Normalize text for CER/WER comparison.

    Steps applied in order:
    1. Strip model-specific angle-bracket tags (SenseVoice ``<|zh|>`` etc.)
    2. Unicode NFKC normalization (full-width → half-width, etc.)
    3. Remove punctuation and whitespace (character-level CER standard for CJK)
    4. Lowercase
    """
    return "".join(_normalized_words(text))


def _normalized_words(text: str) -> list[str]:
    """Like :func:`normalize_text`, but keep the word boundaries."""
    text = unicodedata.normalize("NFKC", _TAG_RE.sub(" ", text)).lower()
    # Apostrophes belong to the word ("don't"); other punctuation separates words.
    text = re.sub(r"['\u2019]", "", text)
    # \w does not match combining marks, which are the vowels of Hindi, Tamil or Thai.
    return "".join(
        c if c.isalnum() or unicodedata.category(c).startswith("M") else " " for c in text
    ).split()


def _wer_tokens(words: list[str]) -> list[str]:
    """Split words into WER units: Chinese and Japanese count per character."""
    return [token for word in words for token in _CJK_OR_WORD_RE.findall(word)]


class CerWerConfig(OperatorConfig):
    hypothesis_field: str = "text"  # no effect; kept so that existing pipelines still load
    reference_field: str = "reference_text"
    normalize: bool = True  # strip tags/punctuation/spaces before comparison


@register_operator
class CerWerOperator(Operator):
    """Compute CER and WER between ASR output and reference text.

    Reference text is read from ``cut.custom[reference_field]`` (default key:
    ``"reference_text"``). Cuts without a reference are passed through unchanged.

    With ``normalize=True`` (default) both hypothesis and reference are
    normalized before comparison:
    - SenseVoice ``<|zh|><|HAPPY|>…`` tags are stripped
    - Paraformer's inter-character spaces are removed
    - Punctuation is discarded
    - Text is lowercased
    This makes CER directly comparable across different ASR backends.

    CER ignores spaces. WER counts words separated by spaces, and every character
    of Chinese and Japanese text as one word.
    """

    name = "cer_wer"
    config_cls = CerWerConfig
    device = "cpu"
    produces_audio = False
    reads_audio_bytes = False
    reads: ClassVar[list[str]] = ["supervisions.text"]
    optional_reads: ClassVar[list[str]] = ["custom.reference_text"]
    writes: ClassVar[list[str]] = ["metrics.cer", "metrics.wer"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, CerWerConfig)
        out: list[Cut] = []
        for cut in cuts:
            ref = cut.custom.get(self.config.reference_field)
            if ref is None:
                out.append(cut)
                continue

            hyp = cut_text(cut) or ""
            ref_str = str(ref)
            if self.config.normalize:
                hyp_words, ref_words = _normalized_words(hyp), _normalized_words(ref_str)
                hyp, ref_str = "".join(hyp_words), "".join(ref_words)
            else:
                hyp_words, ref_words = hyp.split(), ref_str.split()
            hyp_tokens, ref_tokens = _wer_tokens(hyp_words), _wer_tokens(ref_words)

            cer = _edit_distance(list(hyp), list(ref_str)) / max(len(ref_str), 1)
            wer = _edit_distance(hyp_tokens, ref_tokens) / max(len(ref_tokens), 1)

            metrics = dict(cut.metrics)
            metrics["cer"] = round(min(cer, 1.0), 4)
            metrics["wer"] = round(min(wer, 1.0), 4)
            out.append(cut.model_copy(update={"metrics": metrics}))
        return CutSet(out)


def _edit_distance(hyp: list[str], ref: list[str]) -> int:
    """Levenshtein edit distance between two sequences."""
    n, m = len(hyp), len(ref)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            if hyp[i - 1] == ref[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[m]
