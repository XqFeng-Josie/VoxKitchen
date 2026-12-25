"""``cut.custom`` fields that stop being true when a cut gets other audio.

Operators copy ``custom`` to the cuts they create, so that fields from the
user's manifest survive. The fields below describe the audio they were computed
from and have to be left behind when that audio changes.
"""

from __future__ import annotations

from typing import Any

from voxkitchen.schema.cut import Cut
from voxkitchen.utils.audio import with_origin

# Computed from the content of the whole cut: wrong for a part of it.
CONTENT_FIELDS = (
    "codec_backend",
    "codec_n_codebooks",
    "codec_sr",
    "codec_tokens",
    "emotion",
    "emotion_label_idx",
    "emotion_model",
    "emotion_scores",
    "forced_align_model",
    "mel_config",
    "mel_path",
    "mel_shape",
    "speaker_embedding",
    "speaker_embedding_dim",
    "speaker_embedding_model",
    "word_alignments",
)

# How the audio came about: still true for a part of it, wrong for new speech.
HISTORY_FIELDS = (
    "noise_file",
    "noise_snr_db",
    "origin_end",
    "origin_start",
    "rir_file",
    "speech_enhance_method",
    "volume_gain_db",
)

# The transcript of the whole recording is not that of a part either.
SEGMENT_DROPS = (*CONTENT_FIELDS, "reference_text")

# Field contract of operators that split a cut and leave labelling to later stages.
SEGMENT_CLEARS = [
    "supervisions.text",
    "supervisions.language",
    "supervisions.speaker",
    "supervisions.gender",
    "metrics.*",
    *(f"custom.{key}" for key in SEGMENT_DROPS),
]

# ``word_alignments`` stay true as long as the speech itself is the same.
_ALTERED_DROPS = tuple(
    key for key in CONTENT_FIELDS if key not in ("word_alignments", "forced_align_model")
)

# Field contract of operators that change how a cut sounds, such as augmentation.
ALTERED_AUDIO_CLEARS = ["metrics.*", *(f"custom.{key}" for key in _ALTERED_DROPS)]


def altered_audio_custom(cut: Cut, *, tempo: float = 1.0) -> dict[str, Any]:
    """Return ``cut.custom`` for a file that holds an altered version of the cut's audio."""
    custom = with_origin(cut, tempo=tempo)
    return {k: v for k, v in custom.items() if k not in _ALTERED_DROPS}


def segment_custom(cut: Cut) -> dict[str, Any]:
    """Return a copy of ``cut.custom`` for a cut that covers a part of ``cut``."""
    return {k: v for k, v in cut.custom.items() if k not in SEGMENT_DROPS}
