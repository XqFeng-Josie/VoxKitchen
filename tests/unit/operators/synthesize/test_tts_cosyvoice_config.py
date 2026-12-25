"""Config-only tests for tts_cosyvoice that run without the cosyvoice package.

The main test_tts_cosyvoice.py skips the whole module when cosyvoice isn't
importable (it's a Docker-only dep), so it can't guard the config defaults in
CI. These tests import only the pydantic Config (cosyvoice is lazy-imported
inside the operator's setup()), so they run everywhere.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from voxkitchen.operators.synthesize.tts_cosyvoice import TtsCosyVoiceConfig


def test_default_model_id_is_the_live_modelscope_repo() -> None:
    """The default model_id must point at a modelscope repo that exists.

    Regression guard for 2026-06-05: the old default `FunAudioLLM/CosyVoice2-0.5B`
    was removed from modelscope (404 on both .cn and .ai endpoints), making the
    operator fail at setup() for anyone relying on the default. The weights moved
    under the `iic` org.
    """
    config = TtsCosyVoiceConfig(mode="cross_lingual", reference_audio="ref.wav")
    assert config.model_id == "iic/CosyVoice2-0.5B", (
        "CosyVoice2 weights live under the `iic` modelscope org; if this default "
        "changes, confirm the new repo actually exists on modelscope (the old "
        "FunAudioLLM/... repo 404s)."
    )


def test_zero_shot_is_the_default_mode() -> None:
    cfg = TtsCosyVoiceConfig(reference_audio="ref.wav", reference_text="hello")
    assert cfg.mode == "zero_shot"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, "needs reference_audio"),
        ({"reference_audio": "ref.wav"}, "needs reference_text"),
        ({"mode": "cross_lingual"}, "needs reference_audio"),
        ({"mode": "sft", "spk_id": "default"}, "has no built-in voices"),
        ({"mode": "sft", "model_id": "iic/CosyVoice-300M-SFT"}, "needs spk_id"),
    ],
)
def test_a_missing_voice_is_reported_before_the_run(args: dict[str, str], message: str) -> None:
    """Regression: the defaults were a voice that the default model does not have.

    It failed with ``KeyError: 'default'`` on the first cut.
    """
    with pytest.raises(ValidationError, match=message):
        TtsCosyVoiceConfig(**args)
