"""What the TTS operators say, and what they write next to the new audio.

The engines are stubbed, so these run without the heavy extras.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from voxkitchen.operators.base import Operator
from voxkitchen.operators.synthesize.tts_chattts import TtsChatTTSConfig, TtsChatTTSOperator
from voxkitchen.operators.synthesize.tts_cosyvoice import (
    TtsCosyVoiceConfig,
    TtsCosyVoiceOperator,
)
from voxkitchen.operators.synthesize.tts_fish_speech import (
    TtsFishSpeechConfig,
    TtsFishSpeechOperator,
)
from voxkitchen.operators.synthesize.tts_kokoro import TtsKokoroConfig, TtsKokoroOperator
from voxkitchen.pipeline.preflight import apply_clears, is_satisfied
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import recording_from_file

SPEECH = np.zeros(12000, dtype=np.float32)


def _kokoro(ctx: Any, spoken: list[str], _monkeypatch: Any) -> Operator:
    op = TtsKokoroOperator(TtsKokoroConfig(), ctx)

    def pipeline(text: str, voice: str, speed: float) -> Iterator[tuple[str, str, Any]]:
        spoken.append(text)
        yield text, text, SPEECH

    op._pipeline = pipeline
    return op


def _chattts(ctx: Any, spoken: list[str], _monkeypatch: Any) -> Operator:
    op = TtsChatTTSOperator(TtsChatTTSConfig(), ctx)

    def infer(texts: list[str], **_kw: Any) -> list[Any]:
        spoken.extend(texts)
        return [SPEECH]

    op._spk = None
    op._chat = SimpleNamespace(InferCodeParams=lambda **_kw: None, infer=infer)
    return op


def _cosyvoice(ctx: Any, spoken: list[str], _monkeypatch: Any) -> Operator:
    torch = pytest.importorskip("torch")
    op = TtsCosyVoiceOperator(
        TtsCosyVoiceConfig(mode="cross_lingual", reference_audio="ref.wav"), ctx
    )

    def inference_cross_lingual(text: str, _ref: str, **_kw: Any) -> Iterator[dict[str, Any]]:
        spoken.append(text)
        yield {"tts_speech": torch.zeros(1, 12000)}

    op._model = SimpleNamespace(inference_cross_lingual=inference_cross_lingual)
    op._sample_rate = 24000
    return op


def _fish_speech(ctx: Any, spoken: list[str], monkeypatch: Any) -> Operator:
    op = TtsFishSpeechOperator(TtsFishSpeechConfig(), ctx)

    def infer(text: str) -> Any:
        spoken.append(text)
        return SPEECH

    monkeypatch.setattr(op, "_infer", infer)
    op._sample_rate = 24000
    return op


engines = pytest.mark.parametrize("make_op", [_kokoro, _chattts, _cosyvoice, _fish_speech])
MakeOp = Callable[[Any, list[str], Any], Operator]


def _provenance() -> Provenance:
    return Provenance(
        source_cut_id=None,
        generated_by="fixture",
        stage_name="00_ingest",
        created_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
        pipeline_run_id="run-test",
    )


def _text_cut(**fields: Any) -> Cut:
    """A text-only cut, as a manifest of sentences to synthesize has."""
    return Cut(
        id="line1",
        recording_id="text-line1",
        start=0.0,
        duration=0.0,
        supervisions=[
            Supervision(id="s", recording_id="text-line1", start=0.0, duration=0.0, **fields)
        ],
        custom={"book": "moby-dick"},
        provenance=_provenance(),
    )


def _recorded_cut(path: Path) -> Cut:
    """An annotated segment of a real recording, to be re-voiced."""
    rec = recording_from_file(path)

    def sup(sup_id: str, start: float, duration: float, **fields: Any) -> Supervision:
        return Supervision(id=sup_id, recording_id=rec.id, start=start, duration=duration, **fields)

    return Cut(
        id="rec__vad1",
        recording_id=rec.id,
        start=0.4,
        duration=0.6,
        recording=rec,
        supervisions=[
            sup("rec__asr_0", 0.4, 0.3, text="hello", language="english"),
            sup("rec__asr_1", 0.7, 0.3, text="world", language="english"),
            sup("rec__gender", 0.4, 0.6, gender="m"),
            sup("rec__diarize_0", 0.4, 0.6, speaker="alice"),
        ],
        metrics={"snr": 3.0, "speaker_similarity": 0.9},
        custom={
            "origin_start": 12.0,
            "origin_end": 12.6,
            "word_alignments": [{"text": "hello", "start": 0.0, "end": 0.2}],
            "speaker_embedding": [0.1, 0.2],
            "codec_tokens": [[1, 2]],
            "mel_path": "old.npy",
            "emotion": "sad",
            "book": "moby-dick",
        },
        provenance=_provenance(),
    )


@engines
def test_label_covers_the_new_audio(
    make_op: MakeOp, make_run_context: Any, monkeypatch: Any
) -> None:
    """A text-only cut has 0 s labels; a pack_* or VAD stage needs the real span."""
    op = make_op(make_run_context("tts"), [], monkeypatch)
    cut = _text_cut(text="hello", language="english", speaker="narrator", gender="f")
    (out,) = op.process(CutSet([cut]))

    (sup,) = out.supervisions
    assert (sup.start, sup.duration) == (0.0, out.duration)
    assert out.duration == pytest.approx(0.5, abs=0.01)
    assert sup.recording_id == out.recording_id
    # The manifest's own fields describe the wanted voice, so they stay.
    assert (sup.text, sup.language, sup.speaker, sup.gender) == (
        "hello",
        "english",
        "narrator",
        "f",
    )
    assert out.custom == {"book": "moby-dick"}


@engines
def test_whole_transcript_is_spoken(
    make_op: MakeOp, mono_wav_16k: Path, make_run_context: Any, monkeypatch: Any
) -> None:
    """ASR writes one supervision per segment; speaking only the first loses text."""
    spoken: list[str] = []
    op = make_op(make_run_context("tts"), spoken, monkeypatch)
    (out,) = op.process(CutSet([_recorded_cut(mono_wav_16k)]))

    assert spoken == ["hello world"]
    assert [s.text for s in out.supervisions] == ["hello world"]


@engines
def test_facts_about_the_source_audio_are_not_kept(
    make_op: MakeOp, mono_wav_16k: Path, make_run_context: Any, monkeypatch: Any
) -> None:
    """Another voice speaks now: the old speaker, SNR and alignments are wrong for it."""
    op = make_op(make_run_context("tts"), [], monkeypatch)
    source = _recorded_cut(mono_wav_16k)
    (out,) = op.process(CutSet([source]))

    (sup,) = out.supervisions
    assert (sup.speaker, sup.gender, sup.language) == (None, None, "english")
    assert out.metrics == {}
    assert out.custom == {"book": "moby-dick"}
    # preflight must know, or a later filter on these passes validation and drops everything
    left = apply_clears({"metrics.snr", "custom.word_alignments"}, type(op).clears)
    assert not is_satisfied("metrics.snr", left)
    assert not is_satisfied("custom.word_alignments", left)
    assert source.metrics and "emotion" in source.custom  # input not modified


# --- Kokoro's 510-phoneme limit ---------------------------------------------


def _kokoro_like(text: str, voice: str, speed: float, split_pattern: str = r"\n+") -> Any:
    """KPipeline.__call__ for non-English languages, with 4 phonemes per character.

    It only knows ASCII sentence ends and cuts longer chunks off at 510 phonemes.
    """
    for paragraph in re.split(split_pattern, text.strip()):
        if not paragraph.strip():
            continue
        chunks, current = [], ""
        parts = re.split(r"([.!?]+)", paragraph)
        for i in range(0, len(parts), 2):
            sentence = "".join(parts[i : i + 2])
            if len(current) + len(sentence) <= 400:
                current += sentence
            else:
                chunks += [current] if current else []
                current = sentence
        chunks += [current] if current else []
        for chunk in chunks:
            phonemes = "".join(ch * 4 for ch in chunk)[:510]
            yield chunk, phonemes, np.zeros(len(phonemes) * 10, dtype=np.float32)


def _speak_chinese(text: str, ctx: Any) -> Cut:
    op = TtsKokoroOperator(TtsKokoroConfig(lang_code="z", voice="zf_xiaobei"), ctx)
    op._pipeline = _kokoro_like
    (out,) = op.process(CutSet([_text_cut(text=text, language="chinese")]))
    return out


def test_kokoro_speaks_long_chinese_text_completely(make_run_context: Any) -> None:
    text = "今天天气很好我们一起去公园散步吧。" * 20
    out = _speak_chinese(text, make_run_context("tts"))
    assert out.duration == pytest.approx(len(text) * 40 / 24000, abs=0.01)


def test_kokoro_keeps_closing_punctuation_with_its_sentence(make_run_context: Any) -> None:
    """A chunk of only punctuation would be voiced as a stray noise."""
    chunks: list[str] = []

    def pipeline(text: str, **kwargs: Any) -> Any:
        for chunk, phonemes, audio in _kokoro_like(text, **kwargs):
            chunks.append(chunk)
            yield chunk, phonemes, audio

    config = TtsKokoroConfig(lang_code="z", voice="zf_xiaobei")
    op = TtsKokoroOperator(config, make_run_context("tts"))
    op._pipeline = pipeline
    text = "真的？！他说：“好。”然后走了。"  # noqa: RUF001
    list(op.process(CutSet([_text_cut(text=text)])))
    assert chunks == ["真的？！", "他说：“好。”", "然后走了。"]  # noqa: RUF001


def test_kokoro_refuses_to_cut_a_sentence_short(make_run_context: Any) -> None:
    """No place to split: fail the cut rather than pair full text with partial audio."""
    with pytest.raises(RuntimeError, match="line1"):
        _speak_chinese("好" * 300, make_run_context("tts"))
