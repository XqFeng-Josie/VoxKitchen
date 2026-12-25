"""How the model-based annotators turn a model's answer into cut fields.

The models are stubbed with the return shapes of the upstream libraries, so
these run without the heavy extras.
"""

from __future__ import annotations

import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.annotate.codec_tokenize import (
    CodecTokenizeConfig,
    CodecTokenizeOperator,
)
from voxkitchen.operators.annotate.emotion_recognize import (
    EmotionRecognizeConfig,
    EmotionRecognizeOperator,
)
from voxkitchen.operators.annotate.forced_align import ForcedAlignConfig, ForcedAlignOperator
from voxkitchen.operators.annotate.gender_classify import (
    GenderClassifyConfig,
    GenderClassifyOperator,
)
from voxkitchen.operators.annotate.paraformer_asr import (
    ParaformerAsrConfig,
    ParaformerAsrOperator,
)
from voxkitchen.operators.annotate.pyannote_diarize import (
    PyannoteDiarizeConfig,
    PyannoteDiarizeOperator,
)
from voxkitchen.operators.annotate.qwen3_asr import Qwen3AsrConfig, Qwen3AsrOperator
from voxkitchen.operators.annotate.speech_enhance import (
    SpeechEnhanceConfig,
    SpeechEnhanceOperator,
)
from voxkitchen.operators.annotate.whisper_openai_asr import (
    WhisperOpenaiAsrConfig,
    WhisperOpenaiAsrOperator,
)
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import load_audio_for_cut, recording_from_file


def _cut(
    path: Path,
    *,
    cut_id: str = "c0",
    start: float = 0.0,
    duration: float | None = None,
    supervisions: list[Supervision] | None = None,
) -> Cut:
    rec = recording_from_file(path)
    return Cut(
        id=cut_id,
        recording_id=rec.id,
        start=start,
        duration=rec.duration if duration is None else duration,
        recording=rec,
        supervisions=supervisions or [],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def _sup(sup_id: str, start: float, duration: float, **fields: Any) -> Supervision:
    return Supervision(id=sup_id, recording_id="mono_16k", start=start, duration=duration, **fields)


# --- emotion_recognize ------------------------------------------------------

# tokens.txt of iic/emotion2vec_plus_*, in the order the model returns them.
EMOTION2VEC_LABELS = [
    "生气/angry",
    "厌恶/disgusted",
    "恐惧/fearful",
    "开心/happy",
    "中立/neutral",
    "其他/other",
    "难过/sad",
    "吃惊/surprised",
    "<unk>",
]


def _recognize(labels: list[str], scores: list[float], path: Path, ctx: Any) -> dict[str, Any]:
    op = EmotionRecognizeOperator(EmotionRecognizeConfig(), ctx)
    op._model = SimpleNamespace(
        generate=lambda **_kw: [{"key": "a", "labels": labels, "scores": scores}]
    )
    (out,) = op.process(CutSet([_cut(path)]))
    return out.custom


def test_emotion_is_the_best_scoring_label(mono_wav_16k: Path, make_run_context: Any) -> None:
    """emotion2vec returns every label in a fixed order, not best first."""
    scores = [0.01, 0.01, 0.01, 0.05, 0.1, 0.01, 0.8, 0.005, 0.005]
    custom = _recognize(EMOTION2VEC_LABELS, scores, mono_wav_16k, make_run_context("emo"))

    assert custom["emotion"] == "sad"
    assert custom["emotion_label_idx"] == 6
    assert custom["emotion_scores"]["sad"] == 0.8
    assert custom["emotion_scores"]["unknown"] == 0.005


def test_emotion_scores_follow_the_label_names(mono_wav_16k: Path, make_run_context: Any) -> None:
    """Checkpoints with fewer classes shift the positions, so match by name."""
    labels = ["生气/angry", "开心/happy", "中立/neutral", "难过/sad"]
    custom = _recognize(labels, [0.1, 0.7, 0.1, 0.1], mono_wav_16k, make_run_context("emo"))

    assert custom["emotion"] == "happy"
    assert custom["emotion_scores"] == {"angry": 0.1, "happy": 0.7, "neutral": 0.1, "sad": 0.1}


# --- ASR timestamps and text ------------------------------------------------


def test_paraformer_times_are_in_the_recording(mono_wav_16k: Path, make_run_context: Any) -> None:
    op = ParaformerAsrOperator(ParaformerAsrConfig(), make_run_context("asr"))
    op._model = SimpleNamespace(
        generate=lambda **_kw: [{"text": "你 好", "timestamp": [[50, 150], [150, 300]]}]
    )
    (out,) = op.process(CutSet([_cut(mono_wav_16k, start=0.5, duration=0.4)]))

    (sup,) = out.supervisions
    assert sup.start == pytest.approx(0.55)
    assert sup.duration == pytest.approx(0.25)


def test_whisper_drops_segments_without_text(mono_wav_16k: Path, make_run_context: Any) -> None:
    """whisper blanks instantaneous segments but still returns them."""
    op = WhisperOpenaiAsrOperator(WhisperOpenaiAsrConfig(), make_run_context("asr"))
    op._fp16 = False
    op._model = SimpleNamespace(
        transcribe=lambda *_a, **_kw: {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 0.0, "text": ""},
                {"start": 0.0, "end": 0.9, "text": " hello"},
            ],
        }
    )
    (out,) = op.process(CutSet([_cut(mono_wav_16k)]))
    assert [s.text for s in out.supervisions] == ["hello"]


def test_qwen3_declares_the_alignments_it_writes(mono_wav_16k: Path, make_run_context: Any) -> None:
    op = Qwen3AsrOperator(Qwen3AsrConfig(return_timestamps=True), make_run_context("asr"))
    word = SimpleNamespace(text="hi", start_time=0.1, end_time=0.2)
    op._model = SimpleNamespace(
        transcribe=lambda **_kw: [
            SimpleNamespace(text="hi", language="English", time_stamps=[word])
        ]
    )
    (out,) = op.process(CutSet([_cut(mono_wav_16k)]))
    assert {f"custom.{key}" for key in out.custom} <= set(Qwen3AsrOperator.writes)


# --- pyannote_diarize -------------------------------------------------------


def test_diarization_labels_do_not_merge_different_cuts(
    mono_wav_16k: Path, make_run_context: Any
) -> None:
    """pyannote numbers speakers from 00 again on every call."""

    class _Annotation:
        def itertracks(self, yield_label: bool) -> Any:
            assert yield_label
            yield SimpleNamespace(start=0.0, end=0.2), "A", "SPEAKER_00"
            yield SimpleNamespace(start=0.2, end=0.4), "B", "SPEAKER_01"
            yield SimpleNamespace(start=0.4, end=0.5), "C", "SPEAKER_00"

    pytest.importorskip("torch")
    op = PyannoteDiarizeOperator(PyannoteDiarizeConfig(), make_run_context("diarize"))
    op._pipeline = lambda _audio, **_kw: _Annotation()
    cuts = [_cut(mono_wav_16k, cut_id="a"), _cut(mono_wav_16k, cut_id="b")]
    first, second = ([s.speaker for s in out.supervisions] for out in op.process(CutSet(cuts)))

    assert first[0] == first[2] != first[1]
    assert not set(first) & set(second)


# --- forced_align -----------------------------------------------------------


def _align(cut: Cut, ctx: Any, **config: Any) -> dict[str, Any]:
    """Run forced_align and return what the aligner received."""
    seen: dict[str, Any] = {}

    def align(audio: Any, text: str, language: str) -> Any:
        seen.update(audio=audio, text=text, language=language)
        return [[SimpleNamespace(text="x", start_time=0.0, end_time=0.1)]]

    op = ForcedAlignOperator(ForcedAlignConfig(**config), ctx)
    op._aligner = SimpleNamespace(align=align)
    list(op.process(CutSet([cut])))
    return seen


def test_forced_align_uses_every_asr_segment(mono_wav_16k: Path, make_run_context: Any) -> None:
    """faster-whisper and whisper write one supervision per segment."""
    cut = _cut(
        mono_wav_16k,
        supervisions=[
            _sup("c0__lang", 0.0, 1.0, language="english"),
            _sup("c0__asr_0", 0.0, 0.4, text="hello there"),
            _sup("c0__asr_1", 0.4, 0.6, text="general kenobi"),
        ],
    )
    seen = _align(cut, make_run_context("align"), language="English")
    assert seen["text"] == "hello there general kenobi"


def test_word_alignments_count_from_the_cut(mono_wav_16k: Path, make_run_context: Any) -> None:
    """Unlike supervisions, so they stay valid when the cut moves to its own file."""
    cut = _cut(mono_wav_16k, start=0.5, duration=0.4, supervisions=[_sup("s", 0.5, 0.4, text="hi")])
    op = ForcedAlignOperator(ForcedAlignConfig(), make_run_context("align"))
    word = SimpleNamespace(text="hi", start_time=0.1, end_time=0.2)
    op._aligner = SimpleNamespace(align=lambda **_kw: [[word]])
    (out,) = op.process(CutSet([cut]))
    assert out.custom["word_alignments"] == [{"text": "hi", "start": 0.1, "end": 0.2}]


def test_forced_align_joins_chinese_without_spaces(
    mono_wav_16k: Path, make_run_context: Any
) -> None:
    cut = _cut(
        mono_wav_16k,
        supervisions=[
            _sup("c0__asr_0", 0.0, 0.4, text="今天天气"),
            _sup("c0__asr_1", 0.4, 0.6, text="很好"),
        ],
    )
    assert _align(cut, make_run_context("align"))["text"] == "今天天气很好"


def test_forced_align_does_not_mix_two_transcripts(
    mono_wav_16k: Path, make_run_context: Any
) -> None:
    """A reference and an ASR result say the same thing twice; keep the first."""
    cut = _cut(
        mono_wav_16k,
        supervisions=[
            _sup("c0__reference", 0.0, 1.0, text="hello world"),
            _sup("c0__asr_0", 0.0, 0.4, text="hallo"),
            _sup("c0__asr_1", 0.4, 0.6, text="word"),
        ],
    )
    assert _align(cut, make_run_context("align"))["text"] == "hello world"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("ja", "Japanese"), ("ko", "Korean"), ("Chinese", "Chinese"), ("Klingon", "Klingon")],
)
def test_forced_align_passes_full_language_names(
    configured: str, expected: str, mono_wav_16k: Path, make_run_context: Any
) -> None:
    """The aligner picks its tokenizer by comparing with "japanese" and "korean"."""
    cut = _cut(mono_wav_16k, supervisions=[_sup("s", 0.0, 1.0, text="テスト")])
    seen = _align(cut, make_run_context("align"), language=configured)
    assert seen["language"] == expected


# --- gender_classify --------------------------------------------------------


def test_speechbrain_gender_rejects_the_speaker_id_model(
    monkeypatch: pytest.MonkeyPatch, make_run_context: Any
) -> None:
    """The default checkpoint names speakers, so every cut came out as "o"."""
    classifiers = types.ModuleType("speechbrain.inference.classifiers")
    classifiers.EncoderClassifier = SimpleNamespace(  # type: ignore[attr-defined]
        from_hparams=lambda **_kw: object()
    )
    monkeypatch.setitem(sys.modules, "speechbrain", types.ModuleType("speechbrain"))
    monkeypatch.setitem(
        sys.modules, "speechbrain.inference", types.ModuleType("speechbrain.inference")
    )
    monkeypatch.setitem(sys.modules, "speechbrain.inference.classifiers", classifiers)

    ctx = make_run_context("gender")
    with pytest.raises(ValueError, match="speechbrain_model"):
        GenderClassifyOperator(GenderClassifyConfig(method="speechbrain"), ctx).setup()

    pytest.importorskip("torch")
    config = GenderClassifyConfig(method="speechbrain", speechbrain_model="me/real-gender-model")
    GenderClassifyOperator(config, ctx).setup()


# --- codec_tokenize ---------------------------------------------------------


def _encodec_stub(channels: int, seen: dict[str, Any]) -> Any:
    torch = pytest.importorskip("torch")

    def encode(x: Any) -> Any:
        assert x.dim() == 3  # upstream asserts the same
        assert x.shape[1] == channels
        seen["wav"] = x
        return [(torch.zeros((1, 2, 5), dtype=torch.long), None)]

    return SimpleNamespace(channels=channels, encode=encode)


@pytest.mark.parametrize(("channels", "codec_sr"), [(1, 24000), (2, 48000)])
def test_encodec_gets_its_channel_count(
    channels: int, codec_sr: int, stereo_wav_44k: Path, make_run_context: Any
) -> None:
    """Stereo files and the stereo 48 kHz model both used to fail on shape."""
    seen: dict[str, Any] = {}
    op = CodecTokenizeOperator(CodecTokenizeConfig(), make_run_context("codec"))
    op._model, op._codec_sr = _encodec_stub(channels, seen), codec_sr
    (out,) = op.process(CutSet([_cut(stereo_wav_44k)]))

    assert seen["wav"].shape[-1] == pytest.approx(codec_sr, abs=2)
    assert out.custom["codec_n_codebooks"] == 2


def test_dac_gets_mono(stereo_wav_44k: Path, make_run_context: Any) -> None:
    torch = pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def encode(x: Any) -> Any:
        seen["wav"] = x
        return None, torch.zeros((1, 9, 5), dtype=torch.long), None, None, None

    op = CodecTokenizeOperator(CodecTokenizeConfig(backend="dac"), make_run_context("codec"))
    op._model = SimpleNamespace(preprocess=lambda wav, _sr: wav, encode=encode)
    op._codec_sr = 44100
    list(op.process(CutSet([_cut(stereo_wav_44k)])))
    assert tuple(seen["wav"].shape) == (1, 1, 44100)


def test_encodec_rejects_unknown_model(
    monkeypatch: pytest.MonkeyPatch, make_run_context: Any
) -> None:
    """A typo must not silently produce 24 kHz tokens."""
    model = types.ModuleType("encodec.model")
    stub = SimpleNamespace(set_target_bandwidth=lambda _bw: None, eval=lambda: None)
    model.EncodecModel = SimpleNamespace(  # type: ignore[attr-defined]
        encodec_model_24khz=lambda: stub, encodec_model_48khz=lambda: stub
    )
    monkeypatch.setitem(sys.modules, "encodec", types.ModuleType("encodec"))
    monkeypatch.setitem(sys.modules, "encodec.model", model)

    ctx = make_run_context("codec")
    with pytest.raises(ValueError, match="encodec_48k"):
        CodecTokenizeOperator(CodecTokenizeConfig(model="encodec_48k"), ctx).setup()
    CodecTokenizeOperator(CodecTokenizeConfig(model="encodec_48khz"), ctx).setup()


# --- speech_enhance ---------------------------------------------------------


def _enhance(
    cuts: list[Cut], ctx: Any, monkeypatch: pytest.MonkeyPatch, *, aggressiveness: float = 0.5
) -> tuple[list[Cut], list[Any]]:
    """Run speech_enhance with a "denoiser" that halves the audio."""
    pytest.importorskip("torch")
    seen: list[Any] = []

    def enhance(_model: Any, _state: Any, audio: Any, atten_lim_db: float) -> Any:
        seen.append(SimpleNamespace(audio=audio, atten_lim_db=atten_lim_db))
        return audio * 0.5

    module = types.ModuleType("df.enhance")
    module.enhance = enhance  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "df", types.ModuleType("df"))
    monkeypatch.setitem(sys.modules, "df.enhance", module)

    op = SpeechEnhanceOperator(SpeechEnhanceConfig(aggressiveness=aggressiveness), ctx)
    op._model = op._df_state = None
    return list(op.process(CutSet(cuts))), seen


def test_enhance_zero_aggressiveness_leaves_the_audio_alone(
    mono_wav_16k: Path, make_run_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DeepFilterNet reads a 0 dB limit as "no limit": the strongest denoising."""
    cut = _cut(mono_wav_16k)
    (out,), _ = _enhance([cut], make_run_context("enh"), monkeypatch, aggressiveness=0.0)
    np.testing.assert_allclose(load_audio_for_cut(out)[0], load_audio_for_cut(cut)[0], atol=1e-3)


def test_enhance_keeps_stereo(
    stereo_wav_44k: Path, make_run_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = _cut(stereo_wav_44k)
    (out,), seen = _enhance([cut], make_run_context("enh"), monkeypatch)

    assert tuple(seen[0].audio.shape) == (2, 48000)  # DeepFilterNet wants [C, T]
    before, after = load_audio_for_cut(cut)[0], load_audio_for_cut(out)[0]
    assert after.shape == before.shape
    # Away from the resampler's edges, each channel is its own half-volume copy.
    np.testing.assert_allclose(after[2000:-2000], before[2000:-2000] * 0.5, atol=2e-3)


def test_enhance_moves_supervisions_to_the_new_file(
    mono_wav_16k: Path, make_run_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new file starts at 0 s, so labels must move with the audio."""
    cuts = [
        _cut(
            mono_wav_16k,
            cut_id=cut_id,
            start=start,
            duration=0.4,
            supervisions=[_sup(f"{cut_id}__asr_0", start + 0.1, 0.2, text="hi")],
        )
        for cut_id, start in (("a", 0.0), ("b", 0.5))
    ]
    out, _ = _enhance(cuts, make_run_context("enh"), monkeypatch)

    for cut in out:
        (sup,) = cut.supervisions
        assert sup.start == pytest.approx(0.1)
        assert sup.duration == 0.2
        assert sup.recording_id == cut.recording_id
    assert out[0].recording_id != out[1].recording_id  # two different files


def test_enhanced_files_are_readable(
    mono_wav_16k: Path, make_run_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    (out,), _ = _enhance([_cut(mono_wav_16k)], make_run_context("enh"), monkeypatch)
    assert out.recording is not None
    assert sf.info(out.recording.sources[0].source).samplerate == 16000
