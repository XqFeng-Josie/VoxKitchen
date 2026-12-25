"""What the model-based annotators actually hand to their model.

The models are stubbed, so these run without the heavy extras. The input is a
segment of a longer 44.1 kHz stereo file, which is what a VAD stage emits when
the audio was not resampled first. Each operator must pass its model that
segment only, as mono, at the sample rate the model assumes.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.annotate.emotion_recognize import (
    EmotionRecognizeConfig,
    EmotionRecognizeOperator,
)
from voxkitchen.operators.annotate.faster_whisper_asr import (
    FasterWhisperAsrConfig,
    FasterWhisperAsrOperator,
)
from voxkitchen.operators.annotate.gender_classify import (
    GenderClassifyConfig,
    GenderClassifyOperator,
)
from voxkitchen.operators.annotate.paraformer_asr import (
    ParaformerAsrConfig,
    ParaformerAsrOperator,
)
from voxkitchen.operators.annotate.sensevoice_asr import (
    SenseVoiceAsrConfig,
    SenseVoiceAsrOperator,
)
from voxkitchen.operators.annotate.speaker_embed import (
    SpeakerEmbedConfig,
    SpeakerEmbedOperator,
)
from voxkitchen.operators.annotate.speechbrain_langid import (
    SpeechBrainLangIdConfig,
    SpeechBrainLangIdOperator,
)
from voxkitchen.operators.annotate.wenet_asr import WenetAsrConfig, WenetAsrOperator
from voxkitchen.operators.annotate.whisperx_asr import WhisperxAsrConfig, WhisperxAsrOperator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import recording_from_file

SEGMENT_HZ = 1000  # left channel, inside the cut
OTHER_HZ = 300  # left channel, outside the cut
RIGHT_HZ = 3000


@pytest.fixture
def segment_cut(tmp_path: Path) -> Cut:
    """[1.0 s, 1.5 s) of a 2 s, 44.1 kHz stereo file."""
    sr = 44100
    t = np.arange(2 * sr) / sr
    left = np.where(
        (t >= 1.0) & (t < 1.5),
        np.sin(2 * np.pi * SEGMENT_HZ * t),
        np.sin(2 * np.pi * OTHER_HZ * t),
    )
    right = np.sin(2 * np.pi * RIGHT_HZ * t)
    path = tmp_path / "long.wav"
    sf.write(path, 0.5 * np.column_stack([left, right]), sr)
    rec = recording_from_file(path)
    return Cut(
        id="long__vad1",
        recording_id=rec.id,
        start=1.0,
        duration=0.5,
        recording=rec,
        supervisions=[],
        provenance=Provenance(
            source_cut_id="long",
            generated_by="silero_vad",
            stage_name="vad",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def _dominant_hz(audio: np.ndarray[Any, Any], sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return float(np.fft.rfftfreq(len(audio), 1 / sr)[int(np.argmax(spectrum))])


def _assert_is_segment(audio: Any, sr: int) -> None:
    """``audio``, played at ``sr``, is the cut's half second of the left channel."""
    samples = np.asarray(audio)
    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert len(samples) == pytest.approx(0.5 * sr, abs=2)
    assert _dominant_hz(samples, sr) == pytest.approx(SEGMENT_HZ, abs=5)


class _Heard:
    """Stands in for a model and keeps the audio it was given."""

    audio: Any = None

    # faster-whisper and whisperx
    def transcribe(self, audio: Any, **_kw: Any) -> Any:
        self.audio = audio
        return [], SimpleNamespace(language="en")

    # FunASR
    def generate(self, input: Any, **_kw: Any) -> list[Any]:
        self.audio = input
        return []

    # SpeechBrain
    def classify_batch(self, wavs: Any) -> Any:
        self.audio = wavs.squeeze(0).numpy()
        return None, None, None, ["en: English"]

    def encode_batch(self, wavs: Any) -> Any:
        self.audio = wavs.squeeze(0).numpy()
        return wavs[:, :4]


def _faster_whisper(ctx: Any, heard: _Heard) -> Any:
    op = FasterWhisperAsrOperator(FasterWhisperAsrConfig(), ctx)
    op._model = heard
    return op


def _whisperx_fallback(ctx: Any, heard: _Heard) -> Any:
    op = WhisperxAsrOperator(WhisperxAsrConfig(), ctx)
    op._model, op._has_whisperx = heard, False
    return op


def _whisperx(ctx: Any, heard: _Heard) -> Any:
    op = WhisperxAsrOperator(WhisperxAsrConfig(), ctx)

    def transcribe(audio: Any, **_kw: Any) -> dict[str, Any]:
        heard.audio = audio
        return {"segments": [], "language": "en"}

    op._model, op._has_whisperx = SimpleNamespace(transcribe=transcribe), True
    return op


def _sensevoice(ctx: Any, heard: _Heard) -> Any:
    op = SenseVoiceAsrOperator(SenseVoiceAsrConfig(), ctx)
    op._model = heard
    return op


def _paraformer(ctx: Any, heard: _Heard) -> Any:
    op = ParaformerAsrOperator(ParaformerAsrConfig(), ctx)
    op._model = heard
    return op


def _emotion(ctx: Any, heard: _Heard) -> Any:
    op = EmotionRecognizeOperator(EmotionRecognizeConfig(), ctx)
    op._model = heard
    return op


def _speaker_embed(ctx: Any, heard: _Heard) -> Any:
    pytest.importorskip("torch")
    op = SpeakerEmbedOperator(SpeakerEmbedConfig(), ctx)
    op._model = heard
    return op


def _langid(ctx: Any, heard: _Heard) -> Any:
    pytest.importorskip("torch")
    op = SpeechBrainLangIdOperator(SpeechBrainLangIdConfig(), ctx)
    op._classifier = heard
    return op


def _gender(ctx: Any, heard: _Heard) -> Any:
    pytest.importorskip("torch")
    op = GenderClassifyOperator(GenderClassifyConfig(method="speechbrain"), ctx)
    op._sb_classifier = heard
    return op


@pytest.mark.parametrize(
    "make_op",
    [
        _faster_whisper,
        _whisperx_fallback,
        _whisperx,
        _sensevoice,
        _paraformer,
        _emotion,
        _speaker_embed,
        _langid,
        _gender,
    ],
)
def test_model_hears_the_segment_as_16k_mono(
    make_op: Callable[[Any, _Heard], Any], segment_cut: Cut, make_run_context: Any
) -> None:
    """These models take bare samples and assume 16 kHz, so nothing else can fix the rate."""
    heard = _Heard()
    list(make_op(make_run_context("stage"), heard).process(CutSet([segment_cut])))
    _assert_is_segment(heard.audio, 16000)


def test_resampling_works_without_torchaudio(
    segment_cut: Cut, make_run_context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torchaudio", None)  # makes the import fail
    heard = _Heard()
    list(_faster_whisper(make_run_context("stage"), heard).process(CutSet([segment_cut])))
    _assert_is_segment(heard.audio, 16000)


def test_wespeaker_gets_mono_with_its_sample_rate(segment_cut: Cut, make_run_context: Any) -> None:
    """WeSpeaker resamples itself, but reads dim 0 as the channel."""
    torch = pytest.importorskip("torch")
    seen: dict[str, Any] = {}

    def extract_embedding_from_pcm(pcm: Any, sample_rate: int) -> Any:
        seen.update(pcm=pcm, sample_rate=sample_rate)
        return torch.zeros(4)

    op = SpeakerEmbedOperator(SpeakerEmbedConfig(method="wespeaker"), make_run_context("embed"))
    op._model = SimpleNamespace(extract_embedding_from_pcm=extract_embedding_from_pcm)
    list(op.process(CutSet([segment_cut])))

    assert seen["pcm"].shape[0] == 1
    _assert_is_segment(seen["pcm"][0].numpy(), seen["sample_rate"])


def test_wenet_transcribes_the_segment_not_the_whole_file(
    segment_cut: Cut, make_run_context: Any
) -> None:
    """WeNet only takes a path; the source path holds the whole recording."""
    seen: dict[str, Any] = {}

    def transcribe(wav: str) -> Any:
        audio, sr = sf.read(wav, dtype="float32")
        seen.update(path=wav, audio=audio, sr=sr)
        return SimpleNamespace(text="segment text")

    op = WenetAsrOperator(WenetAsrConfig(), make_run_context("asr"))
    op._decoder = SimpleNamespace(transcribe=transcribe)
    (out,) = op.process(CutSet([segment_cut]))

    _assert_is_segment(seen["audio"], seen["sr"])
    assert not Path(seen["path"]).exists(), "temporary file left behind"
    assert [s.text for s in out.supervisions] == ["segment text"]
    assert (out.supervisions[0].start, out.supervisions[0].duration) == (1.0, 0.5)


def test_ina_segmenter_leaves_no_temporary_files(segment_cut: Cut, make_run_context: Any) -> None:
    seen: list[str] = []

    def segmenter(path: str) -> list[tuple[str, float, float]]:
        seen.append(path)
        audio, sr = sf.read(path, dtype="float32")
        _assert_is_segment(audio, sr)
        return [("female", 0.0, 0.5)]

    op = GenderClassifyOperator(
        GenderClassifyConfig(method="inaspeechsegmenter"), make_run_context("gender")
    )
    op._ina_segmenter = segmenter
    (out,) = op.process(CutSet([segment_cut]))

    assert out.supervisions[0].gender == "f"
    assert not Path(seen[0]).exists(), "temporary file left behind"
