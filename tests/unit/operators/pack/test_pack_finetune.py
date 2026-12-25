"""pack_finetune: each export is read back by the rule of the project it is for.

The ``_read_*`` functions repeat the lines with which each project parses its
training data (sources in the operator's module docstring).
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from voxkitchen.operators.pack.pack_finetune import _TARGETS, PackFinetuneConfig
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import recording_from_file

SR = 24000
PROVENANCE = Provenance(
    source_cut_id=None,
    generated_by="fixture",
    stage_name="00_vad",
    created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
    pipeline_run_id="run-test",
)
Export = Callable[..., Path]
Rows = dict[str, tuple[Path, str]]  # name -> audio file, text


@pytest.fixture(autouse=True)
def _outside_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VKIT_ENV", raising=False)
    monkeypatch.delenv("VKIT_HOST_PATHS", raising=False)


@pytest.fixture
def make_cut(tmp_path: Path) -> Callable[..., Cut]:
    """Cuts of 1 s, one after the other, of a recording whose samples show their position."""
    count = 0

    def _make(
        text: str | None = "hello",
        *,
        id: str | None = None,
        speaker: str | None = "ann",
        language: str | None = "en",
        sr: int = SR,
        channels: int = 1,
        subtype: str = "PCM_16",
        peak: float = 0.9,
        duration: float = 1.0,
    ) -> Cut:
        nonlocal count
        path = tmp_path / f"long_{sr}_{channels}_{subtype}_{peak}.wav"
        if not path.exists():
            ramp = np.linspace(-peak, peak, 40 * sr, dtype=np.float32)
            sf.write(path, np.stack([ramp] * channels, axis=1), sr, subtype=subtype)
        rec = recording_from_file(path)
        start, count = float(count), count + 1
        supervision = Supervision(
            id="s",
            recording_id=rec.id,
            start=start,
            duration=duration,
            text=text,
            speaker=speaker,
            language=language,
        )
        return Cut(
            id=id or f"cut{count}",
            recording_id=rec.id,
            start=start,
            duration=duration,
            recording=rec,
            supervisions=[supervision],
            provenance=PROVENANCE,
        )

    return _make


@pytest.fixture
def export(tmp_path: Path, make_run_context: Callable[..., Any]) -> Export:
    def _export(target: str, cuts: list[Cut], **args: Any) -> Path:
        out = Path(args.setdefault("output_dir", str(tmp_path / "out")))
        op_cls = get_operator("pack_finetune")
        config = op_cls.config_cls.model_validate({"target": target, **args})
        op = op_cls(config, make_run_context("pack"))
        op.setup()
        assert list(op.process(CutSet(cuts))) == cuts
        op.teardown()
        return out

    return _export


def _read_f5_tts(out: Path) -> Rows:
    with open(out / "metadata.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter="|")
        assert next(reader) == ["audio_file", "text"]
        rows = [(Path(row[0].strip()), row[1].strip()) for row in reader if len(row) >= 2]
    assert all(audio.is_absolute() for audio, _ in rows)
    return {audio.stem: (audio, text) for audio, text in rows}


def _read_gpt_sovits(out: Path) -> Rows:
    rows = {}
    for line in (out / "train.list").read_text(encoding="utf8").strip("\n").split("\n"):
        audio, _speaker, language, text = line.split("|")
        assert language in {"zh", "ja", "en", "ko", "yue"}
        rows[Path(audio).stem] = (Path(audio), text)
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _read_qwen3_tts(out: Path) -> Rows:
    rows = _read_jsonl(out / "train_raw.jsonl")
    # Mel spectrograms of the references are concatenated: they need one length.
    assert {row["ref_audio"] for row in rows} == {str(out / "ref.wav")}
    assert sf.info(out / "ref.wav").samplerate == 24000
    return {Path(row["audio"]).stem: (Path(row["audio"]), row["text"]) for row in rows}


def _read_qwen3_asr(out: Path) -> Rows:
    rows = {}
    for row in _read_jsonl(out / "train.jsonl"):
        meta, text = row["text"].split("<asr_text>", 1)
        assert meta == "language English"
        rows[Path(row["audio"]).stem] = (Path(row["audio"]), text)
    return rows


def _read_voxcpm(out: Path) -> Rows:
    rows = {}
    for row in _read_jsonl(out / "train.jsonl"):
        assert row["duration"] == pytest.approx(sf.info(row["audio"]).duration, abs=1e-3)
        rows[Path(row["audio"]).stem] = (Path(row["audio"]), row["text"])
    return rows


def _read_cosyvoice(out: Path) -> Rows:
    tables: dict[str, dict[str, str]] = {}
    for name in ("wav.scp", "text", "utt2spk", "instruct"):
        tables[name] = {}
        for line in (out / name).read_text(encoding="utf-8").splitlines():
            parts = line.replace("\n", "").split()
            tables[name][parts[0]] = " ".join(parts[1:])
    assert len({tuple(table) for table in tables.values()}) == 1
    spk2utt = {}
    for line in (out / "spk2utt").read_text(encoding="utf-8").splitlines():
        spk2utt.update(dict.fromkeys(line.split()[1:], line.split()[0]))
    assert spk2utt == tables["utt2spk"]
    return {utt: (Path(wav), tables["text"][utt]) for utt, wav in tables["wav.scp"].items()}


def _read_piper(out: Path) -> Rows:
    with open(out / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="|"))
    return {Path(row[0]).stem: (out / "wavs" / row[0], row[-1]) for row in rows}


def _read_ljspeech(out: Path) -> Rows:
    rows = {}
    with open(out / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            cols = line.split("|")
            rows[cols[0]] = (out / "wavs" / (cols[0] + ".wav"), cols[2].rstrip("\n"))
    return rows


READERS: dict[str, Callable[[Path], Rows]] = {
    "f5-tts": _read_f5_tts,
    "gpt-sovits": _read_gpt_sovits,
    "qwen3-tts": _read_qwen3_tts,
    "qwen3-asr": _read_qwen3_asr,
    "voxcpm": _read_voxcpm,
    "cosyvoice": _read_cosyvoice,
    "piper": _read_piper,
    "ljspeech": _read_ljspeech,
}
all_targets = pytest.mark.parametrize("target", sorted(READERS))


def _rate(target: str) -> int:
    return 22050 if target == "ljspeech" else SR


def test_every_target_is_tested() -> None:
    assert set(READERS) == set(_TARGETS)
    options = PackFinetuneConfig.model_json_schema()["properties"]["target"]["enum"]
    assert set(options) == set(_TARGETS)


@all_targets
def test_rows_have_the_text_and_audio_of_their_cut(
    target: str, make_cut: Callable[..., Cut], export: Export
) -> None:
    texts = ['"Hi," she said', "他说：\n你好\t吧", "  naïve – café  ", "plain"]  # noqa: RUF001
    cuts = [make_cut(text, sr=_rate(target)) for text in texts]
    rows = READERS[target](export(target, cuts))

    assert list(rows) == [cut.id for cut in cuts]
    for cut, text in zip(cuts, texts, strict=True):
        audio, written = rows[cut.id]
        assert written == " ".join(text.split())
        assert cut.recording is not None
        start = int(cut.start) * _rate(target)
        source, _ = sf.read(cut.recording.sources[0].source, dtype="int16")
        got, sr = sf.read(audio, dtype="int16")
        assert sr == _rate(target)
        np.testing.assert_array_equal(got, source[start : start + _rate(target)])


@all_targets
def test_all_asr_segments_of_a_cut_are_written(
    target: str, make_cut: Callable[..., Cut], export: Export
) -> None:
    cut = make_cut(sr=_rate(target))
    first = cut.supervisions[0]
    segments = [
        first.model_copy(update={"id": "cut_asr_0", "text": " First part.", "duration": 0.5}),
        first.model_copy(update={"id": "cut_asr_1", "text": " Second part.", "start": 0.5}),
    ]
    cut = cut.model_copy(update={"supervisions": segments})
    assert READERS[target](export(target, [cut]))[cut.id][1] == "First part. Second part."


@all_targets
def test_delimiter_in_text_is_never_misread(
    target: str,
    make_cut: Callable[..., Cut],
    export: Export,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cuts = [make_cut("either|or", sr=_rate(target)), make_cut("fine", sr=_rate(target))]
    rows = READERS[target](export(target, cuts))
    if target in {"gpt-sovits", "ljspeech"}:
        assert list(rows) == [cuts[1].id]
        assert "left out 1 of 2 cuts: text contains '|'" in caplog.text
    else:
        assert rows[cuts[0].id][1] == "either|or"


@all_targets
def test_cuts_without_text_are_counted(
    target: str,
    make_cut: Callable[..., Cut],
    export: Export,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cuts = [make_cut(text, sr=_rate(target)) for text in (None, " \n", "ok")]
    out = export(target, cuts)
    assert list(READERS[target](out)) == [cuts[2].id]
    assert [p.stem for p in (out / "wavs").iterdir()] == [cuts[2].id]
    assert "left out 2 of 3 cuts: no text" in caplog.text


def test_nothing_exportable_raises_with_every_reason_and_writes_nothing(
    make_cut: Callable[..., Cut], export: Export, tmp_path: Path
) -> None:
    cuts = [make_cut(None), make_cut(language="fr"), make_cut(language=None)]
    with pytest.raises(ValueError, match=r"none of the 3 cuts.*no text.*'fr'.*no language label"):
        export("gpt-sovits", cuts)
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="the input is empty"):
        export("f5-tts", [])


# --- languages and speakers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "code"), [("zh", "zh"), ("Chinese", "zh"), ("yue", "yue"), ("en-US", "en")]
)
def test_gpt_sovits_language_codes(
    label: str, code: str, make_cut: Callable[..., Cut], export: Export
) -> None:
    out = export("gpt-sovits", [make_cut(language=label)])
    assert (out / "train.list").read_text().split("|")[2] == code


def test_gpt_sovits_leaves_out_other_languages(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    cuts = [make_cut(language="fr"), make_cut(language="ja")]
    assert list(_read_gpt_sovits(export("gpt-sovits", cuts))) == [cuts[1].id]
    assert "language 'fr' is not one of zh, ja, en, ko, yue" in caplog.text


def test_qwen3_asr_says_none_for_unknown_languages(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    cuts = [make_cut(language="zh"), make_cut(language=None), make_cut(language="sw")]
    rows = _read_jsonl(export("qwen3-asr", cuts) / "train.jsonl")
    assert [row["text"].split("<")[0] for row in rows] == [
        "language Chinese",
        "language None",
        "language None",
    ]
    assert "2 rows have no language" in caplog.text


def test_language_option(make_cut: Callable[..., Cut], export: Export) -> None:
    out = export("gpt-sovits", [make_cut(language=None)], language="Japanese")
    assert (out / "train.list").read_text().split("|")[2] == "ja"
    with pytest.raises(ValidationError, match="gpt-sovits does not support language 'fr'"):
        PackFinetuneConfig(target="gpt-sovits", language="fr")


def test_cosyvoice_needs_one_speaker_per_cut(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    two = make_cut()
    other = two.supervisions[0].model_copy(update={"id": "t", "speaker": "bob", "text": None})
    two = two.model_copy(update={"supervisions": [*two.supervisions, other]})
    cuts = [two, make_cut(speaker=None), make_cut()]
    assert list(_read_cosyvoice(export("cosyvoice", cuts))) == [cuts[2].id]
    assert "more than one speaker" in caplog.text
    assert "no speaker label" in caplog.text
    assert len(_read_cosyvoice(export("cosyvoice", cuts, speaker="ann"))) == 3


def test_cosyvoice_speaker_names_stay_distinct_and_free_of_spaces(
    make_cut: Callable[..., Cut], export: Export
) -> None:
    names = ["Ann Lee", "Ann_Lee", "Ann Lee", "my cut (1)__SPEAKER_00", "x" * 400]
    out = export("cosyvoice", [make_cut(speaker=name) for name in names])
    lines = (out / "utt2spk").read_text().splitlines()
    speakers = [line.split(" ")[1] for line in lines]
    assert all(line.count(" ") == 1 for line in lines)
    assert speakers[0] == speakers[2]
    assert len(set(speakers)) == 4


def test_piper_has_a_speaker_column_only_for_several_speakers(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    out = export("piper", [make_cut("a"), make_cut("b", speaker=None)])
    assert (out / "metadata.csv").read_text() == "cut1.wav|a\ncut2.wav|b\n"
    assert "--model.num_speakers 1 " in caplog.text

    out = export("piper", [make_cut("a"), make_cut("b", speaker="bob|x"), make_cut(speaker=None)])
    with open(out / "metadata.csv", encoding="utf-8") as f:
        assert [row[1:] for row in csv.reader(f, delimiter="|")] == [["ann", "a"], ["bob|x", "b"]]
    assert "--model.num_speakers 2 " in caplog.text


@pytest.mark.parametrize("target", ["gpt-sovits", "qwen3-tts", "ljspeech"])
def test_several_speakers_for_one_voice_are_reported(
    target: str,
    make_cut: Callable[..., Cut],
    export: Export,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sr = _rate(target)
    export(target, [make_cut(speaker="a|b", sr=sr), make_cut(speaker="c", sr=sr)])
    assert "train one voice from the recordings of 2 speakers" in caplog.text


def test_dynamic_reads_follow_the_options() -> None:
    op_cls = get_operator("pack_finetune")

    def reads(**args: str) -> list[str]:
        return op_cls(op_cls.config_cls.model_validate(args), None).dynamic_reads()  # type: ignore[arg-type]

    assert reads(target="f5-tts") == []
    assert reads(target="cosyvoice") == ["supervisions.speaker"]
    assert reads(target="cosyvoice", speaker="ann") == []
    assert reads(target="gpt-sovits") == ["supervisions.language"]
    assert reads(target="gpt-sovits", language="en") == []


# --- audio -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "sr", "wanted"),
    [("qwen3-tts", 16000, 24000), ("ljspeech", 24000, 22050), ("cosyvoice", 8000, 16000)],
)
def test_wrong_sample_rate_names_the_resample_stage(
    target: str, sr: int, wanted: int, make_cut: Callable[..., Cut], export: Export, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=rf"1 of 1 cuts.*op: resample.*target_sr: {wanted}"):
        export(target, [make_cut(sr=sr)])
    assert not (tmp_path / "out").exists()


@all_targets
def test_stereo_is_refused(target: str, make_cut: Callable[..., Cut], export: Export) -> None:
    with pytest.raises(ValueError, match=r"needs mono audio.*target_channels: 1"):
        export(target, [make_cut(sr=_rate(target), channels=2)])


def test_float_audio_keeps_its_peaks_except_for_coqui(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    loud = make_cut(sr=22050, subtype="FLOAT", peak=1.5)
    out = export("f5-tts", [loud])
    assert np.abs(sf.read(out / "wavs/cut1.wav")[0]).max() > 1.4
    # Coqui's VITS loader asserts that no sample is beyond full scale.
    out = export("ljspeech", [loud], output_dir=str(tmp_path / "lj"))
    assert sf.info(out / "wavs/cut1.wav").subtype == "PCM_16"
    assert "clipped 1 clip(s)" in caplog.text


def test_clips_the_project_ignores_are_reported(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    export("f5-tts", [make_cut(duration=0.2), make_cut()])
    assert "1 clip(s) are outside 0.3-30 s, F5-TTS will not train on them (e.g. cut1)" in (
        caplog.text
    )


def test_cut_without_audio_is_left_out(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    text_only = make_cut().model_copy(update={"recording": None})
    after_the_end = make_cut().model_copy(update={"start": 40.0})
    assert list(_read_f5_tts(export("f5-tts", [text_only, after_the_end, make_cut()]))) == ["cut3"]
    assert "left out 2 of 3 cuts: no audio" in caplog.text


# --- file names ------------------------------------------------------------------------


def test_file_names_are_safe_unique_and_stable(
    make_cut: Callable[..., Cut], export: Export, tmp_path: Path
) -> None:
    ids = [
        "a b",
        "a_b",
        "../up",
        ".hidden",
        "a|b",
        "语音",
        "Same",
        "same",
        "x" * 300,
        "same",
        "SAME",
    ]
    cuts = [make_cut(id=cut_id, text=f"text {i}") for i, cut_id in enumerate(ids)]
    out = export("cosyvoice", cuts)
    rows = _read_cosyvoice(out)
    names = list(rows)
    assert [text for _, text in rows.values()] == [f"text {i}" for i in range(len(ids))]
    assert len({name.casefold() for name in names}) == len(ids)
    assert sorted(names) == sorted(p.stem for p in (out / "wavs").iterdir())
    assert all(len(name.encode()) < 200 and not name.startswith(".") for name in names)
    assert (names[1], names[5], names[6], names[7]) == ("a_b", "语音", "Same", "same-2")

    # A name does not depend on the other cuts.
    alone = export("cosyvoice", cuts[2:3], output_dir=str(tmp_path / "alone"))
    assert list(_read_cosyvoice(alone)) == [names[2]]


# --- running again ---------------------------------------------------------------------


def test_second_export_replaces_the_first(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    cuts = [make_cut("one"), make_cut("two"), make_cut("three")]
    out = export("qwen3-tts", cuts)
    (out / "train_with_codes.jsonl").write_text("the project's own output")
    export("cosyvoice", [cuts[1]])
    assert {p.name for p in out.iterdir()} == {
        ".pack_finetune.json",
        "wavs",
        "wav.scp",
        "text",
        "utt2spk",
        "spk2utt",
        "instruct",
        "train_with_codes.jsonl",
    }
    assert [p.stem for p in (out / "wavs").iterdir()] == [cuts[1].id]
    assert "may be out of date: train_with_codes.jsonl" in caplog.text


def test_failed_export_leaves_the_previous_one_alone(
    make_cut: Callable[..., Cut], export: Export
) -> None:
    out = export("f5-tts", [make_cut()])
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="none of the 1 cuts"):
        export("f5-tts", [make_cut(None)])
    with pytest.raises(ValueError, match="resample"):
        export("ljspeech", [make_cut()])
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_files_of_others_are_never_overwritten(
    make_cut: Callable[..., Cut], export: Export, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "metadata.csv").write_text("my own LJSpeech copy")
    with pytest.raises(FileExistsError, match=r"already contains metadata\.csv"):
        export("ljspeech", [make_cut(sr=22050)])
    assert (out / "metadata.csv").read_text() == "my own LJSpeech copy"


def test_input_from_the_same_directory_is_refused(
    make_cut: Callable[..., Cut], export: Export
) -> None:
    out = export("f5-tts", [make_cut()])
    rec = recording_from_file(out / "wavs" / "cut1.wav")
    again = make_cut().model_copy(update={"recording": rec, "start": 0.0})
    with pytest.raises(ValueError, match="audio files of the earlier export"):
        export("f5-tts", [again])
    assert (out / "wavs" / "cut1.wav").exists()


def test_a_damaged_marker_deletes_nothing_outside(
    make_cut: Callable[..., Cut], export: Export, tmp_path: Path
) -> None:
    out = export("f5-tts", [make_cut()])
    outside = tmp_path / "precious.txt"
    outside.write_text("x")
    files = ["../precious.txt", str(outside), "wavs/cut1.wav", "metadata.csv"]
    (out / ".pack_finetune.json").write_text(json.dumps({"files": files}))
    export("f5-tts", [make_cut()])
    assert outside.exists()


# --- paths on the training machine -----------------------------------------------------


def test_train_dir_replaces_the_directory_in_every_path(
    make_cut: Callable[..., Cut], export: Export, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    rows = _read_jsonl(
        export("qwen3-tts", [make_cut()], train_dir="/data/my voice/") / "train_raw.jsonl"
    )
    assert rows[0]["audio"] == "/data/my voice/wavs/cut1.wav"
    assert rows[0]["ref_audio"] == "/data/my voice/ref.wav"
    assert "--input_jsonl '/data/my voice'/train_raw.jsonl" in caplog.text
    with pytest.raises(ValidationError, match="absolute path"):
        PackFinetuneConfig(target="f5-tts", train_dir="voices/me")
    assert PackFinetuneConfig(target="f5-tts", train_dir=r"D:\voices\me")


def test_paths_are_those_of_the_host_when_docker_run_names_them(
    make_cut: Callable[..., Cut], export: Export, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VKIT_ENV", "core")
    monkeypatch.setenv("VKIT_HOST_PATHS", json.dumps({str(tmp_path): "/home/me/project"}))
    row = _read_jsonl(export("voxcpm", [make_cut()]) / "train.jsonl")[0]
    assert row["audio"] == "/home/me/project/out/wavs/cut1.wav"


@pytest.mark.parametrize("host_paths", ["", '{"/elsewhere": "/home/me"}'])
def test_unknown_host_path_is_reported_where_it_matters(
    host_paths: str,
    make_cut: Callable[..., Cut],
    export: Export,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VKIT_ENV", "core")
    monkeypatch.setenv("VKIT_HOST_PATHS", host_paths)
    export("piper", [make_cut()])  # file names only
    assert "train_dir" not in caplog.text
    export("f5-tts", [make_cut()])
    assert "exists only inside this container" in caplog.text
    assert "`train_dir` option" in caplog.text


@pytest.mark.parametrize(
    ("target", "train_dir"), [("cosyvoice", "/data/my voice"), ("gpt-sovits", "/data/a|b")]
)
def test_directory_the_project_cannot_read_is_refused(
    target: str, train_dir: str, make_cut: Callable[..., Cut], export: Export
) -> None:
    with pytest.raises(ValueError, match="cannot read paths with"):
        export(target, [make_cut()], train_dir=train_dir)


# --- the operator itself ---------------------------------------------------------------


def test_registered_as_a_pass_through_pack_operator() -> None:
    op_cls = get_operator("pack_finetune")
    assert op_cls.produces_audio is False
    assert op_cls.reads_audio_bytes is True
    assert op_cls.parallelizable is False
    assert op_cls.required_extras == []


def test_target_is_required_and_known() -> None:
    with pytest.raises(ValidationError, match="target"):
        PackFinetuneConfig.model_validate({})
    # StyleTTS2 trains on phonemes, which no operator writes.
    with pytest.raises(ValidationError, match="target"):
        PackFinetuneConfig.model_validate({"target": "styletts2"})


def test_default_output_dir_is_in_the_stage(
    make_cut: Callable[..., Cut], make_run_context: Callable[..., Any]
) -> None:
    ctx = make_run_context("pack")
    op = get_operator("pack_finetune")(PackFinetuneConfig(target="f5-tts"), ctx)
    op.process(CutSet([make_cut()]))
    assert (ctx.stage_dir / "finetune_output" / "metadata.csv").exists()
