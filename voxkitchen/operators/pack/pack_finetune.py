"""Pack fine-tuning operator: write a dataset the way a TTS or ASR project reads it.

Every cut becomes one mono WAV in ``<output_dir>/wavs``, next to the metadata file
of the chosen project:

  f5-tts      metadata.csv     audio_file|text (header, quoted CSV)
  gpt-sovits  train.list       path|speaker|language|text
  qwen3-tts   train_raw.jsonl  audio, text, ref_audio (always ref.wav)
  qwen3-asr   train.jsonl      audio, text ("language English<asr_text>...")
  voxcpm      train.jsonl      audio, text, duration
  cosyvoice   wav.scp, text, utt2spk, spk2utt, instruct
  piper       metadata.csv     file|text or file|speaker|text (quoted CSV)
  ljspeech    metadata.csv     id|text|text

To add a project, add its name to ``PackFinetuneConfig.target`` and an entry to
``_TARGETS``.

Sources, read in December 2026 (each project's loader, not only its README):
  f5-tts      SWivid/F5-TTS       src/f5_tts/train/datasets/prepare_csv_wavs.py
  gpt-sovits  RVC-Boss/GPT-SoVITS GPT_SoVITS/prepare_datasets/1-get-text.py
  qwen3-tts   QwenLM/Qwen3-TTS    finetuning/dataset.py, prepare_data.py
  qwen3-asr   QwenLM/Qwen3-ASR    finetuning/qwen3_asr_sft.py
  voxcpm      OpenBMB/VoxCPM      src/voxcpm/training/data.py
  cosyvoice   QwenAudio/CosyVoice tools/make_parquet_list.py, cosyvoice/dataset/processor.py
  piper       OHF-Voice/piper1-gpl src/piper_tts/train/vits/dataset.py
  ljspeech    idiap/coqui-ai-TTS  TTS/tts/datasets/formatters.py
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import ClassVar, Literal

import numpy as np
import soundfile as sf
from pydantic import model_validator

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.recording import Recording
from voxkitchen.utils.audio import cut_wav_bytes
from voxkitchen.utils.language import normalize_language
from voxkitchen.utils.text import cut_text

logger = logging.getLogger(__name__)

# Lists what an export wrote, so that the next one into the same directory can
# remove it without touching anybody else's files.
_MARKER = ".pack_finetune.json"

# Set by `vkit docker run`: {"/app/output": "/home/me/project/output", ...}
_HOST_PATHS_ENV = "VKIT_HOST_PATHS"


@dataclass(frozen=True)
class _Row:
    name: str  # file name without .wav, unique in the export
    audio: str  # absolute path of the WAV on the machine that trains
    text: str
    speaker: str | None
    language: str | None  # as the target spells it
    seconds: float


@dataclass(frozen=True)
class _Target:
    project: str
    files: Callable[[list[_Row], str], dict[str, str]]  # rows, directory -> name: content
    # {dir}: export directory, {path}: the same without shell quoting, {speakers}: their number
    next_step: str
    absolute_paths: bool = True  # False: the metadata holds file names only
    unreadable_path: str = ""  # characters (regex) the project cannot read in a path
    pipe_ends_column: bool = False  # "|" splits a line even inside quotes
    sample_rate: tuple[int, float] = (0, math.inf)  # what the loader accepts, in Hz
    sixteen_bit: bool = False  # the loader stops on float samples beyond full scale
    used_seconds: tuple[float, float] = (0.0, math.inf)  # the project ignores other clips
    languages: dict[str, str] = field(default_factory=dict)  # our name -> the target's
    language_required: bool = False
    speaker_column: Literal["always", "if several", "never"] = "never"
    one_voice: bool = False  # learns a single voice, whatever the speaker labels say
    reference: bool = False  # needs ref.wav


def _csv(rows: Iterable[Iterable[str]]) -> str:
    """Quoted where needed: a text that starts with a quote is misread otherwise."""
    buffer = io.StringIO()
    csv.writer(buffer, delimiter="|", lineterminator="\n").writerows(rows)
    return buffer.getvalue()


def _jsonl(rows: Iterable[dict[str, object]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _lines(rows: Iterable[str]) -> str:
    return "".join(f"{row}\n" for row in rows)


def _speakers(rows: Iterable[_Row]) -> list[str]:
    return list(dict.fromkeys(row.speaker for row in rows if row.speaker))


def _f5_tts(rows: list[_Row], _directory: str) -> dict[str, str]:
    return {"metadata.csv": _csv([("audio_file", "text"), *((r.audio, r.text) for r in rows)])}


def _gpt_sovits(rows: list[_Row], _directory: str) -> dict[str, str]:
    # The speaker has to be there, but no training step looks at it.
    return {
        "train.list": _lines(
            f"{r.audio}|{_safe_name(r.speaker or 'speaker')}|{r.language}|{r.text}" for r in rows
        )
    }


def _qwen3_tts(rows: list[_Row], directory: str) -> dict[str, str]:
    reference = f"{directory}/ref.wav"
    return {
        "train_raw.jsonl": _jsonl(
            {"audio": r.audio, "text": r.text, "ref_audio": reference} for r in rows
        )
    }


def _qwen3_asr(rows: list[_Row], _directory: str) -> dict[str, str]:
    return {
        "train.jsonl": _jsonl(
            {"audio": r.audio, "text": f"language {r.language}<asr_text>{r.text}"} for r in rows
        )
    }


def _voxcpm(rows: list[_Row], _directory: str) -> dict[str, str]:
    return {
        "train.jsonl": _jsonl(
            {"audio": r.audio, "text": r.text, "duration": round(r.seconds, 3)} for r in rows
        )
    }


def _cosyvoice(rows: list[_Row], _directory: str) -> dict[str, str]:
    utterances: dict[str, list[str]] = {}
    for row in rows:
        utterances.setdefault(_safe_name(row.speaker or ""), []).append(row.name)
    return {
        "wav.scp": _lines(f"{r.name} {r.audio}" for r in rows),
        "text": _lines(f"{r.name} {r.text}" for r in rows),
        "utt2spk": _lines(f"{r.name} {_safe_name(r.speaker or '')}" for r in rows),
        "spk2utt": _lines(f"{spk} {' '.join(utts)}" for spk, utts in utterances.items()),
        # CosyVoice3 stops without this prompt, its recipe uses the same one.
        # CosyVoice 1 and 2 do not look at it.
        "instruct": _lines(f"{r.name} You are a helpful assistant.<|endofprompt|>" for r in rows),
    }


def _piper(rows: list[_Row], _directory: str) -> dict[str, str]:
    several = len(_speakers(rows)) > 1
    return {
        "metadata.csv": _csv(
            (f"{r.name}.wav", r.speaker or "", r.text) if several else (f"{r.name}.wav", r.text)
            for r in rows
        )
    }


def _ljspeech(rows: list[_Row], _directory: str) -> dict[str, str]:
    return {"metadata.csv": _lines(f"{r.name}|{r.text}|{r.text}" for r in rows)}


_QWEN3_ASR_LANGUAGES = (
    "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean "
    "Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish "
    "Czech Filipino Persian Greek Romanian Hungarian Macedonian"
).split()

_TARGETS: dict[str, _Target] = {
    "f5-tts": _Target(
        project="F5-TTS",
        files=_f5_tts,
        used_seconds=(0.3, 30),
        next_step="in the F5-TTS repository, run\n"
        "  python src/f5_tts/train/datasets/prepare_csv_wavs.py {dir}/metadata.csv "
        "data/my_voice_pinyin",
    ),
    "gpt-sovits": _Target(
        project="GPT-SoVITS",
        files=_gpt_sovits,
        unreadable_path=r"\|",
        pipe_ends_column=True,
        used_seconds=(0.6, 54),
        languages={
            "chinese": "zh",
            "japanese": "ja",
            "english": "en",
            "korean": "ko",
            "cantonese": "yue",
        },
        language_required=True,
        one_voice=True,
        next_step="in the GPT-SoVITS repository, run\n"
        "  python webui.py\n"
        "and in tab 1A-Dataset Formatting Tool set\n"
        "  Text labelling file: {path}/train.list\n"
        "  Audio dataset folder: {path}/wavs",
    ),
    "qwen3-tts": _Target(
        project="Qwen3-TTS",
        files=_qwen3_tts,
        sample_rate=(24000, 24000),  # dataset.py refuses reference audio at any other rate
        one_voice=True,
        reference=True,
        next_step="in the finetuning directory of the Qwen3-TTS repository, run\n"
        "  python prepare_data.py --device cuda:0 "
        "--tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz "
        "--input_jsonl {dir}/train_raw.jsonl --output_jsonl train_with_codes.jsonl",
    ),
    "qwen3-asr": _Target(
        project="Qwen3-ASR",
        files=_qwen3_asr,
        languages={name.lower(): name for name in _QWEN3_ASR_LANGUAGES},
        next_step="in the finetuning directory of the Qwen3-ASR repository, run\n"
        "  python qwen3_asr_sft.py --model_path Qwen/Qwen3-ASR-1.7B "
        "--train_file {dir}/train.jsonl --output_dir ./qwen3-asr-finetuning-out",
    ),
    "voxcpm": _Target(
        project="VoxCPM",
        files=_voxcpm,
        next_step="in the VoxCPM repository, set\n"
        "  train_manifest: {path}/train.jsonl\n"
        "in conf/voxcpm_v2/voxcpm_finetune_lora.yaml, then run\n"
        "  python scripts/train_voxcpm_finetune.py "
        "--config_path conf/voxcpm_v2/voxcpm_finetune_lora.yaml",
    ),
    "cosyvoice": _Target(
        project="CosyVoice",
        files=_cosyvoice,
        unreadable_path=r"\s",
        sample_rate=(16000, math.inf),  # processor.py silently drops anything lower
        used_seconds=(1, 30),
        speaker_column="always",
        next_step="in examples/libritts/cosyvoice3 of the CosyVoice repository, run\n"
        "  . ./path.sh && mkdir -p {dir}/parquet && ../../../tools/make_parquet_list.py "
        "--num_utts_per_parquet 1000 --num_processes 10 "
        "--src_dir {dir} --des_dir {dir}/parquet",
    ),
    "piper": _Target(
        project="Piper",
        files=_piper,
        absolute_paths=False,
        speaker_column="if several",
        next_step="in the piper1-gpl repository, run\n"
        "  python3 -m piper_tts.train fit --data.voice_name my_voice "
        "--data.csv_path {dir}/metadata.csv --data.audio_dir {dir}/wavs "
        "--model.sample_rate 22050 --model.num_speakers {speakers} "
        "--data.espeak_voice <en-us, de, ...> --data.cache_dir <new directory> "
        "--data.config_path my_voice.json --data.batch_size 32 "
        "--model.warmstart_ckpt <base checkpoint>",
    ),
    "ljspeech": _Target(
        project="Coqui TTS",
        files=_ljspeech,
        absolute_paths=False,
        pipe_ends_column=True,
        sample_rate=(22050, 22050),  # read as if it had the configured rate, 22050 by default
        sixteen_bit=True,
        one_voice=True,
        next_step="in your Coqui TTS training script, use\n"
        '  BaseDatasetConfig(formatter="ljspeech", meta_file_train="metadata.csv", '
        "path={path!r})",
    ),
}


class PackFinetuneConfig(OperatorConfig):
    """Configuration for pack_finetune."""

    target: Literal[
        "f5-tts",
        "gpt-sovits",
        "qwen3-tts",
        "qwen3-asr",
        "voxcpm",
        "cosyvoice",
        "piper",
        "ljspeech",
    ]
    output_dir: str | None = None  # defaults to <stage_dir>/finetune_output
    # Absolute path under which the training machine sees output_dir, if it is not
    # the machine this pipeline runs on.
    train_dir: str | None = None
    speaker: str | None = None  # use this speaker name for every row
    language: str | None = None  # use this language for every row

    @model_validator(mode="after")
    def _check(self) -> PackFinetuneConfig:
        if self.train_dir is not None and not (
            PurePosixPath(self.train_dir).is_absolute()
            or PureWindowsPath(self.train_dir).is_absolute()
        ):
            raise ValueError(f"train_dir must be an absolute path, got {self.train_dir!r}")
        languages = _TARGETS[self.target].languages
        if languages and self.language and normalize_language(self.language) not in languages:
            raise ValueError(
                f"{self.target} does not support language {self.language!r}, "
                f"only: {', '.join(languages)}"
            )
        return self


class _SkipError(Exception):
    """The cut cannot become a row of the target. The message is the reason."""


@register_operator
class PackFinetuneOperator(Operator):
    """Write a dataset in the layout a TTS or ASR fine-tuning project reads.

    ``target`` is one of f5-tts, gpt-sovits, qwen3-tts, qwen3-asr, voxcpm,
    cosyvoice, piper or ljspeech (Coqui TTS). Each cut becomes one mono WAV in
    ``wavs/``, next to the project's metadata file. The log ends with the next
    command of the project's own workflow.

    Cuts the project would misread, such as those without text, are left out and
    counted in the log. Running again replaces the previous export.
    """

    name = "pack_finetune"
    config_cls = PackFinetuneConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False  # the cuts keep pointing at their existing audio
    reads_audio_bytes = True
    reads: ClassVar[list[str]] = ["audio", "supervisions.text"]

    def dynamic_reads(self) -> list[str]:
        assert isinstance(self.config, PackFinetuneConfig)
        target = _TARGETS[self.config.target]
        needed = []
        if target.speaker_column == "always" and not self.config.speaker:
            needed.append("supervisions.speaker")
        if target.language_required and not self.config.language:
            needed.append("supervisions.language")
        return needed

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackFinetuneConfig)
        target = _TARGETS[self.config.target]
        input_cuts = list(cuts)
        out = Path(
            os.path.abspath(self.config.output_dir or self.ctx.stage_dir / "finetune_output")
        )
        train_dir = self._train_dir(out, target)

        speakers = {label for cut in input_cuts for label in self._labels(cut)}
        needs_speaker = target.speaker_column == "always" or (
            target.speaker_column == "if several" and len(speakers) > 1
        )
        exported: list[tuple[Cut, _Row]] = []
        skipped: dict[str, list[str]] = {}
        taken: set[str] = set()
        for cut in input_cuts:
            try:
                row = self._row(cut, target, train_dir, taken, needs_speaker=needs_speaker)
            except _SkipError as reason:
                skipped.setdefault(str(reason), []).append(cut.id)
            else:
                exported.append((cut, row))
        for reason_text, ids in skipped.items():
            logger.warning(
                "pack_finetune: left out %d of %d cuts: %s (e.g. %s)",
                len(ids),
                len(input_cuts),
                reason_text,
                ids[0],
            )
        if not exported:
            raise ValueError(
                f"pack_finetune: none of the {len(input_cuts)} cuts can be exported for "
                f"{target.project}: " + "; ".join(skipped or ["the input is empty"])
            )
        self._check_audio([cut for cut, _ in exported], target)

        rows = [row for _, row in exported]
        metadata = target.files(rows, train_dir)
        names = [*metadata, *(["ref.wav"] if target.reference else [])]
        names += [f"wavs/{row.name}.wav" for row in rows]
        replaced = _clear_previous_export(out, names, input_cuts)

        # First the list of files, so that an interrupted export can be cleaned up.
        # Last the metadata, so that it never points at audio that is not there.
        (out / "wavs").mkdir(parents=True, exist_ok=True)
        (out / _MARKER).write_text(json.dumps({"files": names}), encoding="utf-8")
        reference = _reference(rows) if target.reference else None
        clipped = []
        for cut, row in exported:
            wav = cut_wav_bytes(cut)
            if target.sixteen_bit:
                wav, peak = _to_sixteen_bit(wav)
                if peak > 1.0:
                    clipped.append(row.name)
            (out / "wavs" / f"{row.name}.wav").write_bytes(wav)
            if row is reference:
                (out / "ref.wav").write_bytes(wav)
        for name, content in metadata.items():
            (out / name).write_text(content, encoding="utf-8", newline="\n")

        self._report(target, exported, clipped, reference, out, train_dir)
        if replaced:
            _warn_about_leftovers(out, names)
        return CutSet(input_cuts)

    def _labels(self, cut: Cut) -> list[str]:
        """The distinct speakers of a cut."""
        assert isinstance(self.config, PackFinetuneConfig)
        if self.config.speaker:
            return [self.config.speaker]
        return list(dict.fromkeys(s.speaker for s in cut.supervisions if s.speaker))

    def _row(
        self, cut: Cut, target: _Target, train_dir: str, taken: set[str], *, needs_speaker: bool
    ) -> _Row:
        """Describe the cut as a row of the target, or raise ``_SkipError``."""
        assert isinstance(self.config, PackFinetuneConfig)
        text = " ".join((cut_text(cut) or "").split())  # a line break would end the row
        if not text:
            raise _SkipError("no text")
        if target.pipe_ends_column and "|" in text:
            raise _SkipError(
                f"text contains '|', which {target.project} reads as the end of the column; "
                "normalize_text removes tags such as <|en|>"
            )
        if cut.recording is None or _num_samples(cut, cut.recording) <= 0:
            raise _SkipError("no audio")

        labels = self._labels(cut)
        if needs_speaker and not labels:
            raise _SkipError(
                "no speaker label; if they all belong to one speaker, set the `speaker` option"
            )
        if needs_speaker and len(labels) > 1:
            raise _SkipError("more than one speaker in the cut")

        label = self.config.language or next(
            (s.language for s in cut.supervisions if s.language), None
        )
        language = target.languages.get(normalize_language(label) or "")
        if target.languages and language is None:
            if target.language_required:
                raise _SkipError(
                    f"language {label!r} is not one of {', '.join(target.languages.values())}"
                    if label
                    else "no language label; the `language` option sets one for all cuts"
                )
            language = "None"  # how Qwen3-ASR spells "unknown"

        name = _safe_name(cut.id)
        copy = 2
        while name.casefold() in taken:  # some file systems ignore case
            name, copy = f"{_safe_name(cut.id)}-{copy}", copy + 1
        taken.add(name.casefold())
        return _Row(
            name=name,
            audio=f"{train_dir}/wavs/{name}.wav",
            text=text,
            speaker=labels[0] if labels else None,
            language=language,
            seconds=_num_samples(cut, cut.recording) / cut.recording.sampling_rate,
        )

    def _train_dir(self, out: Path, target: _Target) -> str:
        """Return the export directory as the machine that trains will see it."""
        assert isinstance(self.config, PackFinetuneConfig)
        if self.config.train_dir:
            train_dir = self.config.train_dir.rstrip("/\\") or "/"
        else:
            on_host = _host_path(out)
            if on_host is None and target.absolute_paths:
                logger.warning(
                    "pack_finetune: %s needs absolute paths, and the ones written now start "
                    "with %s, which exists only inside this container. If you train outside "
                    "it, set the `train_dir` option to the path of that directory on the "
                    "training machine and run again.",
                    target.project,
                    out,
                )
            train_dir = str(on_host or out)
        if (
            target.absolute_paths
            and target.unreadable_path
            and re.search(target.unreadable_path, train_dir)
        ):
            raise ValueError(
                f"pack_finetune: {target.project} cannot read paths with a space or '|' in them, "
                f"got {train_dir!r}. Choose another output_dir."
            )
        return train_dir

    def _check_audio(self, cuts: list[Cut], target: _Target) -> None:
        """Every target trains on mono audio, and some loaders do not resample.

        Mixing channels or resampling here would hide that the data does not fit.
        """
        low, high = target.sample_rate
        bad = [
            cut.recording
            for cut in cuts
            if cut.recording is not None
            and (cut.recording.num_channels != 1 or not low <= cut.recording.sampling_rate <= high)
        ]
        if not bad:
            return
        rate = f" at {low} Hz" if low == high else f" at {low} Hz or more" if low else ""
        wanted = low or bad[0].sampling_rate
        raise ValueError(
            f"pack_finetune: {target.project} needs mono audio{rate}, but {len(bad)} of "
            f"{len(cuts)} cuts have other audio, e.g. {bad[0].sources[0].source} "
            f"({bad[0].sampling_rate} Hz, {bad[0].num_channels} channel(s)). Add a stage before "
            f"this one: {{op: resample, args: {{target_sr: {wanted}, target_channels: 1}}}}"
        )

    def _report(
        self,
        target: _Target,
        exported: list[tuple[Cut, _Row]],
        clipped: list[str],
        reference: _Row | None,
        out: Path,
        train_dir: str,
    ) -> None:
        rows = [row for _, row in exported]
        low, high = target.used_seconds
        ignored = [r.name for r in rows if not low <= r.seconds <= high]
        if ignored:
            logger.warning(
                "pack_finetune: %d clip(s) are outside %g-%g s, %s will not train on them (e.g. %s)",
                len(ignored),
                low,
                high,
                target.project,
                ignored[0],
            )
        if clipped:
            logger.warning(
                "pack_finetune: clipped %d clip(s) with samples beyond full scale, which %s "
                "refuses to load (e.g. %s)",
                len(clipped),
                target.project,
                clipped[0],
            )
        speakers = {label for cut, _ in exported for label in self._labels(cut)}
        if target.one_voice and len(speakers) > 1:
            logger.warning(
                "pack_finetune: %s will train one voice from the recordings of %d speakers; "
                "filter the cuts to one speaker first",
                target.project,
                len(speakers),
            )
        unknown = sum(row.language == "None" for row in rows)
        if unknown:
            logger.warning(
                "pack_finetune: %d rows have no language that %s knows and say 'language None'; "
                "the `language` option sets one for all rows",
                unknown,
                target.project,
            )
        if reference is not None:
            logger.info(
                "pack_finetune: ref.wav is a copy of %s.wav; replace it with any clean %d Hz "
                "recording of the same voice",
                reference.name,
                target.sample_rate[0],
            )
        logger.info(
            "pack_finetune: wrote %d clip(s) (%.2f hours) for %s to %s",
            len(rows),
            sum(row.seconds for row in rows) / 3600,
            target.project,
            out,
        )
        next_step = target.next_step.format(
            dir=shlex.quote(train_dir), path=train_dir, speakers=max(len(_speakers(rows)), 1)
        )
        logger.info("pack_finetune: next, %s", next_step)


def _num_samples(cut: Cut, recording: Recording) -> int:
    """Number of samples ``load_audio_for_cut`` reads."""
    sr = recording.sampling_rate
    return min(int(cut.duration * sr), recording.num_samples - int(cut.start * sr))


def _to_sixteen_bit(wav: bytes) -> tuple[bytes, float]:
    """Return the WAV with 16-bit samples, and the peak it had before."""
    audio, sample_rate = sf.read(io.BytesIO(wav), dtype="float32")
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), float(np.abs(audio).max())


def _safe_name(name: str) -> str:
    """Return a file name, or a speaker name without spaces and delimiters.

    A name that has to change gets a hash of the original. It then stays the same
    when other cuts are added, and "a b" and "a_b" stay different.
    """
    safe = re.sub(r"[^\w.-]+", "_", name).lstrip(".")
    safe = safe.encode()[:150].decode(errors="ignore")
    if safe == name:
        return name
    return f"{safe}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


def _reference(rows: list[_Row]) -> _Row:
    """Pick the voice sample: the longest clip of up to 10 s, else the shortest one."""
    fitting = [row for row in rows if row.seconds <= 10]
    if fitting:
        return max(fitting, key=lambda row: row.seconds)
    return min(rows, key=lambda row: row.seconds)


def _host_path(path: Path) -> Path | None:
    """Translate a path inside the container to the host, or None if it is unknown."""
    mounts: dict[str, str] = json.loads(os.environ.get(_HOST_PATHS_ENV) or "{}")
    for container, host in mounts.items():
        if path.is_relative_to(container):
            return Path(host) / path.relative_to(container)
    # The images set VKIT_ENV. Without it this is the user's own machine.
    return None if mounts or os.environ.get("VKIT_ENV") else path


def _clear_previous_export(out: Path, new: list[str], cuts: list[Cut]) -> bool:
    """Delete what an earlier export wrote to ``out``. Return whether there was one.

    Files of any other origin are left alone: ``out`` may be the user's own dataset.
    """
    marker = out / _MARKER
    old = set(json.loads(marker.read_text(encoding="utf-8"))["files"]) if marker.exists() else set()
    foreign = [name for name in new if name not in old and (out / name).exists()]
    if foreign:
        raise FileExistsError(
            f"pack_finetune: {out} already contains {foreign[0]}, which this operator did not "
            "write. Choose an empty output_dir."
        )
    # A damaged marker must not make this delete anything outside the export.
    paths = [out / name for name in old if (out / name).parent in (out, out / "wavs")]
    sources = {
        os.path.realpath(source.source)
        for cut in cuts
        if cut.recording is not None
        for source in cut.recording.sources
    }
    if any(os.path.realpath(path) in sources for path in paths):
        raise ValueError(
            f"pack_finetune: the input cuts are audio files of the earlier export in {out}, "
            "which this one would delete. Choose another output_dir."
        )
    for path in paths:
        path.unlink(missing_ok=True)
    return bool(old)


def _warn_about_leftovers(out: Path, names: list[str]) -> None:
    """Projects cache features next to the metadata, and do not notice new audio."""
    known = {_MARKER, "wavs", *names}
    others = sorted(path.name for path in out.iterdir() if path.name not in known)
    if others:
        logger.warning(
            "pack_finetune: replaced the earlier export in %s, but these files are not from this "
            "operator and may be out of date: %s",
            out,
            ", ".join(others[:5]),
        )
