"""Pack kaldi operator: write Kaldi-style text files from a CutSet.

Writes a data directory:
  wav.scp   - utterance-id  audio-path
  segments  - utterance-id  recording-id  start  end
              (only if some utterance is part of a longer file; wav.scp is then
              keyed by recording-id, as Kaldi expects)
  text      - utterance-id  transcript
  utt2spk   - utterance-id  speaker-id
  spk2utt   - speaker-id  utterance-id...

Files are sorted by key in C order, which Kaldi's tools require.
"""

from __future__ import annotations

import logging
import re
import shlex
from pathlib import Path
from typing import ClassVar

import soundfile as sf

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import ffmpeg_channel_filter, selected_channels, spans_whole_file
from voxkitchen.utils.text import cut_text, unused_name

logger = logging.getLogger(__name__)


def _key(name: str) -> str:
    """Kaldi separates fields by whitespace, so keys must not contain any."""
    return re.sub(r"\s+", "_", name)


def _ffmpeg_pipe(path: str, channels: list[int] | None) -> str:
    """Return a wav.scp command that prints the audio as 16-bit PCM WAV."""
    select = f"-af '{ffmpeg_channel_filter(channels)}' " if channels else ""
    return f"ffmpeg -nostdin -v error -i {shlex.quote(path)} {select}-c:a pcm_s16le -f wav - |"


def _kaldi_can_read(path: str) -> bool:
    try:
        info = sf.info(path)
    except (sf.LibsndfileError, RuntimeError):
        return False
    return bool(info.format in ("WAV", "WAVEX") and info.subtype == "PCM_16")


def _write(path: Path, rows: dict[str, str]) -> None:
    # Python compares str by code point, which orders like LC_ALL=C on UTF-8.
    lines = (f"{key} {rows[key]}\n" for key in sorted(rows))
    path.write_text("".join(lines), encoding="utf-8")


class PackKaldiConfig(OperatorConfig):
    """Configuration for pack_kaldi."""

    output_dir: str | None = None
    ffmpeg_pipe: bool = False  # wav.scp has ffmpeg commands instead of file names


@register_operator
class PackKaldiOperator(Operator):
    """Export CutSet in Kaldi format (wav.scp, segments, text, utt2spk, spk2utt).

    ``wav.scp`` lists file names by default, which WeNet, FunASR and similar
    toolkits read in any format. Kaldi's own tools accept only 16-bit PCM WAV
    files, and VoxKitchen writes 32-bit WAV: set ``ffmpeg_pipe: true`` for them.
    """

    name = "pack_kaldi"
    config_cls = PackKaldiConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False
    reads_audio_bytes = False
    exports_audio_paths = True
    optional_reads: ClassVar[list[str]] = ["supervisions.text", "supervisions.speaker"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackKaldiConfig)
        input_cuts = list(cuts)
        out = Path(self.config.output_dir or str(self.ctx.stage_dir / "kaldi_output"))
        out.mkdir(parents=True, exist_ok=True)

        has_segments = any(cut.recording and not spans_whole_file(cut) for cut in input_cuts)
        recording_ids: dict[str, str] = {}  # wav.scp value → key
        wav_scp: dict[str, str] = {}
        segments: dict[str, str] = {}
        text: dict[str, str] = {}
        utt2spk: dict[str, str] = {}
        spk2utt: dict[str, list[str]] = {}

        for cut in input_cuts:
            utt = unused_name(_key(cut.id), utt2spk)
            audio = cut.recording.sources[0].source if cut.recording else "MISSING"
            channels = selected_channels(cut)
            if cut.recording and (self.config.ffmpeg_pipe or channels):
                audio = _ffmpeg_pipe(audio, channels)
            if has_segments and cut.recording:
                rec = recording_ids.get(audio)
                if rec is None:
                    rec = unused_name(_key(cut.recording.id), wav_scp)
                    recording_ids[audio] = rec
                    wav_scp[rec] = audio
                segments[utt] = f"{rec} {cut.start:.3f} {cut.start + cut.duration:.3f}"
            else:
                wav_scp[utt] = audio
            transcript = cut_text(cut) or ""
            text[utt] = " ".join(transcript.split())
            speaker = _key(next((s.speaker for s in cut.supervisions if s.speaker), "unknown"))
            utt2spk[utt] = speaker
            spk2utt.setdefault(speaker, []).append(utt)

        first = next((a for a in wav_scp.values() if a != "MISSING"), None)
        if first and not first.endswith("|") and not _kaldi_can_read(first):
            logger.info(
                "Kaldi itself reads only 16-bit PCM WAV files, unlike %s. "
                "Set ffmpeg_pipe: true if you use Kaldi's own tools",
                first,
            )
        _write(out / "wav.scp", wav_scp)
        _write(out / "text", text)
        _write(out / "utt2spk", utt2spk)
        _write(out / "spk2utt", {spk: " ".join(sorted(utts)) for spk, utts in spk2utt.items()})
        if segments:
            _write(out / "segments", segments)
        else:
            (out / "segments").unlink(missing_ok=True)  # left over from an earlier run

        return CutSet(input_cuts)
