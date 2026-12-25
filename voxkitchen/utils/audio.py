"""Audio loading, saving, and file detection utilities.

Thin wrappers around soundfile that standardize the interface for
VoxKitchen's audio-processing operators.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voxkitchen.schema.cut import Cut
from voxkitchen.schema.recording import AudioSource, Recording
from voxkitchen.schema.supervision import Supervision

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".wma", ".aac"}

# Formats libsndfile cannot open. These fall back to the ffmpeg binary.
_FFMPEG_ONLY_EXTENSIONS = {".m4a", ".wma", ".aac"}

# Formats in which ffmpeg does not find an exact position: raw AAC has neither
# duration nor seek table, WMA jumps to the nearest packet. These are decoded
# from the beginning.
_NO_INDEX_EXTENSIONS = {".aac", ".wma"}


def recording_from_file(path: Path, recording_id: str | None = None) -> Recording:
    """Read audio metadata from a file and return a Recording."""
    try:
        info = sf.info(str(path))
        sample_rate, num_samples, channels = info.samplerate, info.frames, info.channels
    except sf.LibsndfileError:
        if path.suffix.lower() not in _FFMPEG_ONLY_EXTENSIONS:
            raise
        sample_rate, num_samples, channels = _probe_with_ffmpeg(path)
    return Recording(
        id=recording_id or path.stem,
        sources=[AudioSource(type="file", channels=list(range(channels)), source=str(path))],
        sampling_rate=sample_rate,
        num_samples=num_samples,
        duration=num_samples / sample_rate,
        num_channels=channels,
    )


def _probe_with_ffmpeg(path: Path) -> tuple[int, int, int]:
    """Return ``(sample_rate, num_samples, channels)`` via ffprobe."""
    import ffmpeg

    probe = ffmpeg.probe(str(path), select_streams="a:0")
    if not probe["streams"]:
        raise ValueError(f"no audio stream in {path}")
    stream = probe["streams"][0]
    sample_rate, channels = int(stream["sample_rate"]), int(stream["channels"])
    if path.suffix.lower() in _NO_INDEX_EXTENSIONS:
        raw, _ = (
            ffmpeg.input(str(path))
            .output("pipe:", format="s16le", ac=1, ar=sample_rate)
            .run(capture_stdout=True, capture_stderr=True)
        )
        return sample_rate, len(raw) // 2, channels
    duration = float(stream.get("duration") or probe["format"]["duration"])
    return sample_rate, int(duration * sample_rate), channels


def ffmpeg_cut_options(cut: Cut) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ffmpeg ``(input options, output options)`` that select the cut's audio."""
    assert cut.recording is not None
    in_opts: dict[str, Any] = {}
    filters = []
    if not spans_whole_file(cut):
        if Path(cut.recording.sources[0].source).suffix.lower() in _NO_INDEX_EXTENSIONS:
            # Count samples: the timestamps of these files do not start at 0.
            first = round(cut.start * cut.recording.sampling_rate)
            count = round(cut.duration * cut.recording.sampling_rate)
            filters.append(f"atrim=start_sample={first}:end_sample={first + count}")
            filters.append("asetpts=PTS-STARTPTS")
        else:
            in_opts = {"ss": cut.start, "t": cut.duration}
    channels = selected_channels(cut)
    if channels is not None:
        filters.append(ffmpeg_channel_filter(channels))
    return in_opts, {"af": ",".join(filters)} if filters else {}


def ffmpeg_channel_filter(channels: list[int]) -> str:
    """Return the ffmpeg audio filter that keeps only ``channels``, counted from 0."""
    outputs = "|".join(f"c{i}=c{channel}" for i, channel in enumerate(channels))
    return f"pan={len(channels)}c|{outputs}"


def _decode_with_ffmpeg(cut: Cut) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """Decode a cut of an ffmpeg-only format to float32 samples."""
    import ffmpeg

    assert cut.recording is not None
    in_opts, out_opts = ffmpeg_cut_options(cut)
    channels = len(selected_channels(cut) or range(cut.recording.num_channels))
    raw, _ = (
        ffmpeg.input(cut.recording.sources[0].source, **in_opts)
        .output("pipe:", format="f32le", ac=channels, ar=cut.recording.sampling_rate, **out_opts)
        .run(capture_stdout=True, capture_stderr=True)
    )
    audio: np.ndarray[tuple[int, ...], np.dtype[np.float32]] = np.frombuffer(
        raw, dtype=np.float32
    ).copy()
    return audio if channels == 1 else audio.reshape(-1, channels)


def load_audio_for_cut(cut: Cut) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], int]:
    """Load audio samples for a Cut from its embedded Recording.

    Respects ``cut.start`` and ``cut.duration`` — only reads the relevant
    slice from disk (important for long source files with many short cuts) — and
    ``cut.channel``.

    Returns (audio_float32, sample_rate).
    """
    if cut.recording is None:
        raise ValueError(f"cut {cut.id!r} has no embedded recording")
    source_path = cut.recording.sources[0].source
    sr = cut.recording.sampling_rate
    if Path(source_path).suffix.lower() in _FFMPEG_ONLY_EXTENSIONS:
        return _decode_with_ffmpeg(cut), sr
    start_frame = int(cut.start * sr)
    num_frames = int(cut.duration * sr)
    audio, sr = sf.read(
        source_path,
        dtype="float32",
        start=start_frame,
        frames=num_frames,
    )
    return _select_channels(audio, cut), int(sr)


def selected_channels(cut: Cut) -> list[int] | None:
    """Return the channels of the file that ``cut.channel`` selects, counted from 0.

    None means all of them.
    """
    if cut.channel is None or cut.recording is None:
        return None
    wanted = cut.channel if isinstance(cut.channel, list) else [cut.channel]
    present = cut.recording.sources[0].channels or list(range(cut.recording.num_channels))
    missing = [c for c in wanted if c not in present]
    if missing:
        raise ValueError(f"cut {cut.id!r} selects channels {missing}, the file has {present}")
    indices = [present.index(c) for c in wanted]
    return None if indices == list(range(len(present))) else indices


def _select_channels(
    audio: np.ndarray[tuple[int, ...], np.dtype[np.float32]], cut: Cut
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    channels = selected_channels(cut)
    if channels is None or audio.ndim == 1:
        return audio
    return audio[:, channels[0]] if len(channels) == 1 else audio[:, channels]


def spans_whole_file(cut: Cut) -> bool:
    """True if the cut's audio is all of its file.

    False for segments that only exist as a time range, such as VAD output that
    was not written to files of its own, and for single channels of a file.
    Exporters must slice those.
    """
    return (
        cut.recording is not None
        and selected_channels(cut) is None
        and cut.start == 0
        and abs(cut.duration - cut.recording.duration) < 1e-3
    )


def cut_wav_bytes(cut: Cut) -> bytes:
    """Return exactly the cut's audio as the bytes of a WAV file.

    WAV sources keep their sample format: 32-bit float files may hold peaks above
    1.0, which 16 bits would clip. Everything else becomes 16-bit PCM.
    """
    audio, sample_rate = load_audio_for_cut(cut)
    assert cut.recording is not None  # load_audio_for_cut raises otherwise
    source = cut.recording.sources[0].source
    subtype = "PCM_16"
    if Path(source).suffix.lower() == ".wav":
        source_subtype = sf.info(source).subtype
        if source_subtype in {"PCM_24", "PCM_32", "FLOAT"}:
            subtype = source_subtype
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def origin_span(cut: Cut) -> tuple[float, float]:
    """Return where the cut starts and ends in the original recording, in seconds."""
    file_start = float(cut.custom.get("origin_start", 0.0))
    speed = 1.0
    if cut.recording is not None and cut.recording.duration > 0 and "origin_end" in cut.custom:
        original_duration = float(cut.custom["origin_end"]) - file_start
        # Smaller differences are rounding.
        if original_duration > 0 and abs(original_duration - cut.recording.duration) > 0.005:
            speed = original_duration / cut.recording.duration
    start = file_start + cut.start * speed
    return start, start + cut.duration * speed


def with_origin(cut: Cut, *, tempo: float = 1.0) -> dict[str, Any]:
    """Return a copy of ``cut.custom`` recording where the cut sits in the source file.

    Operators that write a cut's audio to a new file start again at 0 s, which
    loses the position. ``origin_start``/``origin_end`` keep it, in seconds of
    the original recording. Offsets add up through chains such as
    trim → resample → VAD → extract. If the current file plays faster or slower
    than the original, its length differs from the range it stands for, and
    positions in it are scaled accordingly.

    ``word_alignments`` are relative to the cut, so they only change when the
    audio is played ``tempo`` times faster.
    """
    custom = dict(cut.custom) if cut.custom else {}
    start, end = origin_span(cut)
    custom["origin_start"] = round(start, 3)
    custom["origin_end"] = round(end, 3)
    if tempo != 1.0 and custom.get("word_alignments"):
        custom["word_alignments"] = [
            {**w, "start": round(w["start"] / tempo, 3), "end": round(w["end"] / tempo, 3)}
            for w in custom["word_alignments"]
        ]
    return custom


def rebase_supervisions(cut: Cut, recording: Recording, *, tempo: float = 1.0) -> list[Supervision]:
    """Return the cut's supervisions for a new file that holds only the cut's audio.

    Supervision times are relative to the recording. When an operator writes a
    cut to its own file, that file starts where the cut started, so the times
    must be shifted by ``cut.start``, scaled if the audio is played ``tempo``
    times faster, clipped to the file, and linked to the new recording.

    A supervision that does not overlap the cut is given the whole file rather
    than being dropped with its text.
    """
    rebased = []
    for sup in cut.supervisions:
        start = max((sup.start - cut.start) / tempo, 0.0)
        end = min((sup.start + sup.duration - cut.start) / tempo, recording.duration)
        if end <= start:
            start, end = 0.0, recording.duration
        rebased.append(
            sup.model_copy(
                update={
                    "recording_id": recording.id,
                    "start": round(start, 3),
                    "duration": round(end - start, 3),
                }
            )
        )
    return rebased


def save_audio(
    path: Path, audio: np.ndarray[tuple[int, ...], np.dtype[np.float32]], sample_rate: int
) -> None:
    """Write audio samples to a file. Parent dirs created automatically.

    WAV files are written as 32-bit float to preserve sample precision.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    subtype = "PCM_16"
    if path.suffix.lower() == ".wav":
        subtype = "FLOAT"
    sf.write(str(path), audio, sample_rate, subtype=subtype)


def detect_audio_files(root: Path, *, recursive: bool = True) -> list[Path]:
    """Find audio files under a directory, sorted by name."""
    if recursive:
        files = [p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()]
    else:
        files = [p for p in root.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()]
    return sorted(files)
