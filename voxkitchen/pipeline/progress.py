"""Results of a stage, saved cut by cut while the stage runs.

An interrupted stage continues where it stopped, and a stage that runs again
because recordings were added only processes those. This works for operators that
handle every cut on its own (``parallelizable``).

``<stage_dir>/_progress/`` contains:

- ``stage.json``: what the results depend on besides the cut. If it differs, all
  results in the stage directory are outdated.
- ``<worker>-<random>.jsonl``: one line per finished cut, written by one worker:
  the key of the input cut, the files that the operator wrote for it, with size and
  modification time, and the list of output cuts. The last two are JSON, and tabs
  separate the three.
- ``done.jsonl.gz``: the same lines, merged when the stage is complete and before
  it runs again.

The key is a digest of the input cut and its audio, not its position or id. So a
result is only used again for the same input, whatever happened to other cuts.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import logging
import os
import shutil
import uuid
import zlib
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO

import soundfile as sf
from pydantic import TypeAdapter

import voxkitchen
from voxkitchen.operators.base import Operator
from voxkitchen.schema.cut import Cut

logger = logging.getLogger(__name__)

PROGRESS_DIR = "_progress"
_INPUT_FILE = "_input.json.gz"
_MERGED = "done.jsonl.gz"
_CUTS = TypeAdapter(list[Cut])


def cut_key(cut: Cut, work_dir: Path) -> str:
    """Return a digest of everything in ``cut`` that an operator can depend on.

    Audio written by a stage has a checksum. For files outside ``work_dir``, which can
    be terabytes and which anybody can edit, size and modification time have to do.
    """
    # Provenance has the time and run at which the cut was made.
    digest = hashlib.blake2b(cut.model_dump_json(exclude={"provenance"}).encode(), digest_size=16)
    if cut.recording is not None:
        for source in cut.recording.sources:
            if source.type == "file" and (
                cut.recording.checksum is None or not _is_inside(source.source, work_dir)
            ):
                digest.update(f"|{_size_and_time(source.source)}".encode())
    return digest.hexdigest()


def write_input_keys(work_dir: Path, keys: dict[str, str]) -> None:
    """Remember the key of every ingested cut."""
    tmp = work_dir / f"{_INPUT_FILE}.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        json.dump(keys, f)
    tmp.replace(work_dir / _INPUT_FILE)


def read_input_keys(work_dir: Path) -> dict[str, str] | None:
    """Return the keys of the cuts that the results in ``work_dir`` were made from."""
    try:
        with gzip.open(work_dir / _INPUT_FILE, "rt", encoding="utf-8") as f:
            keys: dict[str, str] = json.load(f)
            return keys
    except (OSError, EOFError, ValueError):
        return None  # no run yet, or one of an older version


def prepare_stage_dir(stage_dir: Path) -> None:
    """Empty ``stage_dir`` except for results that the stage may be able to use."""
    if not (stage_dir / PROGRESS_DIR).is_dir():
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True)
        return
    for path in stage_dir.iterdir():
        if not path.is_dir():
            path.unlink()


def discard_progress(stage_dir: Path) -> None:
    """Delete the saved results and the files that belong to them."""
    if (stage_dir / PROGRESS_DIR).is_dir():
        for path in stage_dir.iterdir():
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


class StageProgress:
    """The saved results in one stage directory."""

    def __init__(
        self, stage_dir: Path, *, op_cls: type[Operator], config_json: str, run_id: str
    ) -> None:
        self._stage_dir = stage_dir
        self._dir = stage_dir / PROGRESS_DIR
        config_files = _config_files(json.loads(config_json))
        if run_id:  # e.g. in ./output/${run_id}, which must not make every run look different
            config_json = config_json.replace(run_id, "${run_id}")
        identity = json.dumps(
            {
                "op": op_cls.name,
                "config": config_json,
                "config_files": config_files,
                "version": voxkitchen.__version__,
                "code": _code_digest(op_cls),
                "dir": str(stage_dir),  # the results contain paths that begin with it
            }
        )
        identity_file = self._dir / "stage.json"
        try:
            outdated = identity_file.read_text(encoding="utf-8") != identity
        except OSError:
            outdated = True
        if outdated:
            discard_progress(stage_dir)
            self._dir.mkdir(parents=True, exist_ok=True)
            identity_file.write_text(identity, encoding="utf-8")

    def load(self, keys: Collection[str]) -> dict[str, list[Cut]]:
        """Return the saved results for those ``keys`` that have usable ones.

        A result is not usable if a file that belongs to it was changed or deleted since,
        for example by garbage collection or by the result for another version of the cut.

        Results for other cuts are kept as well: somebody who tries out filter conditions
        wants them back. Only those with files in the stage directory are deleted
        together with these files, which can be large.
        """
        found: dict[str, list[Cut]] = {}
        used_files: set[str] = set()
        unused_files: set[str] = set()

        def kept() -> Iterator[str]:
            seen: set[str] = set()
            for line in self._lines():
                try:
                    key, files_json, cuts_json = line.split("\t")
                    files = json.loads(files_json)
                    cuts = _CUTS.validate_json(cuts_json)
                except ValueError:  # the last line of a worker that was killed
                    continue
                own_files = {path for path in files if _is_inside(path, self._stage_dir)}
                valid = all(_size_and_time(path) == state for path, state in files.items())
                if not valid or (own_files and key not in keys):
                    unused_files.update(own_files)
                elif key not in seen:
                    seen.add(key)
                    used_files.update(own_files)
                    if key in keys:
                        found[key] = cuts
                    yield line

        tmp = self._write_merged(kept())
        for path in unused_files - used_files:
            Path(path).unlink(missing_ok=True)
        self._replace_all_with(tmp)
        return found

    def new_file(self, worker: int) -> Path:
        """Return the file for the results of one worker."""
        return self._dir / f"{worker}-{uuid.uuid4().hex[:8]}.jsonl"

    def merge(self) -> None:
        """Merge the files of all workers into one compressed file."""
        self._replace_all_with(self._write_merged(self._lines()))

    def _lines(self) -> Iterator[str]:
        """Yield the lines of all files."""
        for path in [self._dir / _MERGED, *sorted(self._dir.glob("*.jsonl"))]:
            if not path.exists():
                continue
            opener = gzip.open if path.suffix == ".gz" else open
            try:
                # A write that was cut short can end inside a character.
                with opener(path, "rt", encoding="utf-8", errors="replace") as f:
                    yield from f
            except (EOFError, OSError, zlib.error) as exc:
                logger.warning("cannot read all saved results in %s: %s", path, exc)

    def _write_merged(self, lines: Iterable[str]) -> Path:
        tmp = self._dir / f"{_MERGED}.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
            f.writelines(lines)
        return tmp

    def _replace_all_with(self, merged: Path) -> None:
        merged.replace(self._dir / _MERGED)
        for path in self._dir.glob("*.jsonl"):
            path.unlink()


def _code_digest(op_cls: type[Operator]) -> str:
    """Digest of the operator's source file, which plugin authors change often."""
    try:
        source = inspect.getsourcefile(op_cls)
        return hashlib.blake2b(Path(source or "").read_bytes(), digest_size=16).hexdigest()
    except (OSError, TypeError):  # defined interactively
        return ""


def _config_files(value: Any) -> dict[str, Any]:
    """Return the state of the files and folders named in a config, except outputs.

    For example folders with noise recordings, reference audio and local models.
    """
    states: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if not key.startswith("output"):
                states.update(_config_files(item))
    elif isinstance(value, list):
        for item in value:
            states.update(_config_files(item))
    elif isinstance(value, str) and os.path.isdir(value):
        for folder, subfolders, names in os.walk(value):
            subfolders[:] = [name for name in subfolders if name != "__pycache__"]
            for name in names:
                path = os.path.join(folder, name)
                states[path] = _size_and_time(path)
    elif isinstance(value, str) and os.path.isfile(value):
        states[value] = _size_and_time(value)
    return dict(sorted(states.items()))


def save_result(file: TextIO, key: str, cut: Cut, result: list[Cut]) -> None:
    """Append the result for the input cut ``cut``. It survives if the process is killed."""
    files = {
        path: _size_and_time(path)
        for path in _named_paths(result) - _named_paths([cut])
        if os.path.isfile(path)
    }
    cuts = ",".join(out.model_dump_json() for out in result)
    file.write(f"{key}\t{json.dumps(files)}\t[{cuts}]\n")
    file.flush()


def add_checksums(cuts: Iterable[Cut], stage_dir: Path) -> list[Cut]:
    """Set the checksum of recordings whose audio was written in ``stage_dir``.

    If the same audio is written again, later stages can use their results again.
    """
    out: list[Cut] = []
    for cut in cuts:
        recording = cut.recording
        own = (
            [s.source for s in recording.sources if _is_inside(s.source, stage_dir)]
            if recording
            else []
        )
        if recording is not None and own:
            digest = hashlib.blake2b("|".join(map(_audio_digest, own)).encode(), digest_size=16)
            checksum = f"samples-blake2b:{digest.hexdigest()}"
            recording = recording.model_copy(update={"checksum": checksum})
            cut = cut.model_copy(update={"recording": recording})
        out.append(cut)
    return out


def _audio_digest(path: str) -> str:
    """Return a digest of the samples in an audio file.

    The bytes of the file differ every time it is written: libsndfile stores the time
    in the header of WAV files with float samples, and ffmpeg a random number in Ogg.
    """
    digest = hashlib.blake2b(digest_size=16)
    try:
        with sf.SoundFile(path) as audio:
            digest.update(f"{audio.samplerate} {audio.channels} ".encode())
            while len(block := audio.buffer_read(1 << 18, dtype="float32")):
                digest.update(block)
    except sf.LibsndfileError:  # a format that only ffmpeg can read
        digest = hashlib.blake2b(Path(path).read_bytes(), digest_size=16)
    return digest.hexdigest()


def _named_paths(cuts: Iterable[Cut]) -> set[str]:
    """Return everything in ``cuts`` that can be the path of a file, e.g. of features."""
    names: set[str] = set()
    for cut in cuts:
        if cut.recording is not None:
            names.update(source.source for source in cut.recording.sources)
        names.update(value for value in cut.custom.values() if isinstance(value, str))
    return names


def _size_and_time(path: str) -> list[int] | None:
    try:
        stat = os.stat(path)
        return [stat.st_size, stat.st_mtime_ns]
    except OSError:
        return None


def _is_inside(path: str, directory: Path) -> bool:
    return os.path.abspath(path).startswith(os.path.join(os.path.abspath(directory), ""))
