"""DirScanIngestSource: scan a directory of audio files → CutSet."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from voxkitchen.ingest.base import IngestConfig, IngestSource
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import detect_audio_files, recording_from_file
from voxkitchen.utils.time import now_utc

logger = logging.getLogger(__name__)


class DirScanConfig(IngestConfig):
    root: str
    recursive: bool = True
    reference_text_glob: str | None = None  # e.g. "*.txt" — load paired reference for CER


class DirScanIngestSource(IngestSource):
    name = "dir"
    config_cls = DirScanConfig

    def run(self) -> CutSet:
        assert isinstance(self.config, DirScanConfig)
        root = Path(self.config.root)
        if not root.is_dir():
            raise FileNotFoundError(f"audio directory not found: {root}")

        audio_files = _without_run_dirs(
            detect_audio_files(root, recursive=self.config.recursive), root
        )
        if not audio_files:
            logger.warning("no audio files found under %s", root)

        ids = assign_unique_ids(audio_files, root)
        references = (
            pair_reference_texts(audio_files, self.config.reference_text_glob)
            if self.config.reference_text_glob
            else {}
        )
        cuts: list[Cut] = []
        unreadable: list[Path] = []
        for audio_path in audio_files:
            try:
                rec = recording_from_file(audio_path, recording_id=ids[audio_path])
            except Exception as exc:
                # One corrupt download must not abort a 100k-file ingest.
                logger.warning("skipping unreadable audio file %s: %s", audio_path, exc)
                unreadable.append(audio_path)
                continue
            custom: dict[str, str] = {}
            if audio_path in references:
                custom["reference_text"] = (
                    references[audio_path].read_text(encoding="utf-8").strip()
                )
            cut = Cut(
                id=rec.id,
                recording_id=rec.id,
                start=0.0,
                duration=rec.duration,
                recording=rec,
                supervisions=[],
                custom=custom,
                provenance=Provenance(
                    source_cut_id=None,
                    generated_by="dir_scan",
                    stage_name=self.ctx.stage_name,
                    created_at=now_utc(),
                    pipeline_run_id=self.ctx.pipeline_run_id,
                ),
            )
            cuts.append(cut)

        if unreadable:
            if not cuts:
                raise ValueError(
                    f"none of the {len(unreadable)} audio file(s) under {root} could be read; "
                    f"first failure: {unreadable[0]}"
                )
            logger.warning(
                "ingested %d file(s), skipped %d unreadable file(s) under %s",
                len(cuts),
                len(unreadable),
                root,
            )
        return CutSet(cuts)


def _is_run_dir(directory: Path) -> bool:
    """True if the directory holds the ``run.yaml`` that the pipeline runner writes."""
    try:
        with (directory / "run.yaml").open(encoding="utf-8") as f:
            return "__voxkitchen_snapshot__" in f.readline()
    except (OSError, UnicodeDecodeError):
        return False


def _without_run_dirs(files: list[Path], root: Path) -> list[Path]:
    """Leave out audio written by earlier runs whose ``work_dir`` is below ``root``."""
    run_dirs: dict[Path, Path | None] = {root: None}  # directory → the run it belongs to

    def _run_dir(directory: Path) -> Path | None:
        if directory not in run_dirs:
            run_dirs[directory] = (
                directory if _is_run_dir(directory) else _run_dir(directory.parent)
            )
        return run_dirs[directory]

    kept = [path for path in files if _run_dir(path.parent) is None]
    for run_dir in sorted({d for d in run_dirs.values() if d is not None}):
        logger.info("skipping %s: results of an earlier run", run_dir)
    return kept


def assign_unique_ids(files: list[Path], root: Path) -> dict[Path, str]:
    """Map each file to a cut id that is unique within this scan.

    A file whose stem is unique keeps it (``001.wav`` → ``001``). When stems
    repeat, as in the common ``speaker/001.wav`` layout, every file sharing
    that stem is named after its path relative to ``root``
    (``spk1/001.wav`` → ``spk1-001``).

    Operators name derived audio after the cut id, so two cuts sharing an id
    would overwrite each other's audio.
    """
    stem_counts = Counter(p.stem for p in files)
    ids = {p: p.stem for p in files if stem_counts[p.stem] == 1}
    used = set(ids.values())
    for path in files:
        if path in ids:
            continue
        base = "-".join(path.relative_to(root).with_suffix("").parts)
        # Same path, different extension (a.wav + a.flac), or a "-" clash.
        candidate, n = base, 1
        if candidate in used:
            candidate = f"{base}-{path.suffix.lstrip('.').lower()}"
        while candidate in used:
            n += 1
            candidate = f"{base}-{n}"
        ids[path] = candidate
        used.add(candidate)
    return ids


def pair_reference_texts(audio_files: list[Path], glob_pattern: str) -> dict[Path, Path]:
    """Map audio files to the reference text file that belongs to them.

    Files matching ``glob_pattern`` in the same directory are paired by name:
    ``a.wav`` matches ``a.txt`` first, then ``a.<anything>.txt`` unless that is
    the exact match of another recording (``a.far.wav``). A single reference
    next to a single audio file is also accepted whatever its name. Everything
    else stays unpaired: a wrong transcript would silently corrupt CER/WER, a
    missing one is visible.
    """
    by_dir: dict[Path, list[Path]] = {}
    for path in audio_files:
        by_dir.setdefault(path.parent, []).append(path)

    pairs: dict[Path, Path] = {}
    for directory, audio in by_dir.items():
        candidates = sorted(directory.glob(glob_pattern))
        exact = {c.stem: c for c in reversed(candidates)}
        audio_stems = {p.stem for p in audio}
        # "a.ref.txt" → "a"; the longest matching recording name wins.
        by_prefix: dict[str, Path] = {}
        for candidate in reversed(candidates):
            prefix = candidate.stem
            while prefix not in audio_stems and "." in prefix:
                prefix = prefix.rpartition(".")[0]
            if candidate.stem not in audio_stems:
                by_prefix[prefix] = candidate
        for path in audio:
            match = exact.get(path.stem) or by_prefix.get(path.stem)
            if match is None and len(candidates) == len(audio) == 1:
                match = candidates[0]
            if match is not None:
                pairs[path] = match
    return pairs
