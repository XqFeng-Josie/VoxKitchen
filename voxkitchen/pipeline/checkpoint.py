"""Resume / checkpoint helpers.

A stage is considered complete iff both ``cuts.jsonl.gz`` and ``_SUCCESS``
exist in its directory. The ``_SUCCESS`` marker is written by the runner
only after the manifest has been fully flushed to disk — a crash during
write leaves the manifest present but the marker absent, and the runner
will re-run the stage on the next attempt.

The marker stores a fingerprint of the configuration that produced the stage:
the ingest block plus the op and args of every stage up to and including it.
A checkpoint only counts if that fingerprint still matches, so editing an arg
and re-running recomputes the affected stages instead of reusing old results.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml
from pydantic import ValidationError

from voxkitchen.pipeline.spec import PipelineSpec

_STAGE_DIR_RE = re.compile(r"(\d{2,})_")


def stage_dir_name(index: int, name: str) -> str:
    """Return the canonical on-disk directory name: ``NN_<name>``."""
    return f"{index:02d}_{name}"


def load_run_snapshot(work_dir: Path) -> PipelineSpec | None:
    """Return the spec stored in ``run.yaml`` by the last run in ``work_dir``."""
    try:
        snapshot = yaml.safe_load((work_dir / "run.yaml").read_text(encoding="utf-8"))
        return PipelineSpec.model_validate(snapshot["spec"])
    except (OSError, yaml.YAMLError, ValidationError, KeyError, TypeError):
        return None


def existing_stage_dirs(work_dir: Path) -> list[Path]:
    """Return the stage directories of the last run in ``work_dir``, in order.

    Stages that were renamed or removed from the YAML leave their directories
    behind; ``run.yaml`` tells which ones are current.
    """
    spec = load_run_snapshot(work_dir)
    if spec is not None:
        dirs = [work_dir / stage_dir_name(i, s.name) for i, s in enumerate(spec.stages)]
        return [d for d in dirs if d.is_dir()]
    dirs = [d for d in work_dir.iterdir() if d.is_dir() and stage_index(d.name) is not None]
    return sorted(dirs, key=lambda d: (stage_index(d.name), d.name))


def adopt_unmarked_stages(work_dir: Path) -> None:
    """Give markers without a fingerprint the one of the config they ran with.

    Versions before 0.4 wrote empty markers. ``run.yaml`` still holds the config
    of that run, so later edits can be detected for those runs too.
    """
    spec = load_run_snapshot(work_dir)
    if spec is None:
        return
    for i, fingerprint in enumerate(stage_fingerprints(spec)):
        stage_dir = work_dir / stage_dir_name(i, spec.stages[i].name)
        marker = stage_dir / "_SUCCESS"
        if marker.exists() and not marker.read_text(encoding="utf-8").strip():
            write_success_marker(stage_dir, fingerprint)


def stage_fingerprints(spec: PipelineSpec) -> list[str]:
    """Return one cumulative config fingerprint per stage.

    Stage names are left out (they are already part of the directory name), and
    so is the run id: args such as ``./output/${run_id}`` must not make every
    run look different.
    """
    digest = hashlib.sha256()

    def _feed(obj: object) -> None:
        text = json.dumps(obj, sort_keys=True, default=str)
        if spec.run_id:
            text = text.replace(spec.run_id, "${run_id}")
        digest.update(text.encode("utf-8"))

    _feed(spec.ingest.model_dump(mode="json"))
    fingerprints: list[str] = []
    for stage in spec.stages:
        _feed({"op": stage.op, "args": stage.args})
        fingerprints.append(digest.hexdigest()[:16])
    return fingerprints


def write_success_marker(stage_dir: Path, fingerprint: str = "") -> None:
    """Write the ``_SUCCESS`` marker, recording the stage's config fingerprint."""
    # Atomic: a half-written marker would be empty, which counts as valid.
    tmp = stage_dir / "_SUCCESS.tmp"
    tmp.write_text(fingerprint, encoding="utf-8")
    tmp.replace(stage_dir / "_SUCCESS")


def stage_index(dir_name: str) -> int | None:
    """Return the index of a stage directory name, or None for other names."""
    match = _STAGE_DIR_RE.match(dir_name)
    return int(match[1]) if match else None


def invalidate_stages(work_dir: Path, start_idx: int) -> None:
    """Drop the ``_SUCCESS`` marker of every stage from ``start_idx`` onwards.

    This includes stages that are no longer in the YAML: put back later, they
    would otherwise pass for results of the current data.
    """
    for marker in work_dir.glob("*/_SUCCESS"):
        index = stage_index(marker.parent.name)
        if index is not None and index >= start_idx:
            marker.unlink()


def is_stage_complete(stage_dir: Path, fingerprint: str | None = None) -> bool:
    """Return True iff the stage finished and, if given, its config still matches.

    Markers written before fingerprints existed are empty and match anything.
    """
    marker = stage_dir / "_SUCCESS"
    if not marker.exists() or not (stage_dir / "cuts.jsonl.gz").exists():
        return False
    if fingerprint is None:
        return True
    recorded = marker.read_text(encoding="utf-8").strip()
    return recorded in ("", fingerprint)


def find_last_completed_stage(
    work_dir: Path, stage_names: list[str], fingerprints: list[str] | None = None
) -> int | None:
    """Return the index of the last contiguously-completed stage, or None.

    Scans stages in order and stops at the first gap — resume only restarts
    from the last known-good point, never "skips" an incomplete stage. With
    ``fingerprints``, a stage whose config changed counts as a gap.
    """
    last_complete: int | None = None
    for i, name in enumerate(stage_names):
        stage_dir = work_dir / stage_dir_name(i, name)
        if is_stage_complete(stage_dir, fingerprints[i] if fingerprints else None):
            last_complete = i
        else:
            break
    return last_complete
