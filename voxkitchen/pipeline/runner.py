"""The pipeline runner: orchestrates stages end-to-end.

The runner is the only module that knows about all the other pipeline
pieces at once. It:

1. Resolves the ingest source and produces the initial CutSet.
2. Computes the GC plan.
3. Detects resume point (highest contiguously-completed stage).
4. For each remaining stage:
   a. Instantiates the operator.
   b. Picks an executor based on ``operator.device``.
   c. Runs the operator over the CutSet.
   d. Writes output manifest + _SUCCESS marker.
   e. Runs GC for anything the just-finished stage unblocks.
5. Empties trash on success.

All state is on disk under ``work_dir`` so any crash leaves a resumable tree.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

from voxkitchen.ingest import get_ingest_source, ingest_config
from voxkitchen.operators.registry import UnknownOperatorError, get_operator
from voxkitchen.pipeline.checkpoint import (
    adopt_unmarked_stages,
    find_last_completed_stage,
    invalidate_stages,
    is_stage_complete,
    load_run_snapshot,
    stage_dir_name,
    stage_fingerprints,
    stage_index,
    write_success_marker,
)
from voxkitchen.pipeline.context import RunContext
from voxkitchen.pipeline.executor import make_executor, usable_cores
from voxkitchen.pipeline.gc import compute_gc_plan, empty_trash, run_gc
from voxkitchen.pipeline.progress import (
    cut_key,
    discard_progress,
    prepare_stage_dir,
    read_input_keys,
    write_input_keys,
)
from voxkitchen.pipeline.spec import PipelineSpec, StageSpec
from voxkitchen.runtime.dispatch import StageDispatchFailure, dispatch_stage_to_env
from voxkitchen.runtime.env_resolver import current_env, resolve_env
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.io import SCHEMA_VERSION, HeaderRecord

logger = logging.getLogger(__name__)


class StageFailedError(RuntimeError):
    """Raised when a stage cannot be completed."""

    def __init__(self, stage_name: str, cause: BaseException) -> None:
        self.stage_name = stage_name
        self.cause = cause
        super().__init__(f"stage {stage_name!r} failed: {cause}")


def _default_num_cpu_workers() -> int:
    """Choose the default CPU parallelism when YAML leaves it as null."""
    return usable_cores()


def _run_stage_in_process(
    *,
    stage: StageSpec,
    cuts: CutSet,
    ctx: RunContext,
    run_id: str,
) -> CutSet:
    """Classic in-process execution: load op, validate, run executor, persist.

    Writes the stage output manifest and `_stats.json`. The caller is
    responsible for the `_SUCCESS` marker and GC.
    """
    stage_dir = ctx.stage_dir
    n_input = len(cuts)
    t_start = time.monotonic()
    op_cls = get_operator(stage.op)
    op_cfg = op_cls.config_cls.model_validate(stage.args)
    executor = make_executor(op_cls.device, ctx)
    result = executor.run(op_cls, op_cfg, cuts, ctx)
    wall_time = time.monotonic() - t_start

    header = HeaderRecord(
        schema_version=SCHEMA_VERSION,
        created_at=datetime.now(tz=timezone.utc),
        pipeline_run_id=run_id,
        stage_name=stage.name,
    )
    result.to_jsonl_gz(stage_dir / "cuts.jsonl.gz", header)
    write_stage_stats(
        stage_dir=stage_dir,
        stage_name=stage.name,
        operator=stage.op,
        wall_time=wall_time,
        cuts_in=n_input,
        cuts_out=len(result),
        cuts_reused=executor.reused,
    )
    return result


def _run_stage_in_subprocess(
    *,
    stage: StageSpec,
    cuts: CutSet,
    ctx: RunContext,
    target_env: str,
    idx: int,
    stage_names: list[str],
    work_dir: Path,
    run_id: str,
) -> CutSet:
    """Cross-env execution: write input to disk, spawn stage_runner, read output.

    The subprocess itself writes ``cuts.jsonl.gz`` and ``_stats.json`` to
    ``ctx.stage_dir``. We only need to (a) make sure the input is on disk,
    (b) dispatch, (c) reload the output into memory for the next stage.

    Ingest output does not land on disk automatically; when dispatching
    stage 0 cross-env we materialize it at ``ctx.stage_dir/_input.jsonl.gz``.
    Later stages use the previous stage's ``cuts.jsonl.gz`` directly —
    that file is already persisted by whichever executor produced it.
    """
    stage_dir = ctx.stage_dir
    output_path = stage_dir / "cuts.jsonl.gz"

    # Locate (or create) the input manifest the subprocess should read.
    if idx == 0:
        input_path = stage_dir / "_input.jsonl.gz"
    else:
        prev_dir = work_dir / stage_dir_name(idx - 1, stage_names[idx - 1])
        input_path = prev_dir / "cuts.jsonl.gz"

    # Always rewritten: a file from an earlier run holds the previous ingest.
    if idx == 0 or not input_path.exists():
        header = HeaderRecord(
            schema_version=SCHEMA_VERSION,
            created_at=datetime.now(tz=timezone.utc),
            pipeline_run_id=run_id,
            stage_name=f"_input:{stage.name}",
        )
        cuts.to_jsonl_gz(input_path, header)

    try:
        dispatch_stage_to_env(
            target_env=target_env,
            op_name=stage.op,
            config_args=dict(stage.args),
            input_path=input_path,
            output_path=output_path,
            ctx=ctx,
        )
    except StageDispatchFailure as exc:
        raise StageFailedError(stage.name, exc) from exc

    if not output_path.exists():
        raise StageFailedError(
            stage.name,
            FileNotFoundError(
                f"subprocess for {stage.op!r} in env {target_env!r} exited 0 "
                f"but did not produce {output_path}"
            ),
        )
    return CutSet.from_jsonl_gz(output_path)


def write_stage_stats(
    *,
    stage_dir: Path,
    stage_name: str,
    operator: str,
    wall_time: float,
    cuts_in: int,
    cuts_out: int,
    cuts_reused: int,
    env: str | None = None,
) -> None:
    """Write per-stage execution statistics to _stats.json.

    ``cuts_reused`` of the ``cuts_in`` had results from an earlier attempt. The
    throughput leaves them out, assuming that they have the usual share of the output.
    """
    share_done = (cuts_in - cuts_reused) / cuts_in if cuts_in else 0.0
    throughput = cuts_out * share_done / wall_time if wall_time > 0 else 0.0
    stats: dict[str, object] = {
        "stage_name": stage_name,
        "operator": operator,
        "wall_time_seconds": round(wall_time, 2),
        "cuts_in": cuts_in,
        "cuts_out": cuts_out,
        "cuts_reused": cuts_reused,
        "throughput_cuts_per_sec": round(throughput, 2),
    }
    if env is not None:
        stats["env"] = env
    (stage_dir / "_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def _write_run_snapshot(work_dir: Path, spec: PipelineSpec, run_id: str) -> None:
    snapshot = {
        "__voxkitchen_snapshot__": True,
        "run_id": run_id,
        "spec": spec.model_dump(mode="json"),
    }
    (work_dir / "run.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")


def run_pipeline(
    spec: PipelineSpec,
    *,
    stop_at: str | None = None,
    resume_from: str | None = None,
    keep_intermediates: bool = False,
) -> None:
    """Execute a pipeline end-to-end with resume support.

    Stages already completed in ``spec.work_dir`` with the same configuration
    are reused; everything from the first missing or changed stage is re-run.

    ``stop_at`` — if set, stop after this stage name successfully completes.
    ``resume_from`` — if set, re-run this stage and everything after it, even
        if they already completed. If an earlier stage is incomplete or its
        configuration changed, the run starts there instead.
    ``keep_intermediates`` — override ``spec.gc_mode`` to ``"keep"``.
    """
    work_dir = Path(spec.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    gc_mode = "keep" if keep_intermediates else spec.gc_mode

    # Prefer the run_id stored in the spec (set by the loader); fall back to path heuristic.
    run_id = spec.run_id if spec.run_id else _extract_run_id(spec.work_dir)

    base_ctx = RunContext(
        work_dir=work_dir,
        pipeline_run_id=run_id,
        stage_index=0,
        stage_name="ingest",
        num_gpus=spec.num_gpus,
        num_cpu_workers=spec.num_cpu_workers or _default_num_cpu_workers(),
        gc_mode=gc_mode,
        device="cpu",
    )

    stage_names = [s.name for s in spec.stages]
    gc_plan = compute_gc_plan(spec)

    # Everything that can fail because of a typo comes before the first change to
    # work_dir, so that a mistake does not cost the results of earlier stages.
    _check_stage_args(spec)
    _check_work_dir_owner(spec, work_dir)
    adopt_unmarked_stages(work_dir)  # needs the previous run.yaml
    fingerprints = stage_fingerprints(spec)
    if stop_at is not None and stop_at not in stage_names:
        raise StageFailedError(
            stop_at, ValueError(f"unknown stage {stop_at!r}, available: {stage_names}")
        )
    start_idx = _resolve_start_index(spec, work_dir, stage_names, fingerprints, resume_from)
    ingested: CutSet | None = None
    if start_idx > 0:
        ingested = _changed_input(spec, base_ctx)
        if ingested is not None:
            start_idx = 0
    if stop_at is not None and stage_names.index(stop_at) < start_idx:
        logger.info("stage %s already complete in %s, nothing to run", stop_at, work_dir)
        return
    if start_idx == len(stage_names):
        logger.info(
            "all %d stages already complete in %s, nothing to run "
            "(use --resume-from %s or another --work-dir to recompute)",
            start_idx,
            work_dir,
            stage_names[0],
        )

    if start_idx == 0:
        # Fresh run — perform ingest
        current_cuts = _run_ingest(spec, base_ctx) if ingested is None else ingested
        _check_unique_ids(current_cuts, stage_name="ingest", fatal=True)
        _check_input_survives(spec, current_cuts, work_dir)
    else:
        # Resume — load the manifest from the stage just before start_idx.
        prev_idx = start_idx - 1
        prev_dir = work_dir / stage_dir_name(prev_idx, stage_names[prev_idx])
        prev_manifest = prev_dir / "cuts.jsonl.gz"
        if not prev_manifest.exists():
            raise StageFailedError(
                stage_names[start_idx],
                FileNotFoundError(
                    f"cannot resume: prior stage {stage_names[prev_idx]!r} "
                    f"has no manifest at {prev_manifest}"
                ),
            )
        logger.info("resuming from stage %s", prev_dir.name)
        current_cuts = CutSet.from_jsonl_gz(prev_manifest)

    _write_run_snapshot(work_dir, spec, run_id)
    if resume_from is not None:
        for idx in range(stage_names.index(resume_from), len(stage_names)):
            discard_progress(work_dir / stage_dir_name(idx, stage_names[idx]))
    if start_idx < len(stage_names):
        invalidate_stages(work_dir, start_idx)
    if start_idx == 0:  # not earlier: old results must not pass for those of this input
        write_input_keys(work_dir, {cut.id: cut_key(cut, work_dir) for cut in current_cuts})

    # Execute remaining stages
    for idx in range(start_idx, len(spec.stages)):
        stage = spec.stages[idx]
        stage_ctx = replace(base_ctx, stage_index=idx, stage_name=stage.name)
        stage_dir = stage_ctx.stage_dir
        n_input = len(current_cuts)
        # Remove what an interrupted or outdated attempt left behind, except for
        # results of single cuts. An operator that receives no cuts does not run, so
        # an old export would otherwise stay and look like the result of this run.
        prepare_stage_dir(stage_dir)
        try:
            target_env = resolve_env(stage.op)
        except Exception as exc:
            raise StageFailedError(stage.name, exc) from exc
        here = current_env()
        logger.info(
            "stage [%d/%d] %s  (%s, %d cuts in, env=%s%s)",
            idx + 1,
            len(spec.stages),
            stage.name,
            stage.op,
            n_input,
            target_env,
            "" if target_env == here else f" ← dispatched from {here}",
        )

        if n_input == 0:
            _check_no_old_export(stage)

        t_start = time.monotonic()
        try:
            if target_env == here:
                current_cuts = _run_stage_in_process(
                    stage=stage,
                    cuts=current_cuts,
                    ctx=stage_ctx,
                    run_id=run_id,
                )
            else:
                current_cuts = _run_stage_in_subprocess(
                    stage=stage,
                    cuts=current_cuts,
                    ctx=stage_ctx,
                    target_env=target_env,
                    idx=idx,
                    stage_names=stage_names,
                    work_dir=work_dir,
                    run_id=run_id,
                )
        except StageFailedError:
            raise
        except Exception as exc:
            raise StageFailedError(stage.name, exc) from exc
        wall_time = time.monotonic() - t_start

        _check_unique_ids(current_cuts, stage_name=stage.name, fatal=_produces_audio(stage.op))
        n_failed = _count_errors(stage_dir)
        logger.info(
            "stage [%d/%d] %s  done → %d cuts out (%.1fs)%s",
            idx + 1,
            len(spec.stages),
            stage.name,
            len(current_cuts),
            wall_time,
            f", {n_failed} failed: see `vkit inspect errors {work_dir}`" if n_failed else "",
        )
        write_success_marker(stage_dir, fingerprints[idx])

        # GC after each stage
        run_gc(
            gc_plan,
            work_dir=work_dir,
            just_completed_idx=idx,
            gc_mode=gc_mode,
            stage_names=stage_names,
        )

        if stop_at == stage.name:
            logger.info("stop_at=%s reached, exiting", stop_at)
            return

    # Generate report (non-critical — catch and log errors)
    try:
        from voxkitchen.viz.report.generator import generate_report

        generate_report(work_dir, pipeline_name=spec.name, run_id=run_id)
        logger.info("report generated: %s/report.html", work_dir)
    except ImportError:
        logger.debug("viz extras not installed; skipping report generation")
    except Exception:
        logger.warning("report generation failed", exc_info=True)

    # Success — empty trash (unless keep mode)
    if gc_mode == "aggressive":
        empty_trash(work_dir)


def _resolve_start_index(
    spec: PipelineSpec,
    work_dir: Path,
    stage_names: list[str],
    fingerprints: list[str],
    resume_from: str | None,
) -> int:
    """Return the index of the first stage that has to run."""
    last_complete = find_last_completed_stage(work_dir, stage_names, fingerprints)
    first_open = 0 if last_complete is None else last_complete + 1
    if resume_from is not None:
        if resume_from not in stage_names:
            raise StageFailedError(
                resume_from, ValueError(f"unknown stage {resume_from!r}, available: {stage_names}")
            )
        start_idx = stage_names.index(resume_from)
        if first_open < start_idx:
            logger.warning(
                "--resume-from %s: earlier stage %s is incomplete or its configuration "
                "changed, starting there instead",
                resume_from,
                stage_names[first_open],
            )
            start_idx = first_open
    else:
        start_idx = first_open
        if start_idx < len(stage_names) and is_stage_complete(
            work_dir / stage_dir_name(start_idx, stage_names[start_idx])
        ):
            logger.info(
                "stage %s was completed with a different configuration, re-running from there",
                stage_names[start_idx],
            )

    # GC may have removed the audio the first stage needs. Back up to the stage
    # that can regenerate it.
    while start_idx > 0 and _needs_audio(spec, start_idx):
        prev = start_idx - 1
        manifest = work_dir / stage_dir_name(prev, stage_names[prev]) / "cuts.jsonl.gz"
        if not manifest.exists() or not _lost_derived_audio(manifest, work_dir):
            break
        logger.info(
            "audio written by stage %s was garbage-collected, re-running it", stage_names[prev]
        )
        start_idx = prev
    return start_idx


def _changed_input(spec: PipelineSpec, ctx: RunContext) -> CutSet | None:
    """Ingest again and return the cuts if they differ from those of the last run.

    None also if this cannot be told. Results are not thrown away because a disk
    is not mounted or the recordings were deleted to save space.
    """
    before = read_input_keys(ctx.work_dir)
    if spec.ingest.source == "recipe":  # a fixed corpus
        return None
    if before is None:
        logger.warning(
            "%s was made by an older version, so new recordings cannot be noticed. "
            "If you have added some, use --resume-from %s",
            ctx.work_dir,
            spec.stages[0].name,
        )
        return None
    try:
        cuts = _run_ingest(spec, ctx)
        now = {cut.id: cut_key(cut, ctx.work_dir) for cut in cuts}
    except Exception as exc:
        logger.warning("cannot check the input for changes, using the earlier results: %s", exc)
        return None
    if now == before:
        return None
    if not now:
        logger.warning("the input is empty now, using the earlier results")
        return None
    new = len(now.keys() - before.keys())
    removed = len(before.keys() - now.keys())
    changed = sum(before.get(cut_id, key) != key for cut_id, key in now.items())
    logger.info(
        "the input has changed (%d new, %d changed, %d removed): running all stages again "
        "for these recordings",
        new,
        changed,
        removed,
    )
    return cuts


def _needs_audio(spec: PipelineSpec, start_idx: int) -> bool:
    """True if audio written before ``start_idx`` is still needed.

    Either a later stage reads it, or no later stage writes new audio and the
    final manifest will point at it.
    """
    for stage in spec.stages[start_idx:]:
        try:
            op_cls = get_operator(stage.op)
        except UnknownOperatorError:
            return True
        if op_cls.reads_audio_bytes:
            return True
        if op_cls.produces_audio:
            return False
    return True


def _lost_derived_audio(manifest: Path, work_dir: Path) -> bool:
    """True if the manifest points at audio inside ``work_dir`` that is gone.

    Missing files elsewhere are not ours: no stage could regenerate them.
    """
    root = work_dir.resolve()
    checked: set[str] = set()
    for cut in CutSet.from_jsonl_gz(manifest, lazy=True):
        for source in cut.recording.sources if cut.recording else []:
            if source.type != "file" or source.source in checked:
                continue
            checked.add(source.source)
            path = Path(source.source)
            if not path.exists() and path.resolve().is_relative_to(root):
                return True
    return False


def _produces_audio(op_name: str) -> bool:
    try:
        return get_operator(op_name).produces_audio
    except UnknownOperatorError:
        return False


def _check_unique_ids(cuts: CutSet, *, stage_name: str, fatal: bool) -> None:
    """Catch duplicate cut ids, which make operators overwrite each other's audio."""
    duplicates = [cid for cid, n in Counter(c.id for c in cuts).items() if n > 1]
    if not duplicates:
        return
    message = (
        f"{len(duplicates)} cut id(s) occur more than once, e.g. {duplicates[:3]}. "
        "Cut ids must be unique because derived audio files are named after them"
    )
    if fatal:
        raise StageFailedError(stage_name, ValueError(message))
    logger.warning("stage %s: %s", stage_name, message)


def _count_errors(stage_dir: Path) -> int:
    errors_path = stage_dir / "_errors.jsonl"
    if not errors_path.exists():
        return 0
    with errors_path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _check_stage_args(spec: PipelineSpec) -> None:
    for stage in spec.stages:
        try:
            op_cls = get_operator(stage.op)
        except UnknownOperatorError:
            continue  # runs in another environment, which checks it
        try:
            op_cls.config_cls.model_validate(stage.args)
        except ValueError as exc:
            raise StageFailedError(stage.name, exc) from exc


def _check_work_dir_owner(spec: PipelineSpec, work_dir: Path) -> None:
    """Refuse to overwrite the results of a different pipeline."""
    previous = load_run_snapshot(work_dir)
    if previous is not None and previous.name != spec.name:
        raise StageFailedError(
            spec.stages[0].name,
            ValueError(
                f"{work_dir} holds the results of pipeline {previous.name!r}, and this is "
                f"{spec.name!r}. Set another work_dir, or delete that directory"
            ),
        )


def _check_input_survives(spec: PipelineSpec, cuts: CutSet, work_dir: Path) -> None:
    """Refuse to start if the run would delete its own input.

    Stage directories are emptied before their stage runs.
    """
    root = work_dir.resolve()
    files = {s.source for c in cuts if c.recording for s in c.recording.sources if s.type == "file"}
    if spec.ingest.args.get("path"):
        files.add(str(spec.ingest.args["path"]))
    for directory in {Path(f).parent for f in files}:
        resolved = directory.resolve()
        if resolved.is_relative_to(root):
            top = resolved.relative_to(root).parts[:1]
            if top and stage_index(top[0]) is not None:
                raise StageFailedError(
                    "ingest",
                    ValueError(
                        f"the input is in {directory}, which this run would empty. "
                        "Set another work_dir"
                    ),
                )


def _check_no_old_export(stage: StageSpec) -> None:
    """Fail if there is nothing to export while an earlier export is still in place.

    Operators do not run without cuts, so the old files would stay and look like
    the result of this run.
    """
    for key in ("output_path", "output_dir"):
        target = stage.args.get(key)
        if not target:
            continue
        path = Path(target)
        if path.is_file() or (path.is_dir() and any(path.iterdir())):
            raise StageFailedError(
                stage.name,
                ValueError(
                    f"no cuts are left to export, but {path} still has the files of an earlier "
                    "run. Check the filters, or delete those files"
                ),
            )


def _run_ingest(spec: PipelineSpec, ctx: RunContext) -> CutSet:
    try:
        source_cls = get_ingest_source(spec.ingest.source)
        return source_cls(ingest_config(spec.ingest), ctx).run()
    except Exception as exc:
        raise StageFailedError("ingest", exc) from exc


def _extract_run_id(work_dir_str: str) -> str:
    """Extract the run id from the work_dir path (for resume logging).

    The work_dir path has ${run_id} already expanded by the loader; we just
    read it back. If no ``run-`` substring exists, fall back to a fresh id.
    """
    for part in Path(work_dir_str).parts:
        if part.startswith("run-"):
            return part
    from voxkitchen.utils.run_id import generate_run_id

    return generate_run_id()
