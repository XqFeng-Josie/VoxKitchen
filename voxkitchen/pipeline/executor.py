"""Executors run a single Operator over a CutSet.

Two implementations ship with Plan 2:

- ``CpuPoolExecutor`` — splits the CutSet into N shards and runs an Operator
  worker in a ``multiprocessing.Pool`` (spawn context) over each shard.
- ``GpuPoolExecutor`` — added in Task 11. Spawns N subprocesses each pinned to
  one GPU via ``CUDA_VISIBLE_DEVICES`` before importing torch.

Both executors share the same Protocol. The runner picks between them based
on ``Operator.device``.
"""

from __future__ import annotations

import json as _json
import logging
import multiprocessing as mp
import os
import traceback
from pathlib import Path
from typing import Any, Protocol

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.pipeline.context import RunContext
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.gpu import cuda_available

logger = logging.getLogger(__name__)


class Executor(Protocol):
    """An Executor knows how to run one Operator over a CutSet."""

    def run(
        self,
        op_cls: type[Operator],
        config: OperatorConfig,
        cuts: CutSet,
        ctx: RunContext,
    ) -> CutSet: ...


def _append_errors(errors_path: Path, errors: list[dict[str, str]]) -> None:
    """Write error records to _errors.jsonl (one JSON object per line).

    Uses write mode (not append) so that re-running a stage replaces stale
    errors from a previous attempt rather than accumulating them. A clean run
    removes any stale error file.
    """
    if not errors:
        if errors_path.exists():
            errors_path.unlink()
        return
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", encoding="utf-8") as f:
        for err in errors:
            f.write(_json.dumps(err, ensure_ascii=False) + "\n")


def _finish_stage(
    ctx: RunContext, n_input: int, good: list[Any], errors: list[dict[str, str]]
) -> CutSet:
    """Record per-cut errors and return the surviving cuts.

    Skipping a few bad cuts is by design. A stage where *every* cut failed is a
    broken stage (missing dependency, wrong arg, dead model), so it raises
    instead of handing an empty CutSet to the rest of the pipeline. An empty
    result with fewer errors than cuts is fine: the others were dropped on purpose.
    """
    _append_errors(ctx.stage_dir / "_errors.jsonl", errors)
    if errors and len(errors) >= n_input:
        raise RuntimeError(f"all {len(errors)} cut(s) failed; first error: {errors[0]['error']}")
    return CutSet(good)


def _cpu_worker(
    op_cls: type[Operator],
    config_json: str,
    ctx: RunContext,
    cuts_list: list[Any],
    show_progress: bool = False,
    allow_cut_fallback: bool = True,
) -> tuple[list[Any], list[dict[str, str]]]:
    """Instantiate op, call setup/process/teardown, return processed cuts.

    Config is passed as JSON (not the Pydantic instance) because some
    Pydantic models pickle awkwardly across spawn boundaries; JSON is safe.
    The operator reconstructs its config from JSON inside the worker.
    Cuts are passed as a list of Cut instances (Pydantic v2 pickles cleanly).

    Returns (good_cuts, error_records) so that individual cut failures
    don't crash the entire shard.
    """
    config = op_cls.config_cls.model_validate_json(config_json)
    op = op_cls(config, ctx)
    op.setup()
    try:
        input_cuts = CutSet(cuts_list)
        if show_progress:
            input_cuts = input_cuts.with_progress(desc=ctx.stage_name)
        output_cuts = op.process(input_cuts)
        return list(output_cuts), []
    except Exception:
        if not allow_cut_fallback:
            raise
        # Per-cut fallback: retry one-by-one so only bad cuts are skipped
        good: list[Any] = []
        errors: list[dict[str, str]] = []
        for cut in cuts_list:
            try:
                result = op.process(CutSet([cut]))
                good.extend(list(result))
            except Exception:
                tb_lines = traceback.format_exc().strip().split("\n")
                short = tb_lines[-1]
                errors.append(
                    {
                        "cut_id": cut.id,
                        "stage": ctx.stage_name,
                        "error": short,
                        "traceback": "\n".join(tb_lines[-4:]),
                    }
                )
                logger.warning("cut %s failed: %s", cut.id, short)
        return good, errors
    finally:
        op.teardown()


class CpuPoolExecutor:
    """Shard a CutSet across a multiprocessing.Pool of CPU workers."""

    def __init__(self, num_workers: int) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = num_workers

    def run(
        self,
        op_cls: type[Operator],
        config: OperatorConfig,
        cuts: CutSet,
        ctx: RunContext,
    ) -> CutSet:
        if len(cuts) == 0:
            return CutSet([])

        config_json = config.model_dump_json()
        if not op_cls.parallelizable:
            good, errors = _cpu_worker(
                op_cls,
                config_json,
                ctx,
                list(cuts),
                show_progress=True,
                allow_cut_fallback=False,
            )
            return _finish_stage(ctx, len(cuts), good, errors)

        effective_workers = min(self.num_workers, len(cuts))
        shards = cuts.split(effective_workers)

        if effective_workers == 1:
            good, errors = _cpu_worker(
                op_cls,
                config_json,
                ctx,
                list(shards[0]),
                show_progress=True,
            )
            return _finish_stage(ctx, len(cuts), good, errors)

        tasks = [(op_cls, config_json, ctx, list(shard)) for shard in shards]

        ctx_mp = mp.get_context("spawn")
        with ctx_mp.Pool(effective_workers) as pool:
            results = pool.starmap(_cpu_worker, tasks)

        merged: list[Any] = []
        all_errors: list[dict[str, str]] = []
        for good, errors in results:
            merged.extend(good)
            all_errors.extend(errors)
        return _finish_stage(ctx, len(cuts), merged, all_errors)


def _physical_gpu(worker_idx: int, visible: str | None) -> str:
    """Pick the device for GPU worker ``worker_idx``.

    When the caller already restricted ``CUDA_VISIBLE_DEVICES`` (a scheduler, or
    a user sharing the machine), workers index into that list. Using the raw
    worker index would land on GPUs that belong to someone else.
    """
    devices = [d.strip() for d in (visible or "").split(",") if d.strip()]
    return devices[worker_idx % len(devices)] if devices else str(worker_idx)


def _gpu_worker(
    gpu_id: int,
    op_cls: type[Operator],
    config_json: str,
    ctx: RunContext,
    cuts_list: list[Any],
    show_progress: bool = False,
    progress_position: int | None = None,
    progress_desc: str | None = None,
    allow_cut_fallback: bool = True,
) -> tuple[list[Any], list[dict[str, str]]]:
    """GPU worker entry point.

    Sets ``CUDA_VISIBLE_DEVICES`` to its assigned id BEFORE torch has any
    chance to be imported. The operator's ``setup()`` (called after this)
    can safely ``import torch`` and see only the intended GPU as ``cuda:0``.
    """
    import os as _os

    _os.environ["CUDA_VISIBLE_DEVICES"] = _physical_gpu(
        gpu_id, _os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    from dataclasses import replace as _replace

    worker_ctx = _replace(ctx, device="cuda:0")

    config = op_cls.config_cls.model_validate_json(config_json)
    op = op_cls(config, worker_ctx)
    op.setup()
    try:
        input_cuts = CutSet(cuts_list)
        if show_progress:
            input_cuts = input_cuts.with_progress(
                desc=progress_desc or ctx.stage_name,
                position=progress_position,
            )
        output_cuts = op.process(input_cuts)
        return list(output_cuts), []
    except Exception:
        if not allow_cut_fallback:
            raise
        good: list[Any] = []
        errors: list[dict[str, str]] = []
        for cut in cuts_list:
            try:
                result = op.process(CutSet([cut]))
                good.extend(list(result))
            except Exception:
                tb_lines = traceback.format_exc().strip().split("\n")
                short = tb_lines[-1]
                errors.append(
                    {
                        "cut_id": cut.id,
                        "stage": worker_ctx.stage_name,
                        "error": short,
                        "traceback": "\n".join(tb_lines[-4:]),
                    }
                )
                logger.warning("cut %s failed on GPU %d: %s", cut.id, gpu_id, short)
        return good, errors
    finally:
        op.teardown()


class GpuPoolExecutor:
    """Shard a CutSet across N GPU-pinned subprocesses.

    Each worker is a fresh ``spawn`` process with ``CUDA_VISIBLE_DEVICES=i``
    set before any torch import. Operators that need GPUs use ``cuda:0`` in
    their ``setup()`` — that maps to the correct physical GPU via the env var.
    """

    def __init__(self, num_gpus: int) -> None:
        if num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
        self.num_gpus = num_gpus

    def run(
        self,
        op_cls: type[Operator],
        config: OperatorConfig,
        cuts: CutSet,
        ctx: RunContext,
    ) -> CutSet:
        if len(cuts) == 0:
            return CutSet([])

        config_json = config.model_dump_json()
        if not op_cls.parallelizable:
            tasks = [(0, op_cls, config_json, ctx, list(cuts), True, 0, ctx.stage_name, False)]
            ctx_mp = mp.get_context("spawn")
            with ctx_mp.Pool(1) as pool:
                results = pool.starmap(_gpu_worker, tasks)
            good, errors = results[0]
            return _finish_stage(ctx, len(cuts), good, errors)

        effective_workers = min(self.num_gpus, len(cuts))
        shards = cuts.split(effective_workers)

        tasks = []
        for gpu_id, shard in enumerate(shards):
            desc = ctx.stage_name if effective_workers == 1 else f"{ctx.stage_name}:gpu{gpu_id}"
            tasks.append((gpu_id, op_cls, config_json, ctx, list(shard), True, gpu_id, desc, True))

        ctx_mp = mp.get_context("spawn")
        with ctx_mp.Pool(effective_workers) as pool:
            results = pool.starmap(_gpu_worker, tasks)

        merged: list[Any] = []
        all_errors: list[dict[str, str]] = []
        for good, errors in results:
            merged.extend(good)
            all_errors.extend(errors)
        return _finish_stage(ctx, len(cuts), merged, all_errors)


# Room for one worker's model, e.g. Whisper large-v3 in int8.
_MODEL_MEMORY_GB = 4


def make_executor(device: str, ctx: RunContext) -> Executor:
    """Choose the executor for an operator that prefers ``device``."""
    n_workers = max(1, ctx.num_cpu_workers)
    if device != "gpu":
        return CpuPoolExecutor(num_workers=n_workers)
    if ctx.num_gpus > 0 and cuda_available():
        return GpuPoolExecutor(num_gpus=ctx.num_gpus)

    # Every worker loads its own copy of the model.
    memory_gb = _available_memory_gb()
    if memory_gb is not None:
        n_workers = min(n_workers, max(1, int(memory_gb / _MODEL_MEMORY_GB)))
    logger.info("GPU not available, running on the CPU with up to %d worker(s)", n_workers)
    return CpuPoolExecutor(num_workers=n_workers)


def _available_memory_gb() -> float | None:
    """Return the memory that can still be used, or None if the OS does not say."""
    limits = [gb for gb in (_free_memory_gb(), _cgroup_memory_gb()) if gb is not None]
    return min(limits, default=None)


def _cgroup_memory_gb(proc: Path = Path("/proc"), sys: Path = Path("/sys")) -> float | None:
    """Return the memory limit of the container, if there is one.

    /proc/meminfo describes the host, also inside ``docker run --memory``.
    """
    files = [sys / "fs/cgroup/memory/memory.limit_in_bytes"]  # cgroup v1
    try:
        entries = (proc / "self/cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        entries = []
    root = sys / "fs/cgroup"
    for entry in entries:
        if entry.startswith("0::"):  # cgroup v2; the limits of all parents apply
            group = root / entry[3:].lstrip("/")
            files += [d / "memory.max" for d in (group, *group.parents) if d.is_relative_to(root)]
    limits = []
    for file in files:
        try:
            value = file.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if value.isdigit():  # "max" means no limit
            limits.append(int(value) / 1024**3)
    return min(limits, default=None)


def _free_memory_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    try:
        # macOS reports only the total; assume that half of it is in use.
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3 / 2
    except (ValueError, OSError, AttributeError):
        return None
