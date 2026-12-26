"""Executors run a single Operator over a CutSet.

- ``CpuPoolExecutor`` shares the cuts out to N worker processes.
- ``GpuPoolExecutor`` does the same with one worker per GPU, each pinned to its
  GPU via ``CUDA_VISIBLE_DEVICES`` before torch is imported.

Workers hand the operator one cut at a time and save every result at once (see
``voxkitchen.pipeline.progress``), so a cut that fails, an interruption or a crash
costs no other work. Operators with ``parallelizable = False`` get the whole
CutSet in one call instead.

The runner picks between the executors based on ``Operator.device``.
"""

from __future__ import annotations

import json as _json
import logging
import multiprocessing as mp
import os
import pickle
import signal
import threading
import time
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import replace
from multiprocessing.connection import Connection, wait
from operator import itemgetter
from pathlib import Path
from typing import Any, Protocol

from tqdm import tqdm  # type: ignore[import-untyped]

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.pipeline.context import RunContext
from voxkitchen.pipeline.progress import (
    StageProgress,
    add_checksums,
    cut_key,
    discard_progress,
    save_result,
)
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.gpu import cuda_available

logger = logging.getLogger(__name__)

# (position in the input, key of the saved result, cut)
_Item = tuple[int, str, Cut]
# What a worker reports: (position in the input, output cuts), or a record of the
# cut that failed.
_Outcome = tuple[int, list[Cut]] | dict[str, str]


class Executor(Protocol):
    """An Executor knows how to run one Operator over a CutSet."""

    # Number of input cuts whose results came from an earlier attempt.
    reused: int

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
    ctx: RunContext,
    n_input: int,
    results: list[tuple[int, list[Cut]]],
    errors: list[dict[str, str]],
) -> CutSet:
    """Record per-cut errors and return the surviving cuts in the order of the input.

    Skipping a few bad cuts is by design. A stage where *every* cut failed is a
    broken stage (missing dependency, wrong arg, dead model), so it raises
    instead of handing an empty CutSet to the rest of the pipeline. An empty
    result with fewer errors than cuts is fine: the others were dropped on purpose.
    """
    _append_errors(ctx.stage_dir / "_errors.jsonl", errors)
    if errors and len(errors) >= n_input:
        raise RuntimeError(f"all {len(errors)} cut(s) failed; first error: {errors[0]['error']}")
    return CutSet(cut for _, cuts in sorted(results, key=itemgetter(0)) for cut in cuts)


def _run_whole(
    op_cls: type[Operator],
    config_json: str,
    ctx: RunContext,
    gpu_id: int | None,
    items: Iterable[list[Cut]],
) -> Generator[_Outcome, None, None]:
    """Hand all cuts to the operator in one call. Any failure fails the stage."""
    op = _make_operator(op_cls, config_json, ctx, gpu_id)
    op.setup()
    try:
        (cuts,) = items
        yield 0, list(op.process(CutSet(cuts).with_progress(desc=ctx.stage_name)))
    finally:
        op.teardown()


def _run_one_by_one(
    op_cls: type[Operator],
    config_json: str,
    ctx: RunContext,
    gpu_id: int | None,
    results_path: Path,
    items: Iterable[_Item],
) -> Generator[_Outcome, None, None]:
    """Hand the cuts to the operator one at a time and save each result."""
    op = _make_operator(op_cls, config_json, ctx, gpu_id)
    op.setup()
    try:
        with results_path.open("x", encoding="utf-8") as results_file:
            for position, key, cut in items:
                try:
                    result = add_checksums(op.process(CutSet([cut])), ctx.stage_dir)
                except Exception:
                    tb_lines = traceback.format_exc().strip().split("\n")
                    logger.warning("cut %s failed: %s", cut.id, tb_lines[-1])
                    yield {
                        "cut_id": cut.id,
                        "stage": ctx.stage_name,
                        "error": tb_lines[-1],
                        "traceback": "\n".join(tb_lines[-4:]),
                    }
                else:
                    save_result(results_file, key, cut, result)
                    yield position, result
    finally:
        op.teardown()


def _make_operator(
    op_cls: type[Operator], config_json: str, ctx: RunContext, gpu_id: int | None
) -> Operator:
    """Instantiate the operator in the process that runs it.

    Config is passed as JSON (not the Pydantic instance) because some Pydantic
    models pickle awkwardly across spawn boundaries; JSON is safe.
    """
    if gpu_id is not None:
        # Before anything can import torch, so that ``setup()`` sees only this GPU,
        # as ``cuda:0``.
        os.environ["CUDA_VISIBLE_DEVICES"] = _physical_gpu(
            gpu_id, os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        ctx = replace(ctx, device="cuda:0")
    return op_cls(op_cls.config_cls.model_validate_json(config_json), ctx)


def _in_processes(
    function: Callable[..., Generator[_Outcome, None, None]],
    workers: list[tuple[Any, ...]],
    items: list[Any],
) -> Generator[_Outcome, None, None]:
    """Call ``function(*args, items)`` in one new process for each args in ``workers``.

    The processes share the items: each one gets the next item when it asks for it,
    so that a few long recordings do not keep the others waiting. Yields what they
    report, as it arrives.

    ``multiprocessing.Pool`` would wait forever for a worker that the system has
    killed, which is what happens when the memory is used up.
    """
    spawn = mp.get_context("spawn")
    running: dict[Any, Any] = {}  # connection -> process
    finished: list[Any] = []
    remaining = iter(items)
    try:
        with _share_cores(len(workers)):
            for args in workers:
                connection, for_worker = spawn.Pipe()
                # Only small arguments: ``start`` blocks until the new process has read
                # them, forever if that process fails before.
                process = spawn.Process(
                    target=_worker_main, args=(for_worker, function, args), daemon=True
                )
                process.start()
                for_worker.close()  # so that the worker's copy is the only one
                running[connection] = process
        while running:
            ready: list[Any] = wait(list(running))
            for connection in ready:
                try:
                    message = connection.recv()
                    if message == _NEXT_ITEM:
                        connection.send(next(remaining, None))
                        continue
                except (EOFError, ConnectionError):
                    process = running.pop(connection)
                    process.join()
                    raise RuntimeError(_describe_exit(process.exitcode)) from None
                if message == _DONE:
                    finished.append(running.pop(connection))
                elif isinstance(message, Exception):
                    raise message
                else:
                    yield message
    finally:
        for process in running.values():
            process.terminate()
        _wait_for_end([*running.values(), *finished])


def _wait_for_end(processes: list[Any]) -> None:
    """Give processes a few seconds to clean up, then end them."""
    deadline = time.monotonic() + 5
    for process in processes:
        process.join(timeout=max(0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()


# What a worker sends besides outcomes and the exception that ended it.
_NEXT_ITEM = "next item"
_DONE = "done"


def _worker_main(
    connection: Connection,
    function: Callable[..., Generator[_Outcome, None, None]],
    args: tuple[Any, ...],
) -> None:
    """Main function of a worker process."""
    # Ctrl-C reaches all processes of the terminal. The main one ends the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_exit_with_parent, daemon=True).start()

    def items() -> Iterator[Any]:
        while True:
            connection.send(_NEXT_ITEM)
            item = connection.recv()
            if item is None:
                return
            yield item

    try:
        for outcome in function(*args, items()):
            connection.send(outcome)
        # If the operator has left a thread that keeps this process alive, the main
        # one ends it.
        connection.send(_DONE)
    except Exception as exc:
        logger.debug("worker failed", exc_info=True)
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:
            exc = RuntimeError(f"{type(exc).__name__}: {exc}")
        with suppress(ConnectionError):  # the main process may be gone
            connection.send(exc)


def _exit_with_parent() -> None:
    """End a worker whose main process was killed.

    It could otherwise overwrite files of a run that was started since.
    """
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _describe_exit(exitcode: int) -> str:
    if exitcode == -signal.SIGKILL:
        return (
            "the system killed a worker process, probably because the memory was used up. "
            "Use fewer workers (--num-workers) or a smaller model"
        )
    return f"a worker process ended before its work was done (exit code {exitcode})"


def _run_stage(
    op_cls: type[Operator],
    config: OperatorConfig,
    cuts: CutSet,
    ctx: RunContext,
    *,
    n_workers: int,
    on_gpu: bool,
) -> tuple[CutSet, int]:
    """Run a stage and return its output and the number of input cuts it could skip."""
    if len(cuts) == 0:
        return CutSet([]), 0
    config_json = config.model_dump_json()
    outcomes: Generator[_Outcome, None, None]

    if not op_cls.parallelizable:
        discard_progress(ctx.stage_dir)
        items = [list(cuts)]
        if on_gpu:
            outcomes = _in_processes(_run_whole, [(op_cls, config_json, ctx, 0)], items)
        else:
            outcomes = _run_whole(op_cls, config_json, ctx, None, items)
        with closing(outcomes):
            results, errors = _collect(outcomes)
        return _finish_stage(ctx, len(cuts), results, errors), 0

    progress = StageProgress(
        ctx.stage_dir, op_cls=op_cls, config_json=config_json, run_id=ctx.pipeline_run_id
    )
    keys = [cut_key(cut, ctx.work_dir) for cut in cuts]
    done = progress.load(set(keys))
    todo = [(i, k, cut) for i, (k, cut) in enumerate(zip(keys, cuts, strict=True)) if k not in done]
    reused = len(keys) - len(todo)
    if reused:
        logger.info(
            "%s: %d of %d cuts are unchanged and already done, %d to process",
            ctx.stage_name,
            reused,
            len(keys),
            len(todo),
        )

    workers = [
        (op_cls, config_json, ctx, i if on_gpu else None, progress.new_file(i))
        for i in range(min(n_workers, len(todo)))
    ]
    if len(workers) == 1 and not on_gpu:
        outcomes = _run_one_by_one(*workers[0], todo)
    else:
        outcomes = _in_processes(_run_one_by_one, workers, todo)
    with closing(outcomes):  # ends the workers, also if this is interrupted
        results, errors = _collect(
            tqdm(outcomes, total=len(todo), desc=ctx.stage_name, unit="cut", disable=not todo)
        )
    results.extend((i, done[key]) for i, key in enumerate(keys) if key in done)
    output = _finish_stage(ctx, len(keys), results, errors)
    progress.merge()
    return output, reused


def _collect(
    outcomes: Iterable[_Outcome],
) -> tuple[list[tuple[int, list[Cut]]], list[dict[str, str]]]:
    """Separate results from errors."""
    results: list[tuple[int, list[Cut]]] = []
    errors: list[dict[str, str]] = []
    for outcome in outcomes:
        if isinstance(outcome, dict):
            errors.append(outcome)
        else:
            results.append(outcome)
    return results, errors


# Numeric libraries read these when they are loaded.
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@contextmanager
def _share_cores(n_workers: int) -> Iterator[None]:
    """Give each worker process that is started inside its share of the CPU cores.

    By default torch and NumPy start one thread per core in every process. Eight
    workers then have eight times as many threads as there are cores, and the
    threads wait for each other: ``resample`` took 50 times as long. Values that
    the user has set are kept.
    """
    added = {name: str(max(1, usable_cores() // max(1, n_workers))) for name in _THREAD_VARS}
    added = {name: value for name, value in added.items() if name not in os.environ}
    os.environ.update(added)
    try:
        yield
    finally:
        for name in added:
            os.environ.pop(name, None)


def usable_cores() -> int:
    """Return the number of CPU cores that this process may use.

    A scheduler such as SLURM often grants only some cores of a machine.
    """
    if hasattr(os, "sched_getaffinity"):  # not on macOS
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


class CpuPoolExecutor:
    """Share the cuts out to CPU worker processes (spawn context)."""

    def __init__(self, num_workers: int) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = num_workers
        self.reused = 0

    def run(
        self,
        op_cls: type[Operator],
        config: OperatorConfig,
        cuts: CutSet,
        ctx: RunContext,
    ) -> CutSet:
        output, self.reused = _run_stage(
            op_cls, config, cuts, ctx, n_workers=self.num_workers, on_gpu=False
        )
        return output


def _physical_gpu(worker_idx: int, visible: str | None) -> str:
    """Pick the device for GPU worker ``worker_idx``.

    When the caller already restricted ``CUDA_VISIBLE_DEVICES`` (a scheduler, or
    a user sharing the machine), workers index into that list. Using the raw
    worker index would land on GPUs that belong to someone else.
    """
    devices = [d.strip() for d in (visible or "").split(",") if d.strip()]
    return devices[worker_idx % len(devices)] if devices else str(worker_idx)


class GpuPoolExecutor:
    """Share the cuts out to one worker process per GPU.

    Operators that need GPUs use ``cuda:0`` in their ``setup()``, which is the GPU
    of their worker.
    """

    def __init__(self, num_gpus: int) -> None:
        if num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
        self.num_gpus = num_gpus
        self.reused = 0

    def run(
        self,
        op_cls: type[Operator],
        config: OperatorConfig,
        cuts: CutSet,
        ctx: RunContext,
    ) -> CutSet:
        output, self.reused = _run_stage(
            op_cls, config, cuts, ctx, n_workers=self.num_gpus, on_gpu=True
        )
        return output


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
