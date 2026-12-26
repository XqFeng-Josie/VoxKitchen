"""Unit tests for voxkitchen.pipeline.executor.GpuPoolExecutor.

The tests don't require a real GPU. ``IdentityOperator`` never touches torch,
so the worker process runs happily on CPU-only CI runners. What we verify is
the orchestration: shards are processed by the right number of workers, all
cuts are recovered in the output, and CUDA_VISIBLE_DEVICES is set per worker.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import pytest
from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.pipeline.context import RunContext
from voxkitchen.pipeline.executor import GpuPoolExecutor
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance


class _CudaSentinelConfig(OperatorConfig):
    pass


@register_operator
class _CudaSentinelOperator(Operator):
    """Stamps each Cut's custom dict with the CUDA_VISIBLE_DEVICES it saw."""

    name = "_test_cuda_sentinel"
    config_cls = _CudaSentinelConfig
    device = "gpu"
    contract_exempt: ClassVar[bool] = True

    def process(self, cuts: CutSet) -> CutSet:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")
        out = []
        for c in cuts:
            out.append(c.model_copy(update={"custom": {"cvd": cvd}}))
        return CutSet(out)


@register_operator
class _MeetingOperator(_CudaSentinelOperator):
    """Finishes its first cut when two workers have arrived."""

    name = "_test_meeting"
    contract_exempt: ClassVar[bool] = True

    def process(self, cuts: CutSet) -> CutSet:
        (self.ctx.stage_dir / f"gpu-{os.environ['CUDA_VISIBLE_DEVICES']}").touch()
        deadline = time.monotonic() + 60
        while len(list(self.ctx.stage_dir.glob("gpu-*"))) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        return super().process(cuts)


@register_operator
class _BatchCudaSentinelOperator(_CudaSentinelOperator):
    """Non-shardable GPU operator used to verify single-worker execution."""

    name = "_test_batch_cuda_sentinel"
    parallelizable = False
    contract_exempt: ClassVar[bool] = True

    def process(self, cuts: CutSet) -> CutSet:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")
        return CutSet([_cut(f"batch-{len(cuts)}").model_copy(update={"custom": {"cvd": cvd}})])


@register_operator
class _BatchFailingCudaSentinelOperator(_CudaSentinelOperator):
    """Fails for a batch but succeeds for single cuts."""

    name = "_test_batch_failing_cuda_sentinel"
    parallelizable = False
    contract_exempt: ClassVar[bool] = True

    def process(self, cuts: CutSet) -> CutSet:
        if len(cuts) > 1:
            raise RuntimeError("gpu batch failure")
        return CutSet(list(cuts))


def _cut(cid: str) -> Cut:
    return Cut(
        id=cid,
        recording_id="rec-1",
        start=0.0,
        duration=1.0,
        supervisions=[],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="test@0.0",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-a1b2c3",
        ),
    )


def _ctx(tmp_path: Path) -> RunContext:
    return RunContext(
        work_dir=tmp_path,
        pipeline_run_id="run-a1b2c3",
        stage_index=1,
        stage_name="gpu_stage",
        num_gpus=2,
        num_cpu_workers=0,
        gc_mode="aggressive",
        device="cuda:0",
    )


def test_gpu_pool_executor_recovers_all_cuts(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(6)])
    executor = GpuPoolExecutor(num_gpus=2)
    result = executor.run(_CudaSentinelOperator, _CudaSentinelConfig(), cs, _ctx(tmp_path))
    assert sorted(c.id for c in result) == sorted(c.id for c in cs)


def test_gpu_pool_executor_sets_cuda_visible_devices_per_worker(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(4)])
    executor = GpuPoolExecutor(num_gpus=2)
    result = executor.run(_MeetingOperator, _CudaSentinelConfig(), cs, _ctx(tmp_path))
    # Each Cut should carry the CUDA_VISIBLE_DEVICES its worker saw.
    assert {c.custom["cvd"] for c in result} == {"0", "1"}


def test_gpu_pool_executor_empty_cutset(tmp_path: Path) -> None:
    executor = GpuPoolExecutor(num_gpus=2)
    result = executor.run(_CudaSentinelOperator, _CudaSentinelConfig(), CutSet([]), _ctx(tmp_path))
    assert len(result) == 0


def test_gpu_pool_executor_uses_single_gpu_when_fewer_cuts(tmp_path: Path) -> None:
    """With 1 cut and num_gpus=4, only 1 worker should be spawned."""
    cs = CutSet([_cut("only")])
    executor = GpuPoolExecutor(num_gpus=4)
    result = executor.run(_CudaSentinelOperator, _CudaSentinelConfig(), cs, _ctx(tmp_path))
    assert len(result) == 1
    only_cut = next(iter(result))
    assert only_cut.custom["cvd"] == "0"


def test_gpu_pool_executor_runs_non_parallelizable_operator_on_one_gpu(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(4)])
    executor = GpuPoolExecutor(num_gpus=2)

    result = executor.run(_BatchCudaSentinelOperator, _CudaSentinelConfig(), cs, _ctx(tmp_path))

    cuts = list(result)
    assert [c.id for c in cuts] == ["batch-4"]
    assert cuts[0].custom["cvd"] == "0"


def test_gpu_pool_executor_does_not_cut_fallback_non_parallelizable_operator(
    tmp_path: Path,
) -> None:
    cs = CutSet([_cut("c0"), _cut("c1")])
    executor = GpuPoolExecutor(num_gpus=2)

    with pytest.raises(RuntimeError, match="gpu batch failure"):
        executor.run(_BatchFailingCudaSentinelOperator, _CudaSentinelConfig(), cs, _ctx(tmp_path))


def test_gpu_workers_stay_within_the_visible_devices() -> None:
    """Regression: CUDA_VISIBLE_DEVICES=4,5 was overwritten with 0 and 1."""
    from voxkitchen.pipeline.executor import _physical_gpu

    assert [_physical_gpu(i, "4,5") for i in range(3)] == ["4", "5", "4"]
    assert _physical_gpu(0, "GPU-abc") == "GPU-abc"
    assert [_physical_gpu(i, None) for i in range(2)] == ["0", "1"]
