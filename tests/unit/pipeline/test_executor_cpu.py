"""Unit tests for voxkitchen.pipeline.executor.CpuPoolExecutor."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.noop.identity import IdentityConfig, IdentityOperator
from voxkitchen.pipeline.context import RunContext
from voxkitchen.pipeline.executor import CpuPoolExecutor
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance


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
        stage_name="identity",
        num_gpus=0,
        num_cpu_workers=2,
        gc_mode="aggressive",
        device="cpu",
    )


class BatchOnlyOperator(Operator):
    name = "batch_only_for_test"
    config_cls = OperatorConfig
    parallelizable = False

    def process(self, cuts: CutSet) -> CutSet:
        return CutSet([_cut(f"batch-{len(cuts)}")])


class BatchFailingOperator(Operator):
    name = "batch_failing_for_test"
    config_cls = OperatorConfig
    parallelizable = False

    def process(self, cuts: CutSet) -> CutSet:
        if len(cuts) > 1:
            raise RuntimeError("batch failure")
        return CutSet(list(cuts))


def test_cpu_pool_executor_preserves_all_cuts(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(10)])
    ctx = _ctx(tmp_path)
    executor = CpuPoolExecutor(num_workers=2)
    result = executor.run(IdentityOperator, IdentityConfig(), cs, ctx)
    assert sorted(c.id for c in result) == sorted(c.id for c in cs)


def test_cpu_pool_executor_with_single_worker(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(3)])
    ctx = _ctx(tmp_path)
    executor = CpuPoolExecutor(num_workers=1)
    result = executor.run(IdentityOperator, IdentityConfig(), cs, ctx)
    assert [c.id for c in result] == [c.id for c in cs]


def test_cpu_pool_executor_handles_empty_cutset(tmp_path: Path) -> None:
    cs = CutSet([])
    ctx = _ctx(tmp_path)
    executor = CpuPoolExecutor(num_workers=2)
    result = executor.run(IdentityOperator, IdentityConfig(), cs, ctx)
    assert len(result) == 0


def test_cpu_pool_executor_clears_stale_error_file_on_success(tmp_path: Path) -> None:
    cs = CutSet([_cut("c0")])
    ctx = _ctx(tmp_path)
    ctx.stage_dir.mkdir(parents=True)
    errors_path = ctx.stage_dir / "_errors.jsonl"
    errors_path.write_text('{"cut_id":"old"}\n', encoding="utf-8")

    result = CpuPoolExecutor(num_workers=1).run(IdentityOperator, IdentityConfig(), cs, ctx)

    assert [c.id for c in result] == ["c0"]
    assert not errors_path.exists()


def test_cpu_pool_executor_runs_non_parallelizable_operator_once(tmp_path: Path) -> None:
    cs = CutSet([_cut(f"c{i}") for i in range(10)])
    ctx = _ctx(tmp_path)
    executor = CpuPoolExecutor(num_workers=4)

    result = executor.run(BatchOnlyOperator, OperatorConfig(), cs, ctx)

    assert [c.id for c in result] == ["batch-10"]


def test_cpu_pool_executor_does_not_cut_fallback_non_parallelizable_operator(
    tmp_path: Path,
) -> None:
    cs = CutSet([_cut("c0"), _cut("c1")])
    ctx = _ctx(tmp_path)
    executor = CpuPoolExecutor(num_workers=4)

    with pytest.raises(RuntimeError, match="batch failure"):
        executor.run(BatchFailingOperator, OperatorConfig(), cs, ctx)


class FailOnCutOperator(Operator):
    """Raises RuntimeError for any cut whose id contains 'fail'.

    Used to verify the per-cut fallback: the failing cut must be recorded to
    _errors.jsonl while good cuts are returned normally.
    """

    name = "fail_on_cut_for_test"
    config_cls = OperatorConfig
    parallelizable = True

    def process(self, cuts: CutSet) -> CutSet:
        out: list[Cut] = []
        for cut in cuts:
            if "fail" in cut.id:
                raise RuntimeError(f"deliberate failure for cut {cut.id}")
            out.append(cut)
        return CutSet(out)


def test_failing_cut_recorded_to_errors_jsonl(tmp_path: Path) -> None:
    """Executor contract: a cut whose processing raises must be written to
    _errors.jsonl; good cuts must pass through unchanged.

    This is the regression guard that proves removing the operator-level
    'except Exception: return None' actually surfaces errors rather than
    silently dropping cuts.
    """
    import json

    good_cut = _cut("good-1")
    fail_cut = _cut("fail-1")
    cs = CutSet([good_cut, fail_cut])
    ctx = _ctx(tmp_path)
    ctx.stage_dir.mkdir(parents=True, exist_ok=True)

    result = CpuPoolExecutor(num_workers=1).run(FailOnCutOperator, OperatorConfig(), cs, ctx)

    # Good cut must survive
    result_ids = [c.id for c in result]
    assert "good-1" in result_ids, f"good cut must survive; got {result_ids}"
    assert "fail-1" not in result_ids, f"failing cut must be dropped; got {result_ids}"

    # Error must be recorded
    errors_path = ctx.stage_dir / "_errors.jsonl"
    assert errors_path.exists(), "_errors.jsonl must be written when a cut fails"
    records = [json.loads(line) for line in errors_path.read_text().splitlines()]
    assert len(records) == 1, f"expected 1 error record, got {len(records)}"
    assert records[0]["cut_id"] == "fail-1"
    assert records[0]["stage"] == ctx.stage_name
    assert "deliberate failure" in records[0]["error"]


class AlwaysFailingOperator(Operator):
    name = "always_failing_for_test"
    config_cls = OperatorConfig

    def process(self, cuts: CutSet) -> CutSet:
        raise RuntimeError("model exploded")


def test_stage_where_every_cut_failed_is_an_error(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    with pytest.raises(RuntimeError, match=r"all 3 cut\(s\) failed.*model exploded"):
        CpuPoolExecutor(num_workers=1).run(
            AlwaysFailingOperator, OperatorConfig(), CutSet([_cut(f"c{i}") for i in range(3)]), ctx
        )
    # The per-cut details are still there for `vkit inspect errors`.
    assert len((ctx.stage_dir / "_errors.jsonl").read_text().splitlines()) == 3


class DropOrFailOperator(Operator):
    name = "drop_or_fail_for_test"
    config_cls = OperatorConfig

    def process(self, cuts: CutSet) -> CutSet:
        if any(c.id == "corrupt" for c in cuts):
            raise RuntimeError("cannot read")
        return CutSet([])


def test_stage_that_drops_the_other_cuts_on_purpose_succeeds(tmp_path: Path) -> None:
    """VAD over silent files plus one corrupt file: empty, but not broken."""
    cuts = CutSet([_cut("silent-1"), _cut("corrupt"), _cut("silent-2")])
    result = CpuPoolExecutor(num_workers=1).run(
        DropOrFailOperator, OperatorConfig(), cuts, _ctx(tmp_path)
    )
    assert len(result) == 0


@pytest.mark.parametrize(("memory_gb", "workers"), [(64.0, 8), (9.0, 2), (1.0, 1), (None, 8)])
def test_models_on_the_cpu_get_as_many_workers_as_fit_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory_gb: float | None, workers: int
) -> None:
    """Each worker loads its own model: 16 copies of Whisper large do not fit a laptop."""
    from voxkitchen.pipeline import executor

    monkeypatch.setattr(executor, "cuda_available", lambda: False)
    monkeypatch.setattr(executor, "_available_memory_gb", lambda: memory_gb)
    ctx = replace(_ctx(tmp_path), num_cpu_workers=8)
    chosen = executor.make_executor("gpu", ctx)
    assert isinstance(chosen, CpuPoolExecutor)
    assert chosen.num_workers == workers
    assert executor.make_executor("cpu", ctx).num_workers == 8  # type: ignore[attr-defined]


def test_memory_limit_of_a_container_counts(tmp_path: Path) -> None:
    """/proc/meminfo shows the memory of the host, also with ``docker run --memory``."""
    from voxkitchen.pipeline.executor import _cgroup_memory_gb

    proc, sys = tmp_path / "proc", tmp_path / "sys"
    assert _cgroup_memory_gb(proc, sys) is None

    group = sys / "fs/cgroup/user.slice/job.scope"
    group.mkdir(parents=True)
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/user.slice/job.scope\n")
    (group / "memory.max").write_text("max\n")
    assert _cgroup_memory_gb(proc, sys) is None
    (group.parent / "memory.max").write_text(f"{4 * 1024**3}\n")
    assert _cgroup_memory_gb(proc, sys) == 4
