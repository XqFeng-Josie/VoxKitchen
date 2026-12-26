"""Results are saved cut by cut and used again when a stage runs again."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.ingest.dir_scan import DirScanConfig, DirScanIngestSource
from voxkitchen.operators import registry
from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.pipeline import executor
from voxkitchen.pipeline.context import RunContext
from voxkitchen.pipeline.executor import CpuPoolExecutor
from voxkitchen.pipeline.loader import load_pipeline_spec
from voxkitchen.pipeline.progress import add_checksums, cut_key
from voxkitchen.pipeline.runner import StageFailedError, run_pipeline
from voxkitchen.runtime import env_resolver
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import load_audio_for_cut, recording_from_file


class SpyConfig(OperatorConfig):
    note: str = ""


class SpyOperator(Operator):
    """Measures the level and writes down every call.

    A file ``<action>-<cut id>`` in the work_dir makes it fail on that cut.
    """

    name = "spy_for_test"
    config_cls = SpyConfig

    def process(self, cuts: CutSet) -> CutSet:
        out = []
        for cut in cuts:
            root = self.ctx.work_dir.parent
            with (root / "calls.log").open("a") as f:
                f.write(f"{cut.id.split('__')[0]}\n")
            if (root / f"interrupt-{cut.id}").exists():
                raise KeyboardInterrupt
            if (root / f"fail-{cut.id}").exists():
                raise RuntimeError("cannot read")
            if (root / f"kill-{cut.id}").exists():
                os.kill(os.getpid(), signal.SIGKILL)
            level = float(np.median(load_audio_for_cut(cut)[0]))
            metrics = {
                "level": round(level, 2),
                "threads": float(os.environ.get("OMP_NUM_THREADS", 0)),
            }
            out.append(cut.model_copy(update={"metrics": metrics}))
        return CutSet(out)


@pytest.fixture(autouse=True)
def _register(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(registry._REGISTRY, SpyOperator.name, SpyOperator)
    env_resolver._derive_from_registry.cache_clear()
    yield
    env_resolver._derive_from_registry.cache_clear()


def _add_audio(root: Path, name: str, level: float = 0.5, sr: int = 8000) -> None:
    (root / "data").mkdir(exist_ok=True)
    sf.write(root / "data" / f"{name}.wav", np.full(sr // 10, level), sr)


def _calls(root: Path) -> list[str]:
    """Return and forget the recordings that the spy has worked on."""
    log = root / "calls.log"
    calls = sorted(log.read_text().split()) if log.exists() else []
    log.unlink(missing_ok=True)
    return calls


def _run(root: Path, *stages: str, **kwargs: str) -> dict[str, float]:
    """Run the stages over ``data`` and return {recording: level} of the result."""
    stages = stages or ("{ name: spy, op: spy_for_test }",)
    yaml_path = root / "p.yaml"
    yaml_path.write_text(
        f'version: "0.1"\nname: p\nwork_dir: {root / "work"}\nnum_cpu_workers: 1\n'
        f"ingest: {{ source: dir, args: {{ root: {root / 'data'} }} }}\nstages:\n"
        + "\n".join(f"  - {stage}" for stage in stages),
        encoding="utf-8",
    )
    run_pipeline(load_pipeline_spec(yaml_path), **kwargs)  # type: ignore[arg-type]
    last = sorted((root / "work").glob("[0-9]*/cuts.jsonl.gz"))[-1]
    return {c.id.split("__")[0]: c.metrics.get("level", 0.0) for c in CutSet.from_jsonl_gz(last)}


def test_an_interrupted_stage_continues_where_it_stopped(tmp_path: Path) -> None:
    for name in "abcd":
        _add_audio(tmp_path, name)
    (tmp_path / "interrupt-c").touch()
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path)
    assert _calls(tmp_path) == ["a", "b", "c"]

    (tmp_path / "interrupt-c").unlink()
    assert _run(tmp_path) == dict.fromkeys("abcd", 0.5)
    assert _calls(tmp_path) == ["c", "d"]
    stats = json.loads((tmp_path / "work/00_spy/_stats.json").read_text())
    assert (stats["cuts_in"], stats["cuts_out"], stats["cuts_reused"]) == (4, 4, 2)


def test_a_failing_cut_costs_no_other_work(tmp_path: Path) -> None:
    """Regression: the whole shard ran a second time."""
    for name in "abcd":
        _add_audio(tmp_path, name)
    (tmp_path / "fail-b").touch()
    assert _run(tmp_path) == dict.fromkeys("acd", 0.5)
    assert _calls(tmp_path) == ["a", "b", "c", "d"]


RESAMPLE = "{ name: resample, op: resample, args: { target_sr: 16000 } }"
SPY = "{ name: spy, op: spy_for_test }"
IDENTITY = "{ name: last, op: identity }"


@pytest.mark.parametrize(
    "stages", [(SPY,), (RESAMPLE, SPY, RESAMPLE.replace("name: resample", "name: again"))]
)
def test_changes_of_the_input_are_noticed(tmp_path: Path, stages: tuple[str, ...]) -> None:
    """Regression: "all stages already complete, nothing to run".

    In the second case, the audio that the spy read has been garbage-collected.
    """
    for name in "abc":
        _add_audio(tmp_path, name)
    assert _run(tmp_path, *stages) == dict.fromkeys("abc", 0.5)
    assert _calls(tmp_path) == ["a", "b", "c"]
    assert _run(tmp_path, *stages) == dict.fromkeys("abc", 0.5)
    assert _calls(tmp_path) == []

    _add_audio(tmp_path, "d")
    assert _run(tmp_path, *stages) == dict.fromkeys("abcd", 0.5)
    assert _calls(tmp_path) == ["d"]

    _add_audio(tmp_path, "b", level=0.25)
    (tmp_path / "data/a.wav").unlink()
    assert _run(tmp_path, *stages) == {"b": 0.25, "c": 0.5, "d": 0.5}
    assert _calls(tmp_path) == ["b"]


def test_results_survive_when_the_input_is_not_there(tmp_path: Path) -> None:
    """The disk is not mounted, or the recordings were deleted to save space."""
    _add_audio(tmp_path, "a")
    expected = _run(tmp_path)
    (tmp_path / "data/a.wav").rename(tmp_path / "a.wav")
    assert _run(tmp_path) == expected
    (tmp_path / "data").rmdir()
    assert _run(tmp_path) == expected
    assert _calls(tmp_path) == ["a"]


def test_changed_args_and_resume_from_process_everything(tmp_path: Path) -> None:
    for name in "ab":
        _add_audio(tmp_path, name)
    _run(tmp_path, SPY, IDENTITY)
    _calls(tmp_path)
    _run(tmp_path, "{ name: spy, op: spy_for_test, args: { note: new } }", IDENTITY)
    assert _calls(tmp_path) == ["a", "b"]

    (tmp_path / "interrupt-b").touch()
    changed = "{ name: spy, op: spy_for_test, args: { note: new } }"
    for _ in range(2):  # also when it was interrupted: the code may have been edited
        with pytest.raises(KeyboardInterrupt):
            _run(tmp_path, changed, IDENTITY, resume_from="spy")
        assert _calls(tmp_path) == ["a", "b"]
    (tmp_path / "interrupt-b").unlink()
    _run(tmp_path, changed, IDENTITY)
    assert _calls(tmp_path) == ["b"]


def test_changing_an_early_stage_keeps_later_results_for_equal_cuts(tmp_path: Path) -> None:
    for name in "ab":
        _add_audio(tmp_path, name)
    _run(tmp_path, "{ name: f, op: duration_filter, args: { min_duration: 0.01 } }", SPY)
    _calls(tmp_path)
    _add_audio(tmp_path, "c")
    _run(tmp_path, "{ name: f, op: duration_filter, args: { min_duration: 0.02 } }", SPY)
    assert _calls(tmp_path) == ["c"]


def test_trying_out_a_filter_does_not_cost_later_results(tmp_path: Path) -> None:
    """A model stage after the filter must not start over at every new threshold."""
    _add_audio(tmp_path, "short")
    sf.write(tmp_path / "data/long.wav", np.full(8000, 0.5), 8000)

    def run(min_duration: float) -> set[str]:
        filter_ = f"{{ name: f, op: duration_filter, args: {{ min_duration: {min_duration} }} }}"
        return set(_run(tmp_path, RESAMPLE, filter_, SPY, IDENTITY))

    assert run(0.0) == {"short", "long"}
    assert _calls(tmp_path) == ["long", "short"]
    assert run(0.5) == {"long"}
    assert run(100) == set()
    assert run(0.0) == {"short", "long"}
    assert _calls(tmp_path) == []


def _audio_cut(make: Callable[..., RunContext], root: Path, level: float) -> tuple[RunContext, Cut]:
    """Return a cut whose audio looks as if a stage had just written it."""
    ctx = make(stage_name="spy")
    audio = ctx.stage_dir / "derived/a.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    sf.write(audio, np.full(800, level), 8000)
    recording = recording_from_file(audio, recording_id="a")
    _add_audio(root, "a")
    cut = next(iter(DirScanIngestSource(DirScanConfig(root=str(root / "data")), ctx).run()))
    return ctx, cut.model_copy(update={"recording": recording})


MEL = "{{ name: mel, op: mel_extract, args: {{ output_dir: {} }} }}"


@pytest.mark.parametrize("outside", [False, True])
def test_a_result_is_not_used_after_its_file_was_overwritten(tmp_path: Path, outside: bool) -> None:
    """Input A, then B, then A again: the file of the cut holds B's features."""
    mel = MEL.format(tmp_path / "mel") if outside else "{ name: mel, op: mel_extract }"

    def features(level: float) -> np.ndarray:  # type: ignore[type-arg]
        _add_audio(tmp_path, "a", level)
        os.utime(tmp_path / "data/a.wav", ns=(0, int(level * 100)))
        _run(tmp_path, SPY, mel)
        (cut,) = CutSet.from_jsonl_gz(tmp_path / "work/01_mel/cuts.jsonl.gz")
        return np.load(cut.custom["mel_path"])  # type: ignore[no-any-return]

    first, second, third = features(0.5), features(0.25), features(0.5)
    assert np.array_equal(first, third)
    assert not np.array_equal(first, second)


def test_damaged_progress_files_are_not_fatal(tmp_path: Path) -> None:
    for name in "ab":
        _add_audio(tmp_path, name)
    _run(tmp_path)
    progress = tmp_path / "work/00_spy/_progress"
    done = progress / "done.jsonl.gz"
    done.write_bytes(done.read_bytes()[:-20])
    (progress / "0-killed.jsonl").write_text('key\t{}\t[{"id": "cut sho')
    _add_audio(tmp_path, "c")
    assert _run(tmp_path) == dict.fromkeys("abc", 0.5)


def test_files_named_in_the_args_belong_to_the_result(tmp_path: Path) -> None:
    """New noise recordings and one new cut must not give a mix of old and new noise."""
    noise = tmp_path / "noise"
    noise.mkdir()
    (noise / "n.wav").write_bytes(b"1")
    stage = f"{{ name: spy, op: spy_for_test, args: {{ note: {noise} }} }}"
    _add_audio(tmp_path, "a")
    _run(tmp_path, stage)
    _add_audio(tmp_path, "b")
    _run(tmp_path, stage)
    assert _calls(tmp_path) == ["a", "b"]
    (noise / "n.wav").write_bytes(b"22")
    _add_audio(tmp_path, "c")
    _run(tmp_path, stage)
    assert _calls(tmp_path) == ["a", "b", "c"]


def test_edited_audio_is_noticed_although_the_manifest_has_its_checksum(tmp_path: Path) -> None:
    """The manifest of an earlier run as input of another pipeline."""
    _add_audio(tmp_path, "a")
    _run(tmp_path, RESAMPLE)
    manifest = tmp_path / "work/00_resample/cuts.jsonl.gz"
    (cut,) = CutSet.from_jsonl_gz(manifest)
    assert cut.recording is not None and cut.recording.checksum is not None
    before = cut_key(cut, tmp_path / "other")
    assert before != cut_key(cut, tmp_path / "work")
    os.utime(cut.recording.sources[0].source, ns=(0, 0))
    assert before != cut_key(cut, tmp_path / "other")


def test_a_run_of_an_older_version_says_that_input_is_not_checked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _add_audio(tmp_path, "a")
    _run(tmp_path)
    (tmp_path / "work/_input.json.gz").unlink()
    _add_audio(tmp_path, "b")
    assert _run(tmp_path) == {"a": 0.5}
    assert "--resume-from spy" in caplog.text


def test_derived_audio_on_another_disk(tmp_path: Path) -> None:
    """derived/ is a symlink: it is replaced, and what it points at stays."""
    for name in "ab":
        _add_audio(tmp_path, name)
    _run(tmp_path, RESAMPLE, SPY)
    derived = tmp_path / "work/00_resample/derived"
    derived.rename(tmp_path / "elsewhere")
    derived.symlink_to(tmp_path / "elsewhere")
    _run(tmp_path, RESAMPLE.replace("16000", "24000"), SPY)
    assert len(list((tmp_path / "elsewhere").iterdir())) == 2


def test_equal_audio_has_an_equal_checksum(
    tmp_path: Path, make_run_context: Callable[..., RunContext]
) -> None:
    """Stages after one whose audio was garbage-collected can keep their results.

    Regression: WAV files with float samples contain the time at which they were written.
    """
    checksums = []
    for written_at, level in enumerate((0.5, 0.5, 0.25)):
        ctx, cut = _audio_cut(make_run_context, tmp_path, level)
        assert cut.recording is not None
        audio = Path(cut.recording.sources[0].source)
        sf.write(audio, np.full(800, level), 8000, subtype="FLOAT")
        header = bytearray(audio.read_bytes())
        header[header.index(b"PEAK") + 12] = written_at
        audio.write_bytes(header)
        (cut,) = add_checksums([cut], ctx.stage_dir)
        assert cut.recording is not None
        checksums.append(cut.recording.checksum)
    assert checksums[0] == checksums[1] != checksums[2]


def _cuts(make: Callable[..., RunContext], root: Path, n: int) -> tuple[RunContext, CutSet]:
    for i in range(n):
        _add_audio(root, f"c{i}")
    ctx = make(stage_name="spy")
    return ctx, DirScanIngestSource(DirScanConfig(root=str(root / "data")), ctx).run()


def test_a_killed_worker_ends_the_stage_and_costs_only_its_cut(
    tmp_path: Path, make_run_context: Callable[..., RunContext]
) -> None:
    """Regression: the run waited forever, as multiprocessing.Pool does."""
    ctx, cuts = _cuts(make_run_context, tmp_path, 6)
    root = ctx.work_dir.parent
    (root / "kill-c4").touch()
    with pytest.raises(RuntimeError, match="memory was used up"):
        CpuPoolExecutor(num_workers=2).run(SpyOperator, SpyConfig(), cuts, ctx)
    assert "c4" in _calls(root)

    (root / "kill-c4").unlink()
    result = CpuPoolExecutor(num_workers=2).run(SpyOperator, SpyConfig(), cuts, ctx)
    assert [c.id for c in result] == [f"c{i}" for i in range(6)]
    again = _calls(root)  # c5, and one cut that the other worker had not finished
    assert "c4" in again and len(again) <= 3


def test_workers_share_the_cores(
    tmp_path: Path, make_run_context: Callable[..., RunContext], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: every worker started one thread per core."""
    monkeypatch.setattr(executor, "usable_cores", lambda: 6)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    ctx, cuts = _cuts(make_run_context, tmp_path, 4)
    pool = CpuPoolExecutor(num_workers=2)
    assert {c.metrics["threads"] for c in pool.run(SpyOperator, SpyConfig(), cuts, ctx)} == {3.0}
    assert "OMP_NUM_THREADS" not in os.environ

    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    config = SpyConfig(note="again")
    assert {c.metrics["threads"] for c in pool.run(SpyOperator, config, cuts, ctx)} == {5.0}


class UnpicklableError(Exception):
    def __init__(self, url: str, status: int) -> None:
        super().__init__(f"{url}: {status}")


class BrokenSetupOperator(SpyOperator):
    """The errors are such that the worker or its connection could mistake them."""

    name = "broken_setup_for_test"

    def setup(self) -> None:
        note = self.config.note  # type: ignore[attr-defined]
        if note == "exit":
            raise SystemExit(0)
        raise {
            "import": ImportError("no such model"),
            "connection": ConnectionResetError("no such model"),
            "eof": EOFError("no such model"),
            "unpicklable": UnpicklableError("no such model", 404),
        }[note]


@pytest.mark.parametrize("note", ["import", "connection", "eof", "unpicklable", "exit"])
def test_an_error_in_setup_reaches_the_user(
    tmp_path: Path, make_run_context: Callable[..., RunContext], note: str
) -> None:
    ctx, cuts = _cuts(make_run_context, tmp_path, 4)
    message = "ended before" if note == "exit" else "no such model"
    with pytest.raises(Exception, match=message):
        CpuPoolExecutor(num_workers=2).run(BrokenSetupOperator, SpyConfig(note=note), cuts, ctx)


class LeavesThreadOperator(SpyOperator):
    """Some libraries start threads that never end."""

    name = "leaves_thread_for_test"

    def setup(self) -> None:
        threading.Thread(target=time.sleep, args=(600,)).start()


def test_a_thread_of_the_operator_does_not_keep_the_run_waiting(
    tmp_path: Path, make_run_context: Callable[..., RunContext]
) -> None:
    ctx, cuts = _cuts(make_run_context, tmp_path, 4)
    result = CpuPoolExecutor(num_workers=2).run(LeavesThreadOperator, SpyConfig(), cuts, ctx)
    assert len(result) == 4


def test_workers_can_clean_up() -> None:
    """Otherwise Python warns about leaked semaphores at the end, e.g. those of tqdm."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from voxkitchen.pipeline.executor import _in_processes\n"
            "from tests.unit.pipeline.test_progress import use_lock\n"
            "print(sorted(_in_processes(use_lock, [(), ()], [1, 2, 3])))",
        ],
        cwd=Path(__file__).parents[3],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert result.stdout == "[1, 2, 3]\n", result.stderr
    assert "leaked" not in result.stderr


def use_lock(items: Iterator[int]) -> Iterator[int]:
    global _lock
    _lock = multiprocessing.get_context("spawn").RLock()
    yield from items


def test_workers_end_with_the_main_process(tmp_path: Path) -> None:
    """Otherwise they write into the directory while the next run uses it."""
    main = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from voxkitchen.pipeline.executor import _in_processes, _run_whole\n"
            "from tests.unit.pipeline.test_progress import wait_forever\n"
            f"list(_in_processes(wait_forever, [({str(tmp_path / 'pid')!r},)], []))",
        ],
        cwd=Path(__file__).parents[3],
    )
    pid_file = tmp_path / "pid"
    deadline = time.monotonic() + 60
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    main.kill()
    main.wait()
    while time.monotonic() < deadline:
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("the worker is still there")


def wait_forever(pid_file: str, _items: object) -> None:
    Path(pid_file).write_text(str(os.getpid()))
    time.sleep(120)


class DiesOnImport:
    """Pickled like an operator class, but kills the process that loads it."""

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return os._exit, (3,)


def test_a_worker_that_cannot_start_ends_the_stage() -> None:
    """Regression: the run waited forever if the cuts did not fit into the pipe."""
    workers: list[tuple[object, ...]] = [(DiesOnImport(),), (DiesOnImport(),)]
    with pytest.raises(RuntimeError, match="exit code 3"):
        list(executor._in_processes(executor._run_whole, workers, ["x" * 10**7] * 2))


def test_all_cuts_failing_is_still_an_error(tmp_path: Path) -> None:
    _add_audio(tmp_path, "a")
    (tmp_path / "fail-a").touch()
    with pytest.raises(StageFailedError, match="cannot read"):
        _run(tmp_path)
