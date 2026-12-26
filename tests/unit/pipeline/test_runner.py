"""Unit tests for voxkitchen.pipeline.runner.run_pipeline."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from voxkitchen.pipeline.loader import load_pipeline_spec
from voxkitchen.pipeline.runner import StageFailedError, run_pipeline
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.io import SCHEMA_VERSION, HeaderRecord, read_cuts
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
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="fixture",
        ),
    )


def _write_input_manifest(path: Path, n: int = 4) -> None:
    header = HeaderRecord(
        schema_version=SCHEMA_VERSION,
        created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
        pipeline_run_id="fixture",
        stage_name="00_ingest",
    )
    CutSet([_cut(f"c{i}") for i in range(n)]).to_jsonl_gz(path, header)


def _write_pipeline_yaml(
    path: Path, work_dir: Path, input_manifest: Path, num_stages: int = 2
) -> None:
    stages = "\n".join(f"  - {{ name: s{i}, op: identity }}" for i in range(num_stages))
    path.write_text(
        f"""
version: "0.1"
name: runner-test
work_dir: {work_dir}
num_gpus: 1
num_cpu_workers: 1
ingest:
  source: manifest
  args:
    path: {input_manifest}
stages:
{stages}
""",
        encoding="utf-8",
    )


def test_runner_completes_simple_pipeline(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=2)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec)

    # Both stages should have written _SUCCESS + cuts.jsonl.gz
    assert (work_dir / "00_s0" / "_SUCCESS").exists()
    assert (work_dir / "00_s0" / "cuts.jsonl.gz").exists()
    assert (work_dir / "01_s1" / "_SUCCESS").exists()
    assert (work_dir / "01_s1" / "cuts.jsonl.gz").exists()


def test_runner_preserves_cut_count_through_stages(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest, n=5)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=3)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec)

    final_cuts = list(read_cuts(work_dir / "02_s2" / "cuts.jsonl.gz"))
    assert len(final_cuts) == 5


def test_runner_writes_run_yaml_snapshot(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec)

    run_snapshot = work_dir / "run.yaml"
    assert run_snapshot.exists()
    text = run_snapshot.read_text()
    assert "runner-test" in text
    assert "run-fixed" in text


def test_runner_resume_skips_completed_stages(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest, n=3)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=3)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    # First run: complete all stages
    run_pipeline(spec)

    # Delete stage 2's output and re-run — stages 0 and 1 should be skipped
    (work_dir / "02_s2" / "_SUCCESS").unlink()
    (work_dir / "02_s2" / "cuts.jsonl.gz").unlink()

    # Touch stage 1's cuts to ensure it's NOT re-read (we want to verify skip)
    stage1_marker = work_dir / "01_s1" / "cuts.jsonl.gz"
    original_mtime = stage1_marker.stat().st_mtime

    run_pipeline(spec)

    # Stage 1 manifest must not have been rewritten
    assert stage1_marker.stat().st_mtime == original_mtime
    # Stage 2 must now be complete
    assert (work_dir / "02_s2" / "_SUCCESS").exists()


def test_runner_stops_at_stage(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=3)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec, stop_at="s1")

    assert (work_dir / "01_s1" / "_SUCCESS").exists()
    assert not (work_dir / "02_s2").exists()


def test_runner_generates_report_on_success(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=2)

    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec)

    assert (work_dir / "report.html").exists()
    html = (work_dir / "report.html").read_text()
    assert "VoxKitchen" in html


def test_runner_raises_stage_failed_when_operator_missing(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    pipeline_yaml.write_text(
        f"""
version: "0.1"
name: bad-op
work_dir: {work_dir}
num_cpu_workers: 1
ingest:
  source: manifest
  args:
    path: {input_manifest}
stages:
  - {{ name: s0, op: nonexistent_operator }}
""",
        encoding="utf-8",
    )
    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")

    with pytest.raises(StageFailedError):
        run_pipeline(spec)


def _audio_pipeline(tmp_path: Path, *, target_sr: int, min_duration: float = 0.0) -> Path:
    """resample → duration_filter → pack_jsonl over ``tmp_path/data``."""
    path = tmp_path / "audio.yaml"
    path.write_text(
        f"""
version: "0.1"
name: audio
work_dir: {tmp_path / "work"}
num_cpu_workers: 1
ingest: {{ source: dir, args: {{ root: {tmp_path / "data"} }} }}
stages:
  - {{ name: rs, op: resample, args: {{ target_sr: {target_sr} }} }}
  - {{ name: filter, op: duration_filter, args: {{ min_duration: {min_duration} }} }}
  - {{ name: pack, op: pack_jsonl }}
""",
        encoding="utf-8",
    )
    return path


def _seed_audio(tmp_path: Path, wav: Path) -> None:
    (tmp_path / "data").mkdir()
    shutil.copy(wav, tmp_path / "data" / "a.wav")


def test_finished_pipeline_leaves_the_audio_its_manifest_points_at(
    tmp_path: Path, mono_wav_16k: Path
) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_audio_pipeline(tmp_path, target_sr=8000)))

    row = json.loads((tmp_path / "work" / "02_pack" / "manifest.jsonl").read_text())
    assert Path(row["audio_filepath"]).is_file()


def test_changed_args_rerun_only_the_affected_stages(tmp_path: Path, mono_wav_16k: Path) -> None:
    """Regression: re-running after editing the YAML reused the stale results."""
    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_audio_pipeline(tmp_path, target_sr=8000)))
    rs_manifest = tmp_path / "work" / "00_rs" / "cuts.jsonl.gz"
    before = rs_manifest.stat().st_mtime_ns

    # A downstream edit keeps the resampled audio and re-runs the filter.
    run_pipeline(load_pipeline_spec(_audio_pipeline(tmp_path, target_sr=8000, min_duration=99)))
    assert rs_manifest.stat().st_mtime_ns == before
    assert list(read_cuts(tmp_path / "work" / "02_pack" / "cuts.jsonl.gz")) == []

    # An upstream edit recomputes everything after it.
    run_pipeline(load_pipeline_spec(_audio_pipeline(tmp_path, target_sr=4000)))
    (cut,) = read_cuts(tmp_path / "work" / "02_pack" / "cuts.jsonl.gz")
    assert cut.recording is not None
    assert cut.recording.sampling_rate == 4000


def test_resume_from_reruns_completed_stages(tmp_path: Path) -> None:
    """Regression: --resume-from skipped the requested stage if it had completed."""
    input_manifest = tmp_path / "in.jsonl.gz"
    _write_input_manifest(input_manifest)
    work_dir = tmp_path / "work"
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, work_dir, input_manifest, num_stages=3)
    spec = load_pipeline_spec(pipeline_yaml, run_id="run-fixed")
    run_pipeline(spec)
    manifests = [work_dir / f"0{i}_s{i}" / "cuts.jsonl.gz" for i in range(3)]
    before = [m.stat().st_mtime_ns for m in manifests]

    run_pipeline(spec, resume_from="s1")

    after = [m.stat().st_mtime_ns for m in manifests]
    assert after[0] == before[0]
    assert after[1] > before[1]
    assert after[2] > before[2]


def test_rerun_regenerates_audio_that_was_garbage_collected(
    tmp_path: Path, mono_wav_16k: Path
) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    path = tmp_path / "two.yaml"

    def _write(gain: float) -> None:
        path.write_text(
            f"""
version: "0.1"
name: two
work_dir: {tmp_path / "work"}
num_cpu_workers: 1
ingest: {{ source: dir, args: {{ root: {tmp_path / "data"} }} }}
stages:
  - {{ name: rs, op: resample, args: {{ target_sr: 8000 }} }}
  - {{ name: vol, op: volume_perturb, args: {{ min_gain_db: {gain}, max_gain_db: {gain} }} }}
""",
            encoding="utf-8",
        )

    _write(-3.0)
    run_pipeline(load_pipeline_spec(path))
    assert not (tmp_path / "work" / "00_rs" / "derived").exists()  # collected

    _write(-6.0)  # only `vol` changed, but its input audio is gone
    run_pipeline(load_pipeline_spec(path))
    (cut,) = read_cuts(tmp_path / "work" / "01_vol" / "cuts.jsonl.gz")
    assert cut.custom["volume_gain_db"] == -6.0
    assert cut.recording is not None
    assert Path(cut.recording.sources[0].source).is_file()


def test_runner_rejects_duplicate_cut_ids(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    header = HeaderRecord(
        schema_version=SCHEMA_VERSION,
        created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
        pipeline_run_id="fixture",
        stage_name="00_ingest",
    )
    CutSet([_cut("same"), _cut("same")]).to_jsonl_gz(input_manifest, header)
    pipeline_yaml = tmp_path / "pipeline.yaml"
    _write_pipeline_yaml(pipeline_yaml, tmp_path / "work", input_manifest)

    with pytest.raises(StageFailedError, match="occur more than once"):
        run_pipeline(load_pipeline_spec(pipeline_yaml))


def _identity_pipeline(tmp_path: Path, **args: object) -> Path:
    """dir ingest → resample → duration_filter → identity → pack over ``tmp_path/data``."""
    path = tmp_path / "chain.yaml"
    path.write_text(
        f"""
version: "0.1"
name: chain
work_dir: {tmp_path / "work"}
num_cpu_workers: 1
ingest: {{ source: dir, args: {{ root: {args.get("root", tmp_path / "data")} }} }}
stages:
  - {{ name: a, op: resample, args: {{ target_sr: 8000 }} }}
  - {{ name: b, op: duration_filter, args: {{ min_duration: {args.get("min_duration", 0)} }} }}
  - {{ name: c, op: identity }}
  - {{ name: d, op: pack_jsonl }}
""",
        encoding="utf-8",
    )
    return path


def test_resume_from_does_not_build_on_outdated_stages(tmp_path: Path, mono_wav_16k: Path) -> None:
    """--resume-from d after editing b must not export the old result of b."""
    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path)))
    spec = load_pipeline_spec(_identity_pipeline(tmp_path, min_duration=99))
    run_pipeline(spec, resume_from="d")
    assert list(read_cuts(tmp_path / "work" / "03_d" / "cuts.jsonl.gz")) == []
    # Not even the export of the previous run is left.
    assert not (tmp_path / "work" / "03_d" / "manifest.jsonl").exists()


def test_stop_at_a_completed_stage_does_nothing(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    spec = load_pipeline_spec(_identity_pipeline(tmp_path))
    run_pipeline(spec, stop_at="a")
    run_pipeline(spec, stop_at="a")
    assert not (tmp_path / "work" / "01_b").exists()
    with pytest.raises(StageFailedError, match="unknown stage 'nope'"):
        run_pipeline(spec, stop_at="nope")


def test_repeated_tuning_with_stop_at_does_not_break_the_trash(
    tmp_path: Path, mono_wav_16k: Path
) -> None:
    """--stop-at returns before the trash is emptied, so it is filled repeatedly."""
    _seed_audio(tmp_path, mono_wav_16k)
    path = tmp_path / "tune.yaml"
    for gain in (-1.0, -2.0, -3.0, -4.0):
        path.write_text(
            f"""
version: "0.1"
name: tune
work_dir: {tmp_path / "work"}
num_cpu_workers: 1
ingest: {{ source: dir, args: {{ root: {tmp_path / "data"} }} }}
stages:
  - {{ name: rs, op: resample, args: {{ target_sr: 8000 }} }}
  - {{ name: vol, op: volume_perturb, args: {{ min_gain_db: {gain}, max_gain_db: {gain} }} }}
  - {{ name: pack, op: pack_jsonl }}
""",
            encoding="utf-8",
        )
        run_pipeline(load_pipeline_spec(path), stop_at="vol")
    (cut,) = read_cuts(tmp_path / "work" / "01_vol" / "cuts.jsonl.gz")
    assert cut.custom["volume_gain_db"] == -4.0


def test_runs_from_before_fingerprints_detect_edits(tmp_path: Path, mono_wav_16k: Path) -> None:
    """Old versions wrote empty markers; run.yaml tells which config they used."""
    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path)))
    for marker in (tmp_path / "work").glob("*/_SUCCESS"):
        marker.write_text("")
    before = (tmp_path / "work" / "00_a" / "cuts.jsonl.gz").stat().st_mtime_ns

    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path, min_duration=99)))

    assert list(read_cuts(tmp_path / "work" / "03_d" / "cuts.jsonl.gz")) == []
    # Not even the export of the previous run is left.
    assert not (tmp_path / "work" / "03_d" / "manifest.jsonl").exists()
    assert (tmp_path / "work" / "00_a" / "cuts.jsonl.gz").stat().st_mtime_ns == before


def test_lost_audio_of_an_old_run_is_regenerated_before_export(
    tmp_path: Path, mono_wav_16k: Path
) -> None:
    """Old versions deleted the last audio too, and pack_jsonl only references it."""
    _seed_audio(tmp_path, mono_wav_16k)
    spec = load_pipeline_spec(_identity_pipeline(tmp_path))
    run_pipeline(spec)
    shutil.rmtree(tmp_path / "work" / "00_a" / "derived")

    run_pipeline(spec, resume_from="d")

    row = json.loads((tmp_path / "work" / "03_d" / "manifest.jsonl").read_text())
    assert Path(row["audio_filepath"]).is_file()


def test_errors_of_an_earlier_attempt_are_cleared(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path)))
    stale = tmp_path / "work" / "02_c" / "_errors.jsonl"
    stale.write_text('{"cut_id": "x", "error": "old"}\n')
    # Now every cut is dropped before stage c, so it receives none.
    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path, min_duration=99)))
    assert not stale.exists()


def test_report_ignores_directories_of_removed_stages(tmp_path: Path, mono_wav_16k: Path) -> None:
    from voxkitchen.pipeline.checkpoint import existing_stage_dirs

    _seed_audio(tmp_path, mono_wav_16k)
    run_pipeline(load_pipeline_spec(_identity_pipeline(tmp_path)))
    path = tmp_path / "chain.yaml"
    path.write_text(path.read_text().replace("  - { name: c, op: identity }\n", ""))
    run_pipeline(load_pipeline_spec(path))
    work_dir = tmp_path / "work"
    assert (work_dir / "03_d").exists()  # left over from the longer pipeline
    assert [d.name for d in existing_stage_dirs(work_dir)] == ["00_a", "01_b", "02_d"]


def _run_stages(tmp_path: Path, *stages: str, name: str = "p", ingest: str = "", **kwargs) -> Path:  # type: ignore[no-untyped-def]
    """Run a pipeline over ``tmp_path/data`` and return its work_dir."""
    work_dir = tmp_path / "work"
    ingest = ingest or f"{{ source: dir, args: {{ root: {tmp_path / 'data'} }} }}"
    lines = "\n".join(f"  - {{ {stage} }}" for stage in stages)
    path = tmp_path / "p.yaml"
    path.write_text(
        f'version: "0.1"\nname: {name}\nwork_dir: {work_dir}\nnum_cpu_workers: 1\n'
        f"ingest: {ingest}\nstages:\n{lines}\n",
        encoding="utf-8",
    )
    run_pipeline(load_pipeline_spec(path), **kwargs)
    return work_dir


RESAMPLE = "name: rs, op: resample, args: { target_sr: 8000 }"
PACK = "name: pack, op: pack_jsonl"


def test_stage_that_was_removed_and_put_back_is_recomputed(
    tmp_path: Path, mono_wav_16k: Path
) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    _run_stages(tmp_path, RESAMPLE, PACK)
    shutil.copy(mono_wav_16k, tmp_path / "data" / "b.wav")
    _run_stages(tmp_path, RESAMPLE, resume_from="rs")
    work_dir = _run_stages(tmp_path, RESAMPLE, PACK)
    assert len((work_dir / "01_pack" / "manifest.jsonl").read_text().splitlines()) == 2


def test_audio_of_an_export_in_the_middle_is_kept(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    later = "name: rs2, op: resample, args: { target_sr: 4000 }"
    work_dir = _run_stages(tmp_path, RESAMPLE, PACK, later, "name: pack2, op: pack_jsonl")
    for manifest in ("01_pack", "03_pack2"):
        row = json.loads((work_dir / manifest / "manifest.jsonl").read_text())
        assert Path(row["audio_filepath"]).is_file()


def test_second_pipeline_does_not_overwrite_the_first(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    work_dir = _run_stages(tmp_path, RESAMPLE, PACK)
    row = json.loads((work_dir / "01_pack" / "manifest.jsonl").read_text())
    from_first = f"{{ source: manifest, args: {{ path: {work_dir / '01_pack/cuts.jsonl.gz'} }} }}"

    with pytest.raises(StageFailedError, match="holds the results of pipeline 'p'"):
        _run_stages(tmp_path, RESAMPLE, name="other", ingest=from_first)
    with pytest.raises(StageFailedError, match="which this run would empty"):
        _run_stages(tmp_path, RESAMPLE, ingest=from_first)
    assert Path(row["audio_filepath"]).is_file()
    assert (work_dir / "01_pack" / "_SUCCESS").exists()


def test_old_export_is_not_left_when_no_cut_remains(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    out = tmp_path / "out" / "train.jsonl"
    pack = f"name: pack, op: pack_jsonl, args: {{ output_path: {out} }}"
    _run_stages(tmp_path, "name: f, op: duration_filter, args: { min_duration: 0 }", pack)
    strict = "name: f, op: duration_filter, args: { min_duration: 99 }"
    with pytest.raises(StageFailedError, match=r"train\.jsonl still has the files"):
        _run_stages(tmp_path, strict, pack)
    out.unlink()
    _run_stages(tmp_path, strict, pack)


def test_typo_does_not_cost_finished_stages(tmp_path: Path, mono_wav_16k: Path) -> None:
    _seed_audio(tmp_path, mono_wav_16k)
    work_dir = _run_stages(tmp_path, RESAMPLE, PACK)
    wrong_root = f"{{ source: dir, args: {{ root: {tmp_path / 'dtaa'} }} }}"
    with pytest.raises(StageFailedError, match="not found"):
        _run_stages(tmp_path, RESAMPLE, PACK, ingest=wrong_root)
    with pytest.raises(StageFailedError, match="output_pth"):
        _run_stages(tmp_path, RESAMPLE, "name: pack, op: pack_jsonl, args: { output_pth: x }")
    assert (work_dir / "00_rs" / "_SUCCESS").exists()
    assert (work_dir / "01_pack" / "_SUCCESS").exists()


def test_results_of_earlier_runs_are_not_ingested(tmp_path: Path, mono_wav_16k: Path) -> None:
    """work_dir below the ingest root, as with ``root: .``"""
    _seed_audio(tmp_path, mono_wav_16k)
    everything = f"{{ source: dir, args: {{ root: {tmp_path} }} }}"
    _run_stages(tmp_path, RESAMPLE, PACK, ingest=everything)
    work_dir = _run_stages(tmp_path, RESAMPLE, PACK, ingest=everything, resume_from="rs")
    rows = [json.loads(x) for x in (work_dir / "01_pack/manifest.jsonl").read_text().splitlines()]
    # a.wav, and the fixture's own file next to data/
    assert sorted(r["id"] for r in rows) == ["a__rs8000", "mono_16k__rs8000"]
