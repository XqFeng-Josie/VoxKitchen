"""Unit tests for the real `vkit run` command."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import voxkitchen.cli.run as run_module
from typer.testing import CliRunner
from voxkitchen.cli.main import app
from voxkitchen.pipeline.spec import IngestSpec, PipelineSpec, StageSpec
from voxkitchen.runtime import schemas as schemas_module
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.io import SCHEMA_VERSION, HeaderRecord
from voxkitchen.schema.provenance import Provenance


def _seed_manifest(path: Path, n: int = 3) -> None:
    cuts = [
        Cut(
            id=f"c{i}",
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
        for i in range(n)
    ]
    header = HeaderRecord(
        schema_version=SCHEMA_VERSION,
        created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
        pipeline_run_id="fixture",
        stage_name="00_ingest",
    )
    CutSet(cuts).to_jsonl_gz(path, header)


def test_run_completes_simple_pipeline(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest)
    work_dir = tmp_path / "work"
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: clirun
work_dir: {work_dir}
num_cpu_workers: 1
ingest:
  source: manifest
  args:
    path: {input_manifest}
stages:
  - {{ name: s0, op: identity }}
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path)])
    assert result.exit_code == 0
    assert (work_dir / "00_s0" / "_SUCCESS").exists()


def test_run_with_stop_at(tmp_path: Path) -> None:
    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest)
    work_dir = tmp_path / "work"
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: stopat
work_dir: {work_dir}
num_cpu_workers: 1
ingest:
  source: manifest
  args: {{ path: {input_manifest} }}
stages:
  - {{ name: s0, op: identity }}
  - {{ name: s1, op: identity }}
  - {{ name: s2, op: identity }}
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path), "--stop-at", "s1"])
    assert result.exit_code == 0
    assert (work_dir / "01_s1" / "_SUCCESS").exists()
    assert not (work_dir / "02_s2").exists()


def test_run_stage_failure_exits_1_not_2(tmp_path: Path, monkeypatch) -> None:
    """Stage-level failures are runtime errors (exit 1), not bad-invocation (exit 2).

    The convention across the CLI: code 1 covers "ran but failed" (file
    missing, validation failed, stage exception); code 2 is reserved for
    "invocation is malformed" (unknown flag, missing docker binary, unknown
    category). A stage exception belongs in the first bucket.
    """
    from voxkitchen.cli import run as run_cli
    from voxkitchen.pipeline.runner import StageFailedError

    def _raise_stage_failure(*_args, **_kwargs) -> None:
        raise StageFailedError("vad", RuntimeError("synthetic operator crash"))

    monkeypatch.setattr(run_cli, "run_pipeline", _raise_stage_failure)

    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest)
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: stagefail
work_dir: {tmp_path / "work"}
ingest: {{ source: manifest, args: {{ path: {input_manifest} }} }}
stages:
  - {{ name: vad, op: identity }}
""",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["run", str(yaml_path)])
    assert result.exit_code == 1, result.output
    assert "stage failed" in result.output


def _write_fake_schemas(tmp_path: Path) -> Path:
    schemas_path = tmp_path / "op_schemas.json"
    schemas_path.write_text(
        json.dumps(
            {
                "fake_remote_op": {
                    "config_schema": {
                        "type": "object",
                        "properties": {"threshold": {"type": "integer"}},
                        "required": ["threshold"],
                        "additionalProperties": False,
                    },
                    "required_extras": ["asr"],
                    "device": "gpu",
                    "module": "fake",
                    "doc": "",
                }
            }
        ),
        encoding="utf-8",
    )
    return schemas_path


def test_run_lists_missing_dependencies_before_starting(tmp_path: Path, monkeypatch) -> None:
    """A pipeline this environment cannot run must fail up front with both ways
    to fix it, not with ModuleNotFoundError after some stages already ran."""
    import voxkitchen.cli.hints as hints_module

    missing = {"pitch_stats": ["pyworld"]}
    monkeypatch.setattr(hints_module, "missing_modules", lambda op: missing.get(op, []))
    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest, n=1)
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: missing-deps
work_dir: {tmp_path / "work"}
ingest: {{ source: manifest, args: {{ path: {input_manifest} }} }}
stages:
  - {{ name: s0, op: identity }}
  - {{ name: pitch, op: pitch_stats }}
""",
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["run", str(yaml_path)])

    assert result.exit_code == 1
    assert "pitch_stats: needs pyworld" in result.output
    assert "vkit docker run --tag slim" in result.output
    assert 'pip install "voxkitchen[pitch]"' in result.output
    assert not (tmp_path / "work").exists()


def test_run_resume_continues_the_latest_run(tmp_path: Path) -> None:
    """Regression: with ${run_id} in work_dir (the default in every template)
    a second invocation always started from scratch."""
    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest, n=2)
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: resumable
work_dir: {tmp_path}/work/${{name}}-${{run_id}}
num_cpu_workers: 1
ingest: {{ source: manifest, args: {{ path: {input_manifest} }} }}
stages:
  - {{ name: s0, op: identity }}
  - {{ name: s1, op: identity }}
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    assert runner.invoke(app, ["run", str(yaml_path), "--stop-at", "s0"]).exit_code == 0
    (run_dir,) = (tmp_path / "work").iterdir()
    first_stage_mtime = (run_dir / "00_s0" / "cuts.jsonl.gz").stat().st_mtime_ns

    assert runner.invoke(app, ["run", str(yaml_path), "--resume"]).exit_code == 0

    assert [d.name for d in (tmp_path / "work").iterdir()] == [run_dir.name]
    assert (run_dir / "01_s1" / "_SUCCESS").exists()
    assert (run_dir / "00_s0" / "cuts.jsonl.gz").stat().st_mtime_ns == first_stage_mtime

    # Without the flag a new run starts.
    assert runner.invoke(app, ["run", str(yaml_path)]).exit_code == 0
    assert len(list((tmp_path / "work").iterdir())) == 2


def test_run_dry_run_uses_schema_fallback_for_out_of_env_operator(
    tmp_path: Path, monkeypatch
) -> None:
    schemas_path = _write_fake_schemas(tmp_path)
    monkeypatch.setenv("VKIT_OP_SCHEMAS", str(schemas_path))
    schemas_module.reset_cache()

    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        """
version: "0.1"
name: dryrun
work_dir: /tmp/work
ingest: { source: manifest, args: { path: /tmp/in.jsonl.gz } }
stages:
  - { name: remote, op: fake_remote_op, args: { threshold: 5 } }
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path), "--dry-run"])
    schemas_module.reset_cache()

    assert result.exit_code == 0, result.output
    assert "fake_remote_op" in result.output
    assert "schema" in result.output
    assert "gpu" in result.output
    assert "recommended image: asr" in result.output


def test_run_dry_run_schema_fallback_reports_bad_args(tmp_path: Path, monkeypatch) -> None:
    schemas_path = _write_fake_schemas(tmp_path)
    monkeypatch.setenv("VKIT_OP_SCHEMAS", str(schemas_path))
    schemas_module.reset_cache()

    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        """
version: "0.1"
name: dryrun
work_dir: /tmp/work
ingest: { source: manifest, args: { path: /tmp/in.jsonl.gz } }
stages:
  - { name: remote, op: fake_remote_op, args: { threshold: "bad" } }
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path), "--dry-run"])
    schemas_module.reset_cache()

    assert result.exit_code == 1
    assert "invalid args" in result.output
    assert "vkit docker doctor" in result.output


def test_run_dry_run_warns_when_ingest_dir_is_missing(tmp_path: Path) -> None:
    yaml_path = tmp_path / "pipeline.yaml"
    missing = tmp_path / "missing-data"
    yaml_path.write_text(
        f"""
version: "0.1"
name: dryrun
work_dir: {tmp_path / "work"}
ingest:
  source: dir
  args:
    root: {missing}
stages:
  - {{ name: s0, op: identity }}
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path), "--dry-run"])

    assert result.exit_code == 0
    assert "warning:" in result.output
    assert "ingest root" in result.output


def test_run_dry_run_warns_when_ingest_dir_has_no_audio(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    yaml_path = tmp_path / "pipeline.yaml"
    yaml_path.write_text(
        f"""
version: "0.1"
name: dryrun
work_dir: {tmp_path / "work"}
ingest:
  source: dir
  args:
    root: {data_dir}
stages:
  - {{ name: s0, op: identity }}
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(app, ["run", str(yaml_path), "--dry-run"])

    assert result.exit_code == 0
    assert "contains no supported audio files" in " ".join(result.output.split())


def test_pack_huggingface_output_hint_uses_configured_output_dir(tmp_path: Path) -> None:
    spec = PipelineSpec(
        version="0.1",
        name="hf",
        work_dir=str(tmp_path / "work"),
        ingest=IngestSpec(source="manifest", args={"path": str(tmp_path / "in.jsonl.gz")}),
        stages=[
            StageSpec(name="prep", op="identity"),
            StageSpec(
                name="pack",
                op="pack_huggingface",
                args={"output_dir": "./output/hf_dataset"},
            ),
        ],
    )

    assert run_module._pack_huggingface_output_dir(spec, max_stage_idx=1) == Path(
        "./output/hf_dataset"
    )


def test_pack_huggingface_output_hint_uses_stage_default(tmp_path: Path) -> None:
    spec = PipelineSpec(
        version="0.1",
        name="hf",
        work_dir=str(tmp_path / "work"),
        ingest=IngestSpec(source="manifest", args={"path": str(tmp_path / "in.jsonl.gz")}),
        stages=[StageSpec(name="pack", op="pack_huggingface")],
    )

    assert run_module._pack_huggingface_output_dir(spec, max_stage_idx=0) == (
        tmp_path / "work" / "00_pack" / "hf_output"
    )


def test_run_warns_when_all_input_cuts_were_dropped(tmp_path: Path) -> None:
    """A pipeline that ingests N > 0 cuts and outputs 0 must surface a
    prominent warning before 'pipeline complete'. Otherwise users get a
    green success message with no signal that every operator failed."""
    input_manifest = tmp_path / "in.jsonl.gz"
    _seed_manifest(input_manifest, n=3)
    work_dir = tmp_path / "work"

    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        f"""\
version: "0.1"
name: drop-all
work_dir: {work_dir}
num_cpu_workers: 1
ingest:
  source: manifest
  args:
    path: {input_manifest}
stages:
  - name: filter
    op: duration_filter
    args:
      min_duration: 9999999
  - name: identity
    op: identity
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(yaml_path)])
    # exit code must remain 0 — an empty output is allowed by design
    assert result.exit_code == 0, result.output
    # The warning must appear before 'pipeline complete'
    output = result.output
    warning = "stage 'filter' (duration_filter) dropped all 3 cuts"
    assert warning in output, f"expected an all-cuts-dropped warning, got:\n{output}"
    # Warning must precede the completion line
    warn_idx = output.index(warning)
    complete_idx = output.index("pipeline complete")
    assert warn_idx < complete_idx, "warning must appear before 'pipeline complete'"


def test_an_empty_result_names_the_filter_conditions(tmp_path: Path) -> None:
    """Regression: it blamed a silent operator failure, and `inspect errors` was empty."""
    _seed_manifest(tmp_path / "in.jsonl.gz", n=3)
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        f"""\
version: "0.1"
name: strict-filter
work_dir: {tmp_path / "work"}
ingest: {{ source: manifest, args: {{ path: {tmp_path / "in.jsonl.gz"} }} }}
stages:
  - {{ name: identity, op: identity }}
  - {{ name: filter, op: quality_score_filter, args: {{ conditions: ["duration > 0", "duration > 900"] }} }}
  - {{ name: pack, op: identity }}
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(yaml_path)])
    output = " ".join(result.output.split())
    assert "stage 'filter' (quality_score_filter) dropped all 3 cuts" in output
    assert "Conditions they failed: `duration > 900` (3)." in output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("{ root: ./missing }", "ingest failed: audio directory not found"),
        ("{ rot: ./data }", "unknown arg: rot (did you mean: root?)"),
    ],
)
def test_wrong_ingest_args_give_a_short_error(tmp_path: Path, args: str, message: str) -> None:
    """Regression: a traceback of 60 lines, and `vkit validate` said "valid"."""
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text(
        f'version: "0.1"\nname: p\nwork_dir: {tmp_path / "work"}\n'
        f"ingest: {{ source: dir, args: {args} }}\nstages: [{{ name: a, op: identity }}]\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(yaml_path)])
    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    assert len(result.output.splitlines()) < 8
    for command in (["validate"], ["run", "--dry-run"]):
        checked = CliRunner().invoke(app, [*command, str(yaml_path)])
        assert (checked.exit_code == 1) == ("unknown arg" in message), checked.output


def test_resume_ignores_runs_of_other_pipelines(tmp_path: Path) -> None:
    """With a shared work_dir pattern, --resume must not overwrite another
    pipeline's results."""
    from voxkitchen.cli.run import find_latest_run_id

    def _pipeline(name: str, manifest: str) -> Path:
        _seed_manifest(tmp_path / manifest, n=2)
        path = tmp_path / f"{name}-{manifest}.yaml"
        path.write_text(
            f"""
version: "0.1"
name: {name}
work_dir: {tmp_path}/runs/${{run_id}}
num_cpu_workers: 1
ingest: {{ source: manifest, args: {{ path: {tmp_path / manifest} }} }}
stages:
  - {{ name: s0, op: identity }}
""",
            encoding="utf-8",
        )
        return path

    one = _pipeline("one", "in1.jsonl.gz")
    assert CliRunner().invoke(app, ["run", str(one)]).exit_code == 0
    assert find_latest_run_id(one) is not None
    assert find_latest_run_id(_pipeline("two", "in1.jsonl.gz")) is None  # other name
    assert find_latest_run_id(_pipeline("one", "in2.jsonl.gz")) is None  # other data

    result = CliRunner().invoke(app, ["run", str(_pipeline("two", "in1.jsonl.gz")), "--resume"])
    assert "starting a new one" in result.output
    assert len(list((tmp_path / "runs").iterdir())) == 2
