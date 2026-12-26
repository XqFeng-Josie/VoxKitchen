"""Real implementation of `vkit run`."""

from __future__ import annotations

import glob
import json
import re
import signal
import sys
from collections import Counter
from pathlib import Path

import typer
from rich import print as rprint
from rich.markup import escape
from rich.table import Table

from voxkitchen.cli.hints import local_requirements_report, recommend_docker_tag
from voxkitchen.operators.quality.quality_score_filter import failed_conditions
from voxkitchen.pipeline.checkpoint import (
    load_run_snapshot,
    stage_dir_name,
    stage_fingerprints,
)
from voxkitchen.pipeline.loader import PipelineLoadError, load_pipeline_spec
from voxkitchen.pipeline.runner import StageFailedError, run_pipeline
from voxkitchen.pipeline.spec import PipelineSpec
from voxkitchen.schema.cutset import CutSet


def _print_dry_run(
    spec: PipelineSpec, *, pipeline_path: Path | None = None, preflight: bool = True
) -> bool:
    """Validate the pipeline and print a stage summary. Returns True if valid."""
    from voxkitchen.cli.hints import format_recommended_image_hint
    from voxkitchen.cli.validate import find_arg_errors
    from voxkitchen.runtime.schemas import load_op_schemas

    rprint(f"\n[bold]{spec.name}[/bold]  (dry-run)")
    rprint(f"  work_dir: {spec.work_dir}")
    rprint(f"  gc_mode:  {spec.gc_mode}")
    rprint(f"  gpus: {spec.num_gpus} (requested)  cpu_workers: {spec.num_cpu_workers or 'auto'}")
    rprint(f"  ingest:   source={spec.ingest.source}", end="")
    if spec.ingest.recipe:
        rprint(f"  recipe={spec.ingest.recipe}", end="")
    rprint()

    for warning in _dry_run_warnings(spec):
        rprint(f"  [yellow]warning:[/yellow] {warning}")

    schemas = load_op_schemas()
    errors, validation_results = find_arg_errors(spec)
    schema_checked: list[str] = []
    t = Table(title="Stages")
    t.add_column("#", justify="right")
    t.add_column("Name")
    t.add_column("Operator")
    t.add_column("Device")
    t.add_column("Args")
    has_gpu_pref = False
    for i, (stage, result) in enumerate(zip(spec.stages, validation_results, strict=True)):
        if result.validator == "schema" and result.device != "?":
            schema_checked.append(stage.op)
        if result.device == "gpu":
            has_gpu_pref = True
        args_str = ", ".join(f"{k}={v}" for k, v in stage.args.items()) if stage.args else "-"
        t.add_row(str(i), stage.name, stage.op, result.device, args_str)
    rprint(t)

    if has_gpu_pref:
        rprint(
            "[dim]Device shows the preferred executor. gpu stages run on GPU "
            "when one is available and fall back to CPU otherwise.[/dim]"
        )

    if schema_checked:
        checked = ", ".join(sorted(set(schema_checked)))
        rprint(f"[dim]Checked via op_schemas.json: {checked}[/dim]")

    tag = recommend_docker_tag([r.required_extras for r in validation_results])
    pipeline_hint = str(pipeline_path) if pipeline_path is not None else "<yaml>"
    rprint(f"[dim]{format_recommended_image_hint(tag, pipeline_hint)}[/dim]")

    if preflight:
        from typing import cast

        from voxkitchen.pipeline.preflight import make_contract_lookup, preflight_spec

        pf = preflight_spec(
            spec, contract_lookup=make_contract_lookup(cast("dict[str, object] | None", schemas))
        )
        for w in pf.warnings:
            rprint(f"  [yellow]warning:[/yellow] {w}")
        for e in pf.errors:
            errors.append(e)

    if errors:
        for err in errors:
            rprint(f"  [red]error:[/red] {escape(err)}")
        rprint(
            "[dim]Tip: run `vkit validate <yaml>` for schema-only checks, "
            "or `vkit docker doctor` to inspect the Docker image.[/dim]"
        )
        rprint(f"\n[red]validation failed ({len(errors)} error(s))[/red]")
        return False
    rprint("[green]validation passed[/green]")
    return True


def _dry_run_warnings(spec: PipelineSpec) -> list[str]:
    """Non-blocking checks that catch common first-run mistakes."""
    args = spec.ingest.args
    warnings: list[str] = []

    if spec.ingest.source == "dir":
        root = args.get("root")
        if isinstance(root, str):
            root_path = Path(root)
            if not root_path.is_dir():
                warnings.append(
                    f"ingest root {root!r} was not found from this shell; "
                    "create it, edit pipeline.yaml, or run with Docker mounts."
                )
            elif not _contains_audio_files(root_path, recursive=bool(args.get("recursive", True))):
                warnings.append(
                    f"ingest root {root!r} contains no supported audio files; "
                    "put audio under data/ or update ingest.args.root."
                )
    elif spec.ingest.source == "manifest":
        path = args.get("path")
        if isinstance(path, str) and not Path(path).is_file():
            warnings.append(
                f"manifest {path!r} was not found from this shell; "
                "the real run will fail unless that path exists in the runtime env."
            )
    elif spec.ingest.source == "recipe":
        root = args.get("root")
        if isinstance(root, str) and not Path(root).exists():
            warnings.append(
                f"recipe root {root!r} was not found from this shell; "
                "download the dataset first or adjust ingest.args.root."
            )

    return warnings


def _contains_audio_files(root: Path, *, recursive: bool) -> bool:
    """Return quickly after finding the first supported audio file."""
    from voxkitchen.utils.audio import AUDIO_EXTENSIONS

    paths = root.rglob("*") if recursive else root.iterdir()
    return any(p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS for p in paths)


_RUN_ID_SENTINEL = "run-VKIT-RUN-ID"


def find_latest_run_id(pipeline: Path) -> str | None:
    """Return the run id of this pipeline's most recent run, or None.

    Only meaningful when ``work_dir`` contains ``${run_id}``. With a fixed
    ``work_dir`` every run already shares one directory, and None is returned.

    Other pipelines may write to the same place, so a run only counts if it has
    this pipeline's name, ingest and first stage. Without those there would be
    nothing to reuse, only another pipeline's results to overwrite.
    """
    spec = load_pipeline_spec(pipeline, run_id=_RUN_ID_SENTINEL)
    template = spec.work_dir
    if _RUN_ID_SENTINEL not in template:
        return None
    pattern = re.compile(re.escape(template).replace(re.escape(_RUN_ID_SENTINEL), "(run-[^/]+)"))
    run_ids = [
        match.group(1)
        for path in glob.glob(glob.escape(template).replace(_RUN_ID_SENTINEL, "run-*"))
        if (match := pattern.fullmatch(path)) and _is_run_of(spec, Path(path))
    ]
    return max(run_ids, default=None)  # ids start with a timestamp


def _is_run_of(spec: PipelineSpec, work_dir: Path) -> bool:
    previous = load_run_snapshot(work_dir)
    return (
        previous is not None
        and previous.name == spec.name
        and stage_fingerprints(previous)[0] == stage_fingerprints(spec)[0]
    )


def run_command(
    pipeline: Path,
    num_gpus: int | None = None,
    num_workers: int | None = None,
    work_dir: str | None = None,
    resume_from: str | None = None,
    stop_at: str | None = None,
    dry_run: bool = False,
    keep_intermediates: bool = False,
    no_preflight: bool = False,
    resume: bool = False,
) -> None:
    """Execute a pipeline."""
    import logging

    logging.basicConfig(
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
    )

    try:
        run_id = None
        if (resume or resume_from is not None) and work_dir is None:
            run_id = find_latest_run_id(pipeline)
        spec = load_pipeline_spec(pipeline, run_id=run_id)
        if resume and run_id is None and spec.run_id and spec.run_id in spec.work_dir:
            rprint("[yellow]no earlier run of this pipeline found, starting a new one[/yellow]")
    except PipelineLoadError as exc:
        rprint(f"[red]error loading pipeline:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    # CLI flag overrides
    if num_gpus is not None:
        spec = spec.model_copy(update={"num_gpus": num_gpus})
    if num_workers is not None:
        spec = spec.model_copy(update={"num_cpu_workers": num_workers})
    if work_dir is not None:
        spec = spec.model_copy(update={"work_dir": work_dir})

    if dry_run:
        valid = _print_dry_run(spec, pipeline_path=pipeline, preflight=not no_preflight)
        raise typer.Exit(code=0 if valid else 1)

    # Fail fast on broken stage chains BEFORE spinning up models / the executor.
    if not no_preflight:
        op_names = [s.op for s in spec.stages]
        missing = local_requirements_report(op_names, str(pipeline), _docker_tag_for(spec))
        if missing:
            rprint(f"[red]error:[/red] {escape(missing)}")
            raise typer.Exit(code=1)

        from typing import cast

        from voxkitchen.pipeline.preflight import make_contract_lookup, preflight_spec
        from voxkitchen.runtime.schemas import load_op_schemas

        schemas = cast("dict[str, object] | None", load_op_schemas())
        pf = preflight_spec(spec, contract_lookup=make_contract_lookup(schemas))
        for warning in pf.warnings:
            rprint(f"[yellow]warning:[/yellow] {warning}")
        if pf.errors:
            for err in pf.errors:
                rprint(f"[red]error:[/red] {err}")
            rprint(
                "[dim]Pre-flight found broken stage chains; fix them or pass "
                "--no-preflight to run anyway.[/dim]"
            )
            raise typer.Exit(code=1)

    from voxkitchen.cli.validate import find_arg_errors

    if arg_errors := find_arg_errors(spec)[0]:
        for err in arg_errors:
            rprint(f"[red]error:[/red] {escape(err)}")
        raise typer.Exit(code=1)

    # As with Ctrl-C, so that no worker goes on alone after `kill`, `timeout` or SLURM.
    signal.signal(signal.SIGTERM, lambda _signal, _frame: sys.exit(143))
    try:
        run_pipeline(
            spec,
            stop_at=stop_at,
            resume_from=resume_from,
            keep_intermediates=keep_intermediates,
        )
    except StageFailedError as exc:
        # Exit code 1 = runtime failure (file missing, model error, bad data).
        # Code 2 across the rest of the CLI is reserved for "invocation is
        # malformed" (unknown flag, missing docker, unknown category).
        if exc.stage_name == "ingest":  # nothing has run yet
            rprint(f"[red]ingest failed:[/red] {escape(str(exc.cause))}")
            raise typer.Exit(code=1) from exc
        rprint(f"[red]stage failed:[/red] {escape(str(exc))}")
        _print_resume_hint(spec, resume_from)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        rprint("[yellow]interrupted[/yellow]")
        _print_resume_hint(spec, resume_from)
        raise typer.Exit(code=130) from None

    _print_completion(spec, stop_at=stop_at)


def _docker_tag_for(spec: PipelineSpec) -> str:
    """Smallest published image that contains every operator of ``spec``."""
    from voxkitchen.operators.registry import UnknownOperatorError, get_operator

    extras: list[list[str]] = []
    for stage in spec.stages:
        try:
            extras.append(list(get_operator(stage.op).required_extras))
        except UnknownOperatorError:
            return "latest"
    return recommend_docker_tag(extras)


def _print_resume_hint(spec: PipelineSpec, resume_from: str | None) -> None:
    rprint(f"  finished work is kept in {spec.work_dir}")
    changes = []
    if resume_from is not None:
        changes.append("without --resume-from")
    if spec.run_id and spec.run_id in spec.work_dir:
        changes.append("with --resume")
    how = f" {' and '.join(changes)}" if changes else ""
    rprint(f"  run the same command again{how} to continue from there")


def _read_stage_stats(stage_dir: Path) -> dict[str, object] | None:
    """Read cuts_in/cuts_out from a stage's _stats.json. Returns None on missing/unreadable.

    Values may be int (counts) or float (timings, e.g. wall_time_seconds,
    throughput_cuts_per_sec).  Callers should use .get() with a typed default.
    """
    stats_path = stage_dir / "_stats.json"
    if not stats_path.exists():
        return None
    try:
        from typing import cast

        return cast("dict[str, object]", json.loads(stats_path.read_text()))
    except (OSError, json.JSONDecodeError):
        return None


def _print_completion(spec: PipelineSpec, *, stop_at: str | None) -> None:
    """Print the useful next paths after a successful run."""
    work_dir = Path(spec.work_dir)
    stage_names = [s.name for s in spec.stages]
    final_stage = stop_at or stage_names[-1]
    final_idx = stage_names.index(final_stage)
    final_stage_dir = work_dir / stage_dir_name(final_idx, final_stage)
    final_manifest = final_stage_dir / "cuts.jsonl.gz"
    report = work_dir / "report.html"

    # Say it before the green banner: "complete" with no data is misleading.
    if explanation := _explain_empty_result(spec, work_dir, stage_names[: final_idx + 1]):
        rprint(f"[yellow]⚠ warning:[/yellow] {escape(explanation)}")

    if stop_at:
        rprint(f"[green]stopped after stage[/green] {stop_at}")
    else:
        rprint("[green]pipeline complete[/green]")

    rprint(f"  work_dir: {work_dir}")
    if final_manifest.exists():
        rprint(f"  final cuts: {final_manifest}")
    if report.exists():
        rprint(f"  report: {report}")
    hf_output = _pack_huggingface_output_dir(spec, max_stage_idx=final_idx)
    if hf_output is not None:
        rprint(f"  HuggingFace dataset: {hf_output}")

    rprint("\n[bold]Next steps[/bold]")
    rprint(f"  vkit inspect run {work_dir}")
    if final_manifest.exists():
        rprint(f"  vkit inspect cuts {final_manifest}")
    if hf_output is not None:
        rprint(
            "  load HF audio arrays with `torchcodec` installed, or use "
            "`datasets.Audio(decode=False)` for metadata/bytes-only reads"
        )


def _explain_empty_result(spec: PipelineSpec, work_dir: Path, stage_names: list[str]) -> str | None:
    """Say which stage removed the last cuts and why, or None if cuts are left."""
    for idx, name in enumerate(stage_names):
        stage_dir = work_dir / stage_dir_name(idx, name)
        stats = _read_stage_stats(stage_dir)
        if stats is None:
            return None
        n_in, n_out = stats.get("cuts_in", 0), stats.get("cuts_out", 0)
        if n_in == 0 and idx == 0:
            return "no input: the ingest found no recordings"
        if n_in and n_out == 0:
            break
    else:
        return None

    stage = spec.stages[idx]
    message = f"stage {name!r} ({stage.op}) dropped all {n_in} cuts."
    if (stage_dir / "_errors.jsonl").exists():
        return f"{message} See `vkit inspect errors {work_dir}`."
    if stage.op == "quality_score_filter" and idx > 0:
        before = work_dir / stage_dir_name(idx - 1, stage_names[idx - 1]) / "cuts.jsonl.gz"
        failed = Counter(
            condition
            for cut in CutSet.from_jsonl_gz(before, lazy=True)
            for condition in failed_conditions(stage.args["conditions"], cut)
        )
        counts = ", ".join(f"`{cond}` ({n})" for cond, n in failed.most_common())
        return f"{message} Conditions they failed: {counts}."
    return message


def _pack_huggingface_output_dir(spec: PipelineSpec, *, max_stage_idx: int) -> Path | None:
    """Return the output directory for the last completed pack_huggingface stage."""
    output_dir: Path | None = None
    for idx, stage in enumerate(spec.stages[: max_stage_idx + 1]):
        if stage.op != "pack_huggingface":
            continue
        configured = stage.args.get("output_dir")
        if isinstance(configured, str) and configured.strip():
            output_dir = Path(configured)
        else:
            output_dir = Path(spec.work_dir) / stage_dir_name(idx, stage.name) / "hf_output"
    return output_dir
