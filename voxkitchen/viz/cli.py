"""Rich terminal rendering for vkit inspect subcommands.

Each ``render_*`` helper prints to the console and returns ``True`` on
success or ``False`` when the requested input is missing/unreadable. The
CLI entry points in :mod:`voxkitchen.cli.inspect` translate ``False`` into
``typer.Exit(code=1)`` so scripts that pipe ``vkit inspect …`` get a
correct non-zero exit on failure.
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from voxkitchen.pipeline.checkpoint import existing_stage_dirs
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.io import IncompatibleSchemaError
from voxkitchen.viz.stats import compute_cutset_stats

console = Console()


def _find_run(path: Path) -> Path | None:
    """Return the run directory to show, or None after printing an error.

    Pipelines usually write to ``work/<name>-<run id>``. For ``work`` itself this
    is the latest run in it.
    """
    if not path.is_dir():
        console.print(f"[red]error:[/red] work_dir does not exist: {path}")
        return None
    if existing_stage_dirs(path):
        return path
    runs = [
        snapshot for snapshot in path.glob("*/run.yaml") if existing_stage_dirs(snapshot.parent)
    ]
    if not runs:
        console.print(f"[red]error:[/red] no pipeline run in {path}")
        return None
    latest = max(runs, key=lambda snapshot: snapshot.stat().st_mtime).parent
    console.print(f"[dim]latest run: {latest}[/dim]")
    return latest


def render_cuts_stats(manifest_path: Path) -> bool:
    """Print CutSet statistics. Returns False on missing or unreadable manifest."""
    # Use is_file() rather than exists() to fail fast on three user mistakes
    # that all need different hints — and that the old exists() check
    # silently let through to from_jsonl_gz(), which then crashed with a
    # traceback because Path("") == Path(".") and a directory isn't a valid
    # gzip stream.
    if not manifest_path.is_file():
        if not str(manifest_path).strip() or str(manifest_path) == ".":
            console.print("[red]error:[/red] no manifest path provided.")
        elif manifest_path.is_dir():
            console.print(
                f"[red]error:[/red] expected a CutSet manifest file but "
                f"{manifest_path} is a directory."
            )
        else:
            console.print(f"[red]error:[/red] manifest does not exist: {manifest_path}")
        console.print(
            "[dim]hint: pass a path like work/<stage>/cuts.jsonl.gz "
            "(see `vkit inspect run <work_dir>` for stage names).[/dim]"
        )
        return False
    try:
        cuts = CutSet.from_jsonl_gz(manifest_path)
    except IncompatibleSchemaError as exc:
        # Empty file, missing header, or version mismatch — all surface as
        # the same actionable hint: the file is not a valid VoxKitchen manifest.
        console.print(f"[red]error:[/red] not a valid CutSet manifest ({exc})")
        return False
    stats = compute_cutset_stats(cuts)

    console.print(f"\n[bold]CutSet: {manifest_path.name}[/bold]")
    console.print(f"  Cuts: {stats['count']}")
    console.print(f"  Total duration: {stats['total_duration_s']:.1f}s")

    if stats["duration_stats"]:
        t = Table(title="Duration (seconds)")
        for col in ["min", "mean", "p50", "p95", "max"]:
            t.add_column(col, justify="right")
        ds = stats["duration_stats"]
        t.add_row(*[f"{ds[c]:.3f}" for c in ["min", "mean", "p50", "p95", "max"]])
        console.print(t)

    if stats["languages"]:
        console.print(f"  Languages: {stats['languages']}")
    if stats["speaker_count"]:
        console.print(f"  Speakers: {stats['speaker_count']}")
    if stats["metrics_summary"]:
        mt = Table(title="Metrics")
        mt.add_column("metric")
        for col in ["min", "mean", "p50", "p95", "max"]:
            mt.add_column(col, justify="right")
        for k, v in stats["metrics_summary"].items():
            mt.add_row(k, *[f"{v.get(c, 0):.3f}" for c in ["min", "mean", "p50", "p95", "max"]])
        console.print(mt)
    return True


def render_run_summary(work_dir: Path) -> bool:
    """Print pipeline run summary. Returns False if work_dir is missing."""
    run_dir = _find_run(work_dir)
    if run_dir is None:
        return False
    stage_dirs = existing_stage_dirs(run_dir)
    console.print(f"\n[bold]Pipeline run: {run_dir.name}[/bold]")
    for sd in stage_dirs:
        success = (sd / "_SUCCESS").exists()
        manifest = sd / "cuts.jsonl.gz"
        if manifest.exists() and manifest.stat().st_size > 0:
            try:
                count: int | str = len(CutSet.from_jsonl_gz(manifest))
            except Exception:
                count = "?"
        else:
            count = "?"
        status = "[green]OK[/green]" if success else "[red]INCOMPLETE[/red]"

        # Read timing stats if available
        stats_path = sd / "_stats.json"
        timing = ""
        if stats_path.exists():
            try:
                stats = json.loads(stats_path.read_text())
                wall = stats.get("wall_time_seconds", 0)
                throughput = stats.get("throughput_cuts_per_sec", 0)
                timing = f"  {wall:.1f}s, {throughput:.0f} cuts/s"
            except Exception:
                pass

        console.print(f"  {sd.name}: {status} ({count} cuts){timing}")
    return True


def render_trace(cut_id: str, work_dir: Path) -> bool:
    """Walk the provenance chain for *cut_id*. Returns False if input missing."""
    run_dir = _find_run(work_dir)
    if run_dir is None:
        return False

    # One lookup per stage: a cut keeps its id through stages that only annotate it.
    stage_dirs = existing_stage_dirs(run_dir)
    by_stage: list[tuple[str, dict[str, Cut]]] = []
    for sd in stage_dirs:
        manifest = sd / "cuts.jsonl.gz"
        if manifest.exists():
            try:
                by_stage.append((sd.name, {c.id: c for c in CutSet.from_jsonl_gz(manifest)}))
            except Exception:
                continue

    def _find(wanted: str, before: int) -> tuple[int, Cut] | None:
        """Latest stage below ``before`` that contains ``wanted``."""
        for i in range(before - 1, -1, -1):
            if wanted in by_stage[i][1]:
                return i, by_stage[i][1][wanted]
        return None

    if _find(cut_id, len(by_stage)) is None:
        console.print(f"[red]error:[/red] cut {cut_id!r} not found in any stage")
        return False

    # Walk the chain
    console.print(f"\n[bold]Provenance trace for {cut_id}[/bold]\n")
    current_id: str | None = cut_id
    search_before = len(by_stage)
    depth = 0
    while current_id and (found := _find(current_id, search_before)) is not None:
        stage_idx, cut = found
        stage_name = by_stage[stage_idx][0]
        indent = "  " * depth
        if depth > 0:
            console.print(f"{indent}↑")
        console.print(f"{indent}[bold]{cut.id}[/bold]  (stage: {stage_name})")
        console.print(f"{indent}  duration: {cut.duration:.3f}s  start: {cut.start:.3f}s")
        if cut.provenance:
            p = cut.provenance
            console.print(f"{indent}  generated_by: {p.generated_by}")
            console.print(f"{indent}  created_at:   {p.created_at}")
            current_id = p.source_cut_id
            # The parent predates the stage that generated this cut.
            generated_at = next(
                (i for i, (n, _) in enumerate(by_stage) if n[3:] == p.stage_name), stage_idx
            )
            search_before = min(stage_idx, generated_at)
        else:
            current_id = None
        depth += 1
        if depth > 50:
            console.print(f"{indent}  [yellow]... (chain truncated at 50)[/yellow]")
            current_id = None
            break

    if current_id:
        indent = "  " * depth
        console.print(f"{indent}↑")
        console.print(f"{indent}[dim]{current_id}[/dim]  (source — not in pipeline stages)")
    return True


def render_errors(work_dir: Path) -> bool:
    """Print _errors.jsonl from each stage. Returns False if work_dir missing."""
    run_dir = _find_run(work_dir)
    if run_dir is None:
        return False
    stage_dirs = existing_stage_dirs(run_dir)
    found = False
    for sd in stage_dirs:
        err_file = sd / "_errors.jsonl"
        if err_file.exists():
            found = True
            console.print(f"\n[bold red]{sd.name} errors:[/bold red]")
            for line in err_file.read_text().strip().split("\n"):
                if line.strip():
                    err = json.loads(line)
                    console.print(f"  cut={err.get('cut_id', '?')} error={err.get('error', '?')}")
    if not found:
        console.print("[green]No errors found.[/green]")
    return True
