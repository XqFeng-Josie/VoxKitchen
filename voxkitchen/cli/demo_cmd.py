"""Implementation of `vkit demo`: a complete pipeline run on the base install."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import numpy as np
import typer
from rich import print as rprint

_NOISY_SECONDS = 20
_NOISY_SNR_DB = 0.0


def prepare_demo(target: Path) -> None:
    """Create the demo project in ``target``: two recordings and a pipeline."""
    from voxkitchen.quickstart import PIPELINE_PATH, demo_audio_path

    data_dir = target / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(demo_audio_path(), data_dir / "clean.opus")
    _write_noisy_copy(data_dir / "clean.opus", data_dir / "noisy.wav")
    shutil.copyfile(PIPELINE_PATH, target / "pipeline.yaml")


def _write_noisy_copy(source: Path, target: Path) -> None:
    """Bury the start of ``source`` in white noise, so the filter has work to do."""
    import soundfile as sf

    audio, sr = sf.read(source, dtype="float32", frames=_NOISY_SECONDS * sf.info(source).samplerate)
    if audio.ndim == 2:
        audio = audio[:, 0]
    noise_rms = np.sqrt(np.mean(audio**2) / 10 ** (_NOISY_SNR_DB / 10))
    noise = np.random.default_rng(0).normal(0.0, noise_rms, len(audio))
    sf.write(target, np.clip(audio + noise, -1.0, 1.0), sr, subtype="PCM_16")


def demo_command(target: Path) -> None:
    from voxkitchen.pipeline.checkpoint import existing_stage_dirs
    from voxkitchen.pipeline.loader import load_pipeline_spec
    from voxkitchen.pipeline.runner import StageFailedError, run_pipeline
    from voxkitchen.schema.cutset import CutSet

    if (target / "pipeline.yaml").exists():
        rprint(f"[dim]reusing the demo project in {target}[/dim]")
    elif target.exists() and any(target.iterdir()):
        rprint(f"[red]error:[/red] {target} is not empty; pass another directory")
        raise typer.Exit(code=1)
    else:
        prepare_demo(target)

    logging.basicConfig(format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    cwd = Path.cwd()
    os.chdir(target)  # paths in pipeline.yaml are relative to the project
    try:
        spec = load_pipeline_spec(Path("pipeline.yaml"))
        run_pipeline(spec)
        work_dir = Path(spec.work_dir)
        final_dir = existing_stage_dirs(work_dir)[-1]
        n_kept = len(CutSet.from_jsonl_gz(final_dir / "cuts.jsonl.gz"))
    except StageFailedError as exc:
        rprint(f"[red]stage failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        os.chdir(cwd)

    rprint(f"\n[green]done[/green]: {n_kept} clean segments")
    rprint(f"  report    {target / work_dir / 'report.html'}   [dim](open it in a browser)[/dim]")
    rprint(f"  manifest  {target / work_dir / final_dir.name / 'manifest.jsonl'}")
    rprint(f"  pipeline  {target / 'pipeline.yaml'}")
    rprint("\n[bold]Next[/bold]: put your own recordings in the data folder and run")
    rprint(f"  cd {target} && vkit run pipeline.yaml --resume-from resample")
