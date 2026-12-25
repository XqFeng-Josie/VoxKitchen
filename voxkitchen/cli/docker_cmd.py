"""``vkit docker`` — run VoxKitchen inside a published Docker image.

Wraps VoxKitchen container entrypoints so users don't have to remember the
exact ``docker run`` flags the image expects (non-root ``--user``, `./work`
and `./data` bind mounts, ``--env-file .env`` for ``HF_TOKEN``, GPU
autodetection).

Commands:
  vkit docker run <pipeline>    Execute a pipeline inside the image.
  vkit docker download <recipe> Download a dataset recipe inside the image.
  vkit docker doctor            Run per-env health report inside the image.
  vkit docker build [target]    Build a local image (wraps `docker build`).
  vkit docker pull              Pull an image tag from the registry.
  vkit docker shell             Drop into an interactive bash in the image.

All subcommands accept ``--tag`` (default ``latest``) to pick an image tag,
or ``--image`` to override the full image name.

Design notes:

- We shell out to the ``docker`` CLI via :mod:`subprocess`. We don't
  pull in the Python docker SDK — subprocess is zero extra deps and
  docker CLI errors are already user-friendly.
- The pipeline argument to ``vkit docker run`` is auto-mounted when it
  refers to a host file: we bind the file at its absolute path inside
  the container so ``vkit run`` sees the same path. Paths that don't
  exist on host are passed through unchanged — they're presumed to be
  baked-in resources like ``examples/pipelines/demo-no-asr.yaml``.
- ``--user $(id -u):$(id -g)`` + ``-e HOME=/tmp`` are default so output
  files under ``./work`` are owned by the host user, not root.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NoReturn

import typer
from rich import print as rprint

DEFAULT_IMAGE = "ghcr.io/xqfeng-josie/voxkitchen"
DEFAULT_TAG = "latest"
DEFAULT_DOWNLOAD_TAG = "slim"
DOCKER_WORK_DIR_ENV = "VKIT_DOCKER_WORK_DIR"
DOCKER_WORK_DIR_DEFAULT = ".docker"
# The slim target is CPU-only and does not need the CUDA base image.
SLIM_BASE_IMAGE = "python:3.11-slim-bookworm"


docker_app = typer.Typer(
    name="docker",
    help="Run VoxKitchen inside a Docker image (see vkit docker --help).",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _require_docker() -> None:
    """Abort with a clear message if ``docker`` is not on PATH."""
    if shutil.which("docker") is None:
        rprint(
            "[red]error:[/red] `docker` not found on PATH. Install Docker "
            "(https://docs.docker.com/get-docker/) to run VoxKitchen pipelines."
        )
        raise typer.Exit(code=2)


def _resolve_image(tag: str, image: str | None) -> str:
    """Combine --tag and --image into one final image reference.

    ``--image`` always wins; otherwise ``{DEFAULT_IMAGE}:{tag}``.
    """
    if image:
        return image
    return f"{DEFAULT_IMAGE}:{tag}"


def _gpu_flags(mode: Literal["auto", "all", "none"]) -> list[str]:
    """Return ``--gpus`` flags. ``auto`` attaches all GPUs iff nvidia-smi
    is on PATH; ``all`` always attaches; ``none`` never.
    """
    if mode == "none":
        return []
    if mode == "all":
        return ["--gpus", "all"]
    # auto
    if shutil.which("nvidia-smi"):
        return ["--gpus", "all"]
    return []


def _env_file_flag(env_file: Path | None) -> list[str]:
    """If the given env file (or ./.env by default) exists, use it."""
    path = env_file if env_file is not None else Path(".env")
    if path.is_file():
        return ["--env-file", str(path)]
    return []


def _common_run_flags(
    *, mount_work: bool = True, mount_data: bool = True, ensure_data: bool = False
) -> list[str]:
    """Flags every ``docker run`` call gets: rm, user, home, default mounts.

    Creates ``./work`` and, when requested, ``./data`` on the host before
    mounting so Docker doesn't pre-create them as root.
    """
    cwd = Path.cwd()
    data_dir = cwd / "data"
    if ensure_data:
        data_dir.mkdir(parents=True, exist_ok=True)

    flags = [
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
    ]
    if mount_work:
        work_dir = cwd / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / ".numba-cache").mkdir(parents=True, exist_ok=True)
        flags += [
            "-e",
            "NUMBA_CACHE_DIR=/app/work/.numba-cache",
            "-v",
            f"{work_dir}:/app/work",
        ]
    if mount_data and data_dir.is_dir():
        flags += [
            "-v",
            f"{data_dir}:/app/data",
            "-v",
            f"{data_dir}:/data",
        ]
    return flags


def _output_mount_flags() -> list[str]:
    """Mount ``./output`` for pipeline exports created outside ``work_dir``."""
    output_dir = Path.cwd() / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return ["-v", f"{output_dir}:/app/output"]


def _host_paths_flag() -> list[str]:
    """Tell operators where the writable mounts are on the host.

    ``pack_finetune`` writes absolute paths, which are read outside the container.
    """
    paths = {f"/app/{name}": str(Path.cwd() / name) for name in ("work", "output")}
    return ["-e", f"VKIT_HOST_PATHS={json.dumps(paths)}"]


def _pipeline_mount(pipeline_arg: str) -> tuple[list[str], str]:
    """If ``pipeline_arg`` refers to a host file, bind-mount it at its
    absolute path inside the container. Return (extra_mount_flags,
    pipeline_path_to_pass_to_container).

    If the host file doesn't exist, pass the argument through unchanged —
    the image may have it baked in (``examples/pipelines/demo-no-asr.yaml``
    etc.), in which case the container will resolve it against its
    ``WORKDIR`` = ``/app``.
    """
    p = Path(pipeline_arg)
    if not p.is_file():
        return ([], pipeline_arg)
    abs_p = p.resolve()
    # Mount at same absolute path so `vkit run <abs>` inside the container
    # sees the same file the user referenced on the host.
    return (["-v", f"{abs_p}:{abs_p}:ro"], str(abs_p))


def _extra_mounts(paths: Sequence[Path | str]) -> list[str]:
    """Expand ``--mount`` flags into ``-v HOST:CONTAINER:ro`` pairs.

    Two accepted forms:
    - Plain path (``Path`` or simple string) → mounted at the same absolute
      host path inside the container (host:host mirror). Useful when
      in-container code references files by host absolute path.
    - String of the form ``HOST:CONTAINER`` (container side must be an
      absolute path, i.e. start with ``/``) → mounted at the explicit
      container path. Use when in-container code expects a stable path
      independent of the user's host layout.

    Both forms are mounted read-only.
    """
    out: list[str] = []
    for raw in paths:
        s = str(raw)
        # Detect explicit HOST:CONTAINER form: contains ':' and the part
        # AFTER the first ':' is an absolute path. A bare absolute host path
        # like ``/foo/bar`` has no second-half-starting-with-/, so it falls
        # through to host:host mirror.
        if ":" in s:
            host_str, container_str = s.split(":", 1)
            if host_str and container_str.startswith("/"):
                host_p = Path(host_str).resolve()
                out += ["-v", f"{host_p}:{container_str}:ro"]
                continue
        host_p = Path(s).resolve()
        out += ["-v", f"{host_p}:{host_p}:ro"]
    return out


def _docker_work_dir() -> Path:
    """Return the host directory used for Docker client/build scratch data."""
    raw = os.environ.get(DOCKER_WORK_DIR_ENV, DOCKER_WORK_DIR_DEFAULT)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _docker_build_env() -> dict[str, str]:
    """Environment for local image builds.

    These variables move Docker CLI temp files and Buildx metadata into a
    project-local workspace. Docker image layers are still stored by the Docker
    daemon's ``data-root`` (often ``/var/lib/docker``).

    ``DOCKER_CONFIG`` is deliberately left alone: it holds registry logins, which
    must not live inside a directory that is also the build context.
    """
    env = os.environ.copy()
    work_dir = _docker_work_dir()
    defaults = {
        "TMPDIR": work_dir / "tmp",
        "BUILDX_CONFIG": work_dir / "buildx",
        "XDG_CACHE_HOME": work_dir / "cache",
    }
    for key, path in defaults.items():
        if not env.get(key):
            path.mkdir(parents=True, exist_ok=True)
            env[key] = str(path)
    return env


def _run_and_exit(cmd: list[str], *, env: dict[str, str] | None = None) -> NoReturn:
    """Run ``cmd`` and propagate its exit code. stdout/stderr inherited."""
    rc = subprocess.run(cmd, env=env, check=False).returncode
    raise typer.Exit(code=rc)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


@docker_app.command("run")
def run_cmd(
    pipeline: str = typer.Argument(..., help="Pipeline YAML path (host or image-relative)."),
    tag: str = typer.Option(DEFAULT_TAG, "--tag", help="Image tag."),
    image: str | None = typer.Option(None, "--image", help="Full image name override."),
    gpus: str = typer.Option("auto", "--gpus", help="GPU mode: auto | all | none."),
    env_file: Path | None = typer.Option(
        None, "--env-file", help="Docker --env-file path. Default: ./.env if it exists."
    ),
    mount: list[str] = typer.Option(
        [],
        "--mount",
        "-m",
        help=(
            "Extra bind mount (repeatable). Two forms: a host path (mounted "
            "at the same absolute path inside the container) or HOST:CONTAINER "
            "(mounted at the explicit container path). Always read-only."
        ),
    ),
    num_gpus: int | None = typer.Option(None, "--num-gpus", help="Override pipeline GPU count."),
    num_workers: int | None = typer.Option(
        None, "--num-workers", help="Override pipeline CPU worker count."
    ),
    work_dir: str | None = typer.Option(None, "--work-dir", help="Override pipeline work_dir."),
    resume: bool = typer.Option(
        False, "--resume", help="Continue this pipeline's most recent run instead of a new one."
    ),
    resume_from: str | None = typer.Option(
        None,
        "--resume-from",
        help="Re-run this stage and everything after it, in the most recent run.",
    ),
    stop_at: str | None = typer.Option(None, "--stop-at", help="Stop after this stage."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate only, do not execute."),
    no_preflight: bool = typer.Option(
        False,
        "--no-preflight",
        help="Skip host-side image-fit and field-contract pre-flight checks.",
    ),
    keep_intermediates: bool = typer.Option(
        False, "--keep-intermediates", help="Keep derived audio from every stage."
    ),
) -> None:
    """Run a pipeline inside the container."""
    _require_docker()
    if gpus not in {"auto", "all", "none"}:
        rprint(f"[red]error:[/red] --gpus must be auto|all|none, got {gpus!r}")
        raise typer.Exit(code=2)

    if not no_preflight and Path(pipeline).exists():
        from voxkitchen.pipeline.image_preflight import check_image_preflight
        from voxkitchen.pipeline.loader import PipelineLoadError, load_pipeline_spec

        # Load the spec on the host to check op-vs-image fit before launch.
        try:
            _spec = load_pipeline_spec(Path(pipeline))
        except PipelineLoadError as _load_err:
            # Host-side parse failed but the file exists — note it and let the
            # container's own validation be the authority.
            rprint(f"[dim]host-side image check skipped: {_load_err}[/dim]")
        else:
            _img_result = check_image_preflight(_spec, tag, image_name=image)
            for note in _img_result.notes:
                rprint(f"[dim]{note}[/dim]")
            for warning in _img_result.warnings:
                rprint(f"[yellow]warning:[/yellow] {warning}")
            for err in _img_result.errors:
                rprint(f"[red]error:[/red] {err}")
            if _img_result.errors:
                rprint(
                    "[dim]Aborting before container launch. Fix --tag, rebuild "
                    "the image, or pass --no-preflight to bypass.[/dim]"
                )
                raise typer.Exit(code=1)

    mount_flags, container_path = _pipeline_mount(pipeline)
    run_args = _run_command_args(
        num_gpus=num_gpus,
        num_workers=num_workers,
        work_dir=work_dir,
        resume=resume,
        resume_from=resume_from,
        stop_at=stop_at,
        dry_run=dry_run,
        no_preflight=no_preflight,
        keep_intermediates=keep_intermediates,
    )
    cmd = [
        "docker",
        "run",
        *_common_run_flags(),
        *_output_mount_flags(),
        *_host_paths_flag(),
        *_gpu_flags(gpus),  # type: ignore[arg-type]
        *_env_file_flag(env_file),
        *mount_flags,
        *_extra_mounts(mount),
        _resolve_image(tag, image),
        "run",
        container_path,
        *run_args,
    ]
    _run_and_exit(cmd)


def _run_command_args(
    *,
    num_gpus: int | None,
    num_workers: int | None,
    work_dir: str | None,
    resume: bool,
    resume_from: str | None,
    stop_at: str | None,
    dry_run: bool,
    no_preflight: bool,
    keep_intermediates: bool,
) -> list[str]:
    """Build arguments forwarded to ``vkit run`` inside the container."""
    args: list[str] = []
    if num_gpus is not None:
        args += ["--num-gpus", str(num_gpus)]
    if num_workers is not None:
        args += ["--num-workers", str(num_workers)]
    if work_dir is not None:
        args += ["--work-dir", work_dir]
    if resume:
        args.append("--resume")
    if resume_from is not None:
        args += ["--resume-from", resume_from]
    if stop_at is not None:
        args += ["--stop-at", stop_at]
    if dry_run:
        args.append("--dry-run")
    if no_preflight:
        args.append("--no-preflight")
    if keep_intermediates:
        args.append("--keep-intermediates")
    return args


@docker_app.command("download")
def download_cmd(
    recipe: str = typer.Argument(..., help="Recipe name (e.g., librispeech, aishell, fleurs)."),
    root: str = typer.Option(
        ..., "--root", help="Directory to download into. Use ./data/... to persist on host."
    ),
    subsets: str | None = typer.Option(None, "--subsets", help="Comma-separated subset names."),
    tag: str = typer.Option(
        DEFAULT_DOWNLOAD_TAG, "--tag", help="Image tag. Defaults to slim for dataset recipes."
    ),
    image: str | None = typer.Option(None, "--image", help="Full image name override."),
    env_file: Path | None = typer.Option(
        None, "--env-file", help="Docker --env-file path. Default: ./.env if it exists."
    ),
) -> None:
    """Download a dataset inside the container."""
    _require_docker()
    download_args = ["download", recipe, "--root", root]
    if subsets:
        download_args += ["--subsets", subsets]

    cmd = [
        "docker",
        "run",
        *_common_run_flags(mount_work=False, mount_data=True, ensure_data=True),
        *_env_file_flag(env_file),
        _resolve_image(tag, image),
        *download_args,
    ]
    _run_and_exit(cmd)


@docker_app.command("doctor")
def doctor_cmd(
    tag: str = typer.Option(DEFAULT_TAG, "--tag", help="Image tag."),
    image: str | None = typer.Option(None, "--image", help="Full image name override."),
    expect: str | None = typer.Option(
        None,
        "--expect",
        help="Env name to validate (core/slim | asr | diarize | tts | fish-speech).",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON on stdout."),
    gpus: str = typer.Option("none", "--gpus", help="GPU mode (doctor does not need GPU)."),
) -> None:
    """Run ``vkit doctor`` inside the container."""
    _require_docker()
    doctor_args = ["doctor"]
    if expect:
        doctor_args += ["--expect", expect]
    if json_out:
        doctor_args.append("--json")

    cmd = [
        "docker",
        "run",
        *_common_run_flags(mount_work=False, mount_data=False),
        *_gpu_flags(gpus),  # type: ignore[arg-type]
        _resolve_image(tag, image),
        *doctor_args,
    ]
    _run_and_exit(cmd)


@docker_app.command("build")
def build_cmd(
    target: str = typer.Argument(
        DEFAULT_TAG, help="Dockerfile target: slim|asr|diarize|tts|fish-speech|latest."
    ),
    tag: str | None = typer.Option(
        None, "--tag", help="Image tag to apply. Default: voxkitchen:<target>."
    ),
    hf_token: bool = typer.Option(
        True,
        "--hf-token/--no-hf-token",
        help="Pass HF_TOKEN from ./.env as a build secret (so pyannote is baked in).",
    ),
    extra: list[str] = typer.Argument(
        None, help="Additional flags passed to `docker build` (use `--` first)."
    ),
) -> None:
    """Build a Docker image locally (wraps `docker build`)."""
    _require_docker()
    final_tag = tag or f"voxkitchen:{target}"

    build_env = _docker_build_env()
    build_args: list[str] = []
    if target == "slim":
        build_args += ["--build-arg", f"BASE_IMAGE={SLIM_BASE_IMAGE}"]
    if hf_token:
        token = _read_hf_token_from_env()
        if token:
            # A secret, not a build arg: build args end up in the image history.
            build_env["HF_TOKEN"] = token
            build_args += ["--secret", "id=hf_token,env=HF_TOKEN"]
            rprint(
                "[dim][vkit docker build] using HF_TOKEN from .env "
                "(pyannote model baked into image)[/dim]"
            )

    cmd = [
        "docker",
        "build",
        "--target",
        target,
        "-f",
        "docker/Dockerfile",
        "-t",
        final_tag,
        *build_args,
        *(extra or []),
        ".",
    ]
    rprint(f"[dim][vkit docker build] Docker client temp dir: {_docker_work_dir()}[/dim]")
    _run_and_exit(cmd, env=build_env)


def _read_hf_token_from_env(env_path: Path | None = None) -> str | None:
    """Best-effort parse of ``HF_TOKEN=...`` from ``./.env``."""
    path = env_path if env_path is not None else Path(".env")
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("HF_TOKEN="):
            value = line.split("=", 1)[1].strip()
            # strip wrapping quotes
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            return value or None
    return None


@docker_app.command("pull")
def pull_cmd(
    tag: str = typer.Option(DEFAULT_TAG, "--tag", help="Image tag."),
    image: str | None = typer.Option(None, "--image", help="Full image name override."),
) -> None:
    """Pull an image tag from the registry."""
    _require_docker()
    cmd = ["docker", "pull", _resolve_image(tag, image)]
    _run_and_exit(cmd)


@docker_app.command("shell")
def shell_cmd(
    tag: str = typer.Option(DEFAULT_TAG, "--tag", help="Image tag."),
    image: str | None = typer.Option(None, "--image", help="Full image name override."),
    gpus: str = typer.Option("none", "--gpus", help="GPU mode."),
) -> None:
    """Drop into an interactive bash inside the image (for debugging)."""
    _require_docker()
    if not sys.stdin.isatty():
        rprint(
            "[yellow]warning:[/yellow] shell requested but stdin is not a TTY. "
            "The shell may exit immediately."
        )
    cmd = [
        "docker",
        "run",
        "--rm",
        "-it",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        *_gpu_flags(gpus),  # type: ignore[arg-type]
        "--entrypoint",
        "/bin/bash",
        _resolve_image(tag, image),
    ]
    _run_and_exit(cmd)
