"""Published images are public, so what enters the Docker build context matters.

Images up to 0.3.1 contained the maintainer's local files, including a registry
login, because `.dockerignore` was a denylist that missed them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _patterns() -> list[str]:
    lines = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_dockerignore_is_an_allowlist() -> None:
    patterns = _patterns()
    assert patterns[0] == "*", "everything must be excluded first"
    assert {p for p in patterns if p.startswith("!")} == {
        "!pyproject.toml",
        "!README.md",
        "!LICENSE",
        "!docker/constraints/",
        "!voxkitchen/",
        "!scripts/",
        "!examples/",
    }, "new entries are published to everyone: update this list deliberately"


def test_dockerfile_takes_no_credentials_as_build_args() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    args = [line for line in dockerfile.splitlines() if line.startswith("ARG ")]
    assert not [a for a in args if "TOKEN" in a or "SECRET" in a or "PASSWORD" in a]


# Stand-in for docker: runs what the script would run in the container on a
# directory instead.
_FAKE_DOCKER = """#!/usr/bin/env bash
case "$1" in
    image | history) echo "${FAKE_METADATA:-none}"; exit ;;
esac
while [[ "$1" != --entrypoint ]]; do shift; done
program="$2"; shift 3  # --entrypoint, program, image
args=()
for arg in "$@"; do
    arg="${arg//\\/app/$FAKE_ROOT/app}"
    arg="${arg//find \\/ /find $FAKE_ROOT }"
    args+=("${arg// \\/root \\/home \\/etc/ $FAKE_ROOT/root}")
done
exec "$program" "${args[@]}"
"""


@pytest.mark.skipif(sys.platform != "linux", reason="uses GNU find, as the images do")
@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="compares with `git ls-files`")
@pytest.mark.parametrize(
    ("extra", "metadata", "ok"),
    [
        (None, "", True),
        ("app/scripts/credentials.json", "", False),
        ("app/examples/client-call.wav", "", False),
        ("root/.docker/config.json", "", False),
        (None, "ENV TOKEN=ghp_" + "a" * 36, False),
    ],
)
def test_check_image_finds_files_that_are_not_ours(
    extra: str | None, metadata: str, ok: bool, tmp_path: Path
) -> None:
    root = tmp_path / "root"
    files = ["app/pyproject.toml", "app/voxkitchen/_version.py", "app/voxkitchen/__init__.py"]
    for name in [*files, "root/.bashrc", *([extra] if extra else [])]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "docker").write_text(_FAKE_DOCKER, encoding="utf-8")
    (tmp_path / "bin" / "docker").chmod(0o755)
    env = {**os.environ, "FAKE_ROOT": str(root), "FAKE_METADATA": metadata}
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    script = REPO_ROOT / "scripts" / "check-image.sh"
    result = subprocess.run(["bash", script, "img"], env=env, capture_output=True, text=True)
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    if extra:
        assert Path(extra).name in result.stderr
    assert "ghp_" not in result.stdout + result.stderr


def test_check_image_fails_if_docker_does(tmp_path: Path) -> None:
    (tmp_path / "docker").write_text("#!/bin/sh\nexit 125\n", encoding="utf-8")
    (tmp_path / "docker").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    script = REPO_ROOT / "scripts" / "check-image.sh"
    assert subprocess.run(["bash", script, "img"], env=env, capture_output=True).returncode != 0
