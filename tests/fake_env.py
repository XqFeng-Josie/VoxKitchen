"""Helper for tests that fake a second Python environment."""

from __future__ import annotations

import sys
from pathlib import Path


def install_fake_python(bin_dir: Path) -> None:
    """Create ``bin_dir/python`` that behaves like the running interpreter.

    A symlink to ``sys.executable`` is not enough inside a virtualenv: Python
    looks for ``pyvenv.cfg`` next to the link, does not find it, and starts
    without the virtualenv's site-packages.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "python"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    script.chmod(0o755)
