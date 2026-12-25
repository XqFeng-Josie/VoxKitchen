"""Assets for ``vkit demo``: a one-minute speech clip and a small pipeline."""

from __future__ import annotations

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_AUDIO_CANDIDATES = (
    _PACKAGE_DIR / "demo1.opus",  # installed wheel, see force-include in pyproject.toml
    _PACKAGE_DIR.parent.parent / "examples" / "demo_data" / "demo1.opus",  # source checkout
)

PIPELINE_PATH = _PACKAGE_DIR / "pipeline.yaml"


def demo_audio_path() -> Path:
    """Return the bundled demo recording."""
    for path in _AUDIO_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("the bundled demo recording is missing from this installation")
