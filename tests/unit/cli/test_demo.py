"""`vkit demo` is the first thing a new user runs: it must work on the base install."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner
from voxkitchen import __version__
from voxkitchen.cli.hints import OPERATOR_EXTRAS_HINTS, OPERATOR_MODULES
from voxkitchen.cli.main import app
from voxkitchen.operators.registry import get_operator, list_operators
from voxkitchen.quickstart import PIPELINE_PATH

BASE_INSTALL_MODULES = {"webrtcvad"}


def test_demo_produces_a_dataset_whose_audio_exists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["demo", "proj"])
    assert result.exit_code == 0, result.output

    rows = [
        json.loads(line)
        for line in (tmp_path / "proj/work/06_pack/manifest.jsonl").read_text().splitlines()
    ]
    assert rows
    assert all((tmp_path / "proj" / r["audio_filepath"]).is_file() for r in rows)
    # The recording buried in noise is rejected, the clean one is kept.
    assert {r["origin_id"] for r in rows} == {"clean"}
    assert "<audio" in (tmp_path / "proj/work/report.html").read_text()
    assert Path.cwd() == tmp_path


def test_demo_refuses_an_unrelated_directory(tmp_path: Path) -> None:
    (tmp_path / "mine.txt").write_text("keep me")
    assert CliRunner().invoke(app, ["demo", str(tmp_path)]).exit_code == 1
    assert [p.name for p in tmp_path.iterdir()] == ["mine.txt"]


def test_demo_pipeline_needs_only_the_base_install() -> None:
    for stage in yaml.safe_load(PIPELINE_PATH.read_text())["stages"]:
        assert set(OPERATOR_MODULES.get(stage["op"], [])) <= BASE_INSTALL_MODULES, stage["op"]


def test_every_operator_with_extras_declares_its_modules() -> None:
    """Keeps `vkit run`'s dependency check in step with the operator set."""
    with_extras = {n for n in list_operators() if get_operator(n).required_extras}
    assert with_extras | set(OPERATOR_EXTRAS_HINTS) <= set(OPERATOR_MODULES)


def test_version_flag() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output
