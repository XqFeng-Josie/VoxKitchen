"""What operators must update or drop when they change how a cut sounds."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import load_audio_for_cut, origin_span, recording_from_file

SR = 16000


@pytest.fixture
def cut(tmp_path: Path) -> Cut:
    """A stereo file of 4 s with noise on the left and silence on the right."""
    left = 0.1 * np.random.default_rng(0).standard_normal(4 * SR)
    path = tmp_path / "call.wav"
    sf.write(path, np.stack([left, 0 * left], axis=1), SR)
    rec = recording_from_file(path)
    return Cut(
        id="c",
        recording_id=rec.id,
        start=0.0,
        duration=rec.duration,
        recording=rec,
        supervisions=[],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="fixture",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def _run(op_name: str, cuts: list[Cut], make_run_context, **args: object) -> list[Cut]:  # type: ignore[no-untyped-def]
    op_cls = get_operator(op_name)
    op = op_cls(op_cls.config_cls(**args), make_run_context(op_name))
    op.setup()
    return list(op.process(CutSet(cuts)))


@pytest.mark.parametrize("op_name", ["noise_augment", "reverb_augment", "volume_perturb"])
def test_measurements_of_the_clean_audio_are_dropped(
    op_name: str, cut: Cut, tmp_path: Path, make_run_context
) -> None:
    """Regression: a cut kept the SNR it had before noise was added."""
    words = [{"text": "a", "start": 0.0, "end": 1.0}]
    custom = {"mel_path": "clean.npy", "word_alignments": words, "session": "s1"}
    cut = cut.model_copy(update={"channel": 0, "metrics": {"snr": 30.0}, "custom": custom})
    (tmp_path / "extra").mkdir()
    sf.write(tmp_path / "extra" / "x.wav", np.r_[1.0, np.zeros(99)], SR)
    args = {"noise_augment": {"noise_dir": str(tmp_path / "extra")}}
    args["reverb_augment"] = {"rir_dir": str(tmp_path / "extra")}

    [out] = _run(op_name, [cut], make_run_context, **args.get(op_name, {}))
    assert out.metrics == {}
    assert "mel_path" not in out.custom
    assert out.custom["word_alignments"] == words
    assert out.custom["session"] == "s1"


@pytest.mark.parametrize("factor", [0.8, 1.25])
def test_position_in_the_original_survives_a_change_of_speed(
    factor: float, cut: Cut, make_run_context
) -> None:
    """Regression: the next stage took seconds of the slower file for the original's."""
    part = cut.model_copy(update={"channel": 0, "start": 1.0, "duration": 2.0})
    [slower] = _run("speed_perturb", [part], make_run_context, factors=[factor])
    [louder] = _run("volume_perturb", [slower], make_run_context)
    assert origin_span(louder) == pytest.approx((1.0, 3.0), abs=0.002)

    halves = _run("fixed_segment", [louder], make_run_context, segment_duration=1.0 / factor)
    assert [origin_span(half) for half in halves] == [
        pytest.approx((1.0, 2.0), abs=0.002),
        pytest.approx((2.0, 3.0), abs=0.002),
    ]


@pytest.mark.parametrize(
    ("op_name", "args"),
    [("resample", {"target_sr": 8000}), ("ffmpeg_convert", {}), ("fixed_segment", {})],
)
def test_only_the_selected_channel_is_used(
    op_name: str, args: dict[str, int], cut: Cut, make_run_context
) -> None:
    sides = [cut.model_copy(update={"id": f"side{i}", "channel": i}) for i in (0, 1)]
    outputs = _run(op_name, sides, make_run_context, **args)
    left, right = (load_audio_for_cut(c)[0] for c in outputs)
    assert left.ndim == right.ndim == 1
    assert left.std() > 0.05
    assert right.std() == 0


def test_channel_that_the_file_does_not_have_is_an_error(cut: Cut) -> None:
    with pytest.raises(ValueError, match=r"selects channels \[2\], the file has \[0, 1\]"):
        load_audio_for_cut(cut.model_copy(update={"channel": 2}))
