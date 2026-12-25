"""Unit tests for cer_wer operator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from voxkitchen.operators.quality.cer_wer import (
    CerWerConfig,
    CerWerOperator,
)
from voxkitchen.operators.registry import get_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision


def _cut(cid: str, hyp_text: str, ref_text: str) -> Cut:
    return Cut(
        id=cid,
        recording_id="rec-1",
        start=0.0,
        duration=1.0,
        supervisions=[
            Supervision(
                id=f"sup-{cid}",
                recording_id="rec-1",
                start=0.0,
                duration=1.0,
                text=hyp_text,
            )
        ],
        custom={"reference_text": ref_text},
        provenance=Provenance(
            source_cut_id=None,
            generated_by="test",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )


def test_cer_wer_is_registered() -> None:
    assert get_operator("cer_wer") is CerWerOperator


def test_cer_wer_identical_text(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    cs = CutSet([_cut("c0", "hello world", "hello world")])
    config = CerWerConfig()
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    assert out.metrics["cer"] == 0.0
    assert out.metrics["wer"] == 0.0


def test_cer_wer_completely_wrong(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    cs = CutSet([_cut("c0", "xyz", "abc")])
    config = CerWerConfig()
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    assert out.metrics["cer"] == pytest.approx(1.0, abs=0.01)
    assert out.metrics["wer"] == pytest.approx(1.0, abs=0.01)


def test_cer_wer_partial_match(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    cs = CutSet([_cut("c0", "hello wrld", "hello world")])
    config = CerWerConfig()
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    assert 0.0 < out.metrics["cer"] < 0.5
    assert 0.0 < out.metrics["wer"] <= 1.0


def test_cer_wer_normalize_strips_sensevoice_tags(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    tagged = "<|zh|><|HAPPY|><|Speech|><|withitn|>参观海洋馆。"
    cs = CutSet([_cut("c0", tagged, "参观海洋馆")])
    config = CerWerConfig(normalize=True)
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()
    assert next(iter(result)).metrics["cer"] == 0.0


def test_cer_wer_normalize_strips_paraformer_spaces(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    spaced = "参 观 海 洋 馆"
    cs = CutSet([_cut("c0", spaced, "参观海洋馆")])
    config = CerWerConfig(normalize=True)
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()
    assert next(iter(result)).metrics["cer"] == 0.0


def test_cer_wer_normalize_false_preserves_raw(tmp_path: Path, make_run_context) -> None:
    ctx = make_run_context("cer")
    spaced = "参 观 海 洋 馆"
    cs = CutSet([_cut("c0", spaced, "参观海洋馆")])
    config = CerWerConfig(normalize=False)
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()
    assert next(iter(result)).metrics["cer"] > 0.0


def test_cer_wer_no_reference_skips(tmp_path: Path, make_run_context) -> None:
    cut = Cut(
        id="c0",
        recording_id="rec-1",
        start=0.0,
        duration=1.0,
        supervisions=[
            Supervision(
                id="sup-c0",
                recording_id="rec-1",
                start=0.0,
                duration=1.0,
                text="hello",
            )
        ],
        provenance=Provenance(
            source_cut_id=None,
            generated_by="test",
            stage_name="00_ingest",
            created_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
            pipeline_run_id="run-test",
        ),
    )
    ctx = make_run_context("cer")
    cs = CutSet([cut])
    config = CerWerConfig()
    op = CerWerOperator(config, ctx)
    op.setup()
    result = op.process(cs)
    op.teardown()

    out = next(iter(result))
    assert "cer" not in out.metrics


@pytest.mark.parametrize(
    ("hyp", "ref", "expected"),
    [
        # One wrong word in nine. Regression: normalization removed the spaces,
        # so the sentence was a single word and any error scored 1.0.
        (
            "the quick brown fox jumps over a lazy dog",
            "the quick brown fox jumps over the lazy dog",
            1 / 9,
        ),
        ("Don\u2019t stop, now!", "don't stop now", 0.0),
        # Chinese has no spaces: count characters.
        ("今天天气很好", "今天天气真好", 1 / 6),
        ("今 天 天 气 真 好", "今天天气真好。", 0.0),
        ("打开 wifi 吧", "打开 WiFi 吗", 1 / 4),
        # Vowels of Hindi and Thai are combining marks. Regression: they were dropped.
        ("मेरी किताब यहाँ", "मेरा किताब यहाँ", 1 / 3),
        ("ดี", "ดู", 1.0),
    ],
)
def test_wer_counts_words(
    hyp: str, ref: str, expected: float, tmp_path: Path, make_run_context
) -> None:
    from voxkitchen.operators.quality.cer_wer import _edit_distance, _normalized_words, _wer_tokens

    ref_tokens = _wer_tokens(_normalized_words(ref))
    hyp_tokens = _wer_tokens(_normalized_words(hyp))
    assert _edit_distance(hyp_tokens, ref_tokens) / len(ref_tokens) == pytest.approx(expected)
