"""Unit tests for normalize_text operator."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from voxkitchen.operators.annotate.normalize_text import (
    NormalizeTextConfig,
    NormalizeTextOperator,
    _normalize,
)


def test_strips_sensevoice_tags():
    assert (
        _normalize(
            "<|zh|><|HAPPY|><|Speech|>你好", strip_tags=True, collapse_spaces=True, lowercase=False
        )
        == "你好"
    )


def test_collapses_paraformer_inter_char_spaces():
    assert (
        _normalize("你 好 世 界", strip_tags=True, collapse_spaces=True, lowercase=False)
        == "你好世界"
    )


def test_lowercase_english_keeps_word_spaces():
    assert (
        _normalize("Hello  World", strip_tags=True, collapse_spaces=True, lowercase=True)
        == "hello world"
    )


@pytest.mark.parametrize(
    "text",
    [
        "привет как дела",  # Russian
        "안녕하세요 반갑습니다",  # Korean separates words with spaces
        "καλημέρα κόσμε",  # Greek
        "مرحبا بالعالم",  # Arabic
        "नमस्ते दुनिया",  # Hindi
        "il a été à élu",  # accented letters on both sides of a space
        "она сказала «да» — потом ушла",
    ],
)
def test_keeps_word_spaces_outside_chinese_and_japanese(text):
    assert _normalize(text, strip_tags=True, collapse_spaces=True, lowercase=False) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("こ ん に ち は", "こんにちは"),
        ("カ タ カ ナ ー", "カタカナー"),
        ("你 好 ， 世 界 。", "你好，世界。"),  # noqa: RUF001
        ("他 说 “ 你 好 ” …… 再 见", "他说“你好”……再见"),
        ("𠮷 野 家", "𠮷野家"),  # outside the basic plane
        ("用 GPU 训 练", "用 GPU 训练"),
    ],
)
def test_removes_spaces_inside_chinese_and_japanese(text, expected):
    assert _normalize(text, strip_tags=True, collapse_spaces=True, lowercase=False) == expected


def test_operator_rewrites_supervision_text(make_run_context):
    from voxkitchen.schema.cut import Cut
    from voxkitchen.schema.cutset import CutSet
    from voxkitchen.schema.provenance import Provenance
    from voxkitchen.schema.supervision import Supervision

    ctx = make_run_context()
    provenance = Provenance(
        source_cut_id=None,
        generated_by="fixture",
        stage_name="00_ingest",
        created_at=datetime(2026, 4, 11, tzinfo=timezone.utc),
        pipeline_run_id="run-test",
    )
    cut = Cut(
        id="c1",
        recording_id="r1",
        start=0.0,
        duration=1.0,
        supervisions=[
            Supervision(
                id="s1",
                recording_id="r1",
                start=0.0,
                duration=1.0,
                text="<|zh|>你 好",
            )
        ],
        provenance=provenance,
    )
    op = NormalizeTextOperator(NormalizeTextConfig(), ctx=ctx)
    out = list(op.process(CutSet([cut])))
    assert out[0].supervisions[0].text == "你好"
