"""Unit tests for voxkitchen.viz.svg."""

from __future__ import annotations

from xml.etree import ElementTree

import pytest
from voxkitchen.viz.svg import histogram


@pytest.mark.parametrize(
    "values",
    [[1.0], [0.0] * 5, [1, 2, 2, 3, 9], [-3.5, float("nan"), 4], [0.7, 0.7, 0.6999999999999993]],
)
def test_histogram_is_well_formed_and_counts_every_value(values: list[float]) -> None:
    root = ElementTree.fromstring(histogram(values, label="a < b"))
    titles = [t.text or "" for t in root.iter("title")]
    counted = sum(int(t.rsplit(": ", 1)[1].split()[0]) for t in titles)
    assert counted == sum(v == v for v in values)


def test_histogram_of_nothing_is_empty() -> None:
    assert histogram([], label="x") == ""
