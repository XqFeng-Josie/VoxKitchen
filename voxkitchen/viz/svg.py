"""Dependency-free inline SVG charts for the pipeline report."""

from __future__ import annotations

import math
from html import escape

import numpy as np

_W, _H = 340, 150
_LEFT, _RIGHT, _TOP, _BOTTOM = 34, 8, 10, 24
_GAP = 2


def histogram(values: list[float], *, label: str, max_bins: int = 20) -> str:
    """Return a histogram of ``values`` as an ``<svg>`` string ("" if empty).

    Bars carry a hover tooltip; colors come from the page's CSS variables so
    the chart follows light and dark mode.
    """
    data = [float(v) for v in values if math.isfinite(v)]
    if not data:
        return ""
    if math.isclose(min(data), max(data), rel_tol=1e-6, abs_tol=1e-9):
        # numpy invents a range around a single value and refuses to split a
        # range that is only float noise wide
        counts, edges = np.array([len(data)]), np.array([data[0], data[0]])
    else:
        bins = min(max_bins, max(5, math.ceil(math.sqrt(len(data))) * 2))
        counts, edges = np.histogram(data, bins=bins)

    peak = int(counts.max())
    plot_w, plot_h = _W - _LEFT - _RIGHT, _H - _TOP - _BOTTOM
    base = _TOP + plot_h
    slot = plot_w / len(counts)
    bar_w = min(slot - _GAP, 24.0)

    parts = [
        f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="Histogram of {escape(label)}">',
        f'<line class="grid" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{_TOP}" y2="{_TOP}"/>',
        f'<text class="tick" x="{_LEFT - 6}" y="{_TOP + 4}" text-anchor="end">{peak}</text>',
        f'<text class="tick" x="{_LEFT - 6}" y="{base + 4}" text-anchor="end">0</text>',
    ]
    for i, count in enumerate(counts):
        x = _LEFT + i * slot + (slot - bar_w) / 2
        lo, hi = float(edges[i]), float(edges[i + 1])
        interval = _fmt(lo) if lo == hi else f"{_fmt(lo)} to {_fmt(hi)}"
        cuts = "cut" if count == 1 else "cuts"
        parts.append(f"<g class='bar'><title>{interval}: {int(count)} {cuts}</title>")
        # Full-height hit area, so short bars are still easy to hover.
        parts.append(
            f'<rect class="hit" x="{_LEFT + i * slot:.1f}" y="{_TOP}" '
            f'width="{slot:.1f}" height="{plot_h}"/>'
        )
        if count:
            h = max(plot_h * int(count) / peak, 2.0)
            r = min(4.0, h, bar_w / 2)
            parts.append(
                f'<path class="mark" d="M{x:.1f},{base} v{-(h - r):.1f} q0,{-r:.1f} {r:.1f},{-r:.1f} '
                f'h{bar_w - 2 * r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} v{h - r:.1f} z"/>'
            )
        parts.append("</g>")
    parts.append(f'<line class="axis" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{base}" y2="{base}"/>')
    lo, hi = float(edges[0]), float(edges[-1])
    if lo == hi:
        x = _LEFT + plot_w / 2
        parts.append(
            f'<text class="tick" x="{x}" y="{_H - 8}" text-anchor="middle">{_fmt(lo)}</text>'
        )
    else:
        parts.append(f'<text class="tick" x="{_LEFT}" y="{_H - 8}">{_fmt(lo)}</text>')
        parts.append(
            f'<text class="tick" x="{_W - _RIGHT}" y="{_H - 8}" text-anchor="end">{_fmt(hi)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _fmt(value: float) -> str:
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
