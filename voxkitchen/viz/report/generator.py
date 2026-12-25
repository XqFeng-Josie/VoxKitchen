"""Generate a self-contained HTML report from pipeline results.

The report is one file with no external assets: charts are inline SVG and a
handful of sample cuts are embedded as short audio clips, so results can be
checked by ear without opening the work directory.
"""

from __future__ import annotations

import base64
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voxkitchen.pipeline.checkpoint import existing_stage_dirs
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.text import cut_text
from voxkitchen.viz import svg
from voxkitchen.viz.stats import compute_cutset_stats

logger = logging.getLogger(__name__)

MAX_KEPT_SAMPLES = 6
MAX_DROPPED_SAMPLES = 4
MAX_CLIP_SECONDS = 10.0


def generate_report(
    work_dir: Path,
    output_path: Path | None = None,
    pipeline_name: str = "",
    run_id: str = "",
) -> Path:
    """Generate report.html from a pipeline work_dir."""
    import jinja2

    stage_dirs = existing_stage_dirs(work_dir)
    stages: list[dict[str, Any]] = []
    dropped: list[tuple[str, Cut]] = []
    first_count: int | None = None
    final_cuts = CutSet([])
    previous: CutSet | None = None

    for sd in stage_dirs:
        success = (sd / "_SUCCESS").exists()
        manifest = sd / "cuts.jsonl.gz"
        if not manifest.exists():
            stages.append({"name": sd.name, "status": "MISSING", "count": 0})
            continue
        cuts = CutSet.from_jsonl_gz(manifest)
        run_stats = _read_stats(sd)
        if first_count is None:
            first_count = int(run_stats.get("cuts_in", len(cuts)))
        stages.append(
            {
                "name": sd.name,
                "operator": run_stats.get("operator", ""),
                "status": "OK" if success else "INCOMPLETE",
                "cuts_in": run_stats.get("cuts_in"),
                "count": len(cuts),
                "failed": _count_lines(sd / "_errors.jsonl"),
                "seconds": run_stats.get("wall_time_seconds"),
            }
        )
        if success:
            if previous is not None:
                dropped.extend((sd.name, cut) for cut in _filtered_out(previous, cuts))
            final_cuts = previous = cuts

    stats = compute_cutset_stats(final_cuts)
    histograms = [
        ("Duration (s)", svg.histogram([c.duration for c in final_cuts], label="duration"))
    ]
    for key in stats["metric_keys"]:
        values = [c.metrics[key] for c in final_cuts if key in c.metrics]
        histograms.append((key, svg.histogram(values, label=key)))

    template_dir = Path(__file__).parent / "templates"
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(template_dir)), autoescape=True)
    html = env.get_template("report.html.j2").render(
        pipeline_name=pipeline_name or work_dir.name,
        run_id=run_id,
        generated_at=datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        stats=stats,
        input_count=first_count or 0,
        dropped_count=len(dropped),
        histograms=[(name, chart) for name, chart in histograms if chart],
        stages=stages,
        kept_samples=[_sample(cut) for cut in _spread(list(final_cuts), MAX_KEPT_SAMPLES)],
        dropped_samples=[
            {**_sample(cut), "dropped_by": stage}
            for stage, cut in _spread(dropped, MAX_DROPPED_SAMPLES)
        ],
        max_clip_seconds=int(MAX_CLIP_SECONDS),
    )

    out = output_path or (work_dir / "report.html")
    out.write_text(html, encoding="utf-8")
    return out


def _read_stats(stage_dir: Path) -> dict[str, Any]:
    try:
        loaded = json.loads((stage_dir / "_stats.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _filtered_out(before: CutSet, after: CutSet) -> list[Cut]:
    """Cuts a filter stage removed; empty for stages that rename or split cuts."""
    before_ids = {c.id for c in before}
    after_ids = {c.id for c in after}
    if not after_ids <= before_ids:
        return []
    return [c for c in before if c.id not in after_ids]


def _spread(items: list[Any], limit: int) -> list[Any]:
    """Pick up to ``limit`` items evenly spaced across the list."""
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def _sample(cut: Cut) -> dict[str, Any]:
    return {
        "id": cut.id,
        "duration": cut.duration,
        "text": cut_text(cut) or "",
        "speaker": next((s.speaker for s in cut.supervisions if s.speaker), ""),
        "language": next((s.language for s in cut.supervisions if s.language), ""),
        "metrics": cut.metrics,
        "audio": _embed_audio(cut),
    }


def _embed_audio(cut: Cut) -> str:
    """Return the start of the cut as a data URI, or "" if it cannot be read."""
    if cut.recording is None or not cut.recording.sources:
        return ""
    import soundfile as sf

    from voxkitchen.utils.audio import load_audio_for_cut

    try:
        clip = cut.model_copy(update={"duration": min(cut.duration, MAX_CLIP_SECONDS)})
        audio, sr = load_audio_for_cut(clip)
        if audio.ndim == 2:
            audio = audio[:, 0]
        for fmt, subtype, mime in (("MP3", None, "audio/mpeg"), ("WAV", "PCM_16", "audio/wav")):
            buffer = io.BytesIO()
            try:
                sf.write(buffer, audio, sr, format=fmt, subtype=subtype)
            except (sf.LibsndfileError, ValueError):
                continue  # MP3 needs a recent libsndfile and a standard sample rate
            return f"data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"
    except Exception as exc:
        logger.debug("no audio preview for cut %s: %s", cut.id, exc)
    return ""
