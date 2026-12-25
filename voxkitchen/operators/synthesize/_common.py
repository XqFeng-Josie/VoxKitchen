"""The cut that a TTS operator returns for a piece of synthesized speech."""

from __future__ import annotations

from typing import Any

from voxkitchen.operators.base import Operator
from voxkitchen.operators.custom_fields import CONTENT_FIELDS, HISTORY_FIELDS
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.recording import Recording
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.time import now_utc

# Both are wrong for a new recording in another voice.
_AUDIO_CUSTOM = (*CONTENT_FIELDS, *HISTORY_FIELDS)

# Field contract of every TTS operator, see synthesized_cut().
TTS_CLEARS = ["metrics.*", *(f"custom.{key}" for key in _AUDIO_CUSTOM)]


def synthesized_cut(
    op: Operator, source: Cut, text: str, recording: Recording, *, suffix: str
) -> Cut:
    """Return the cut for ``recording``, in which ``text`` of ``source`` is spoken.

    It has one supervision, which covers the whole recording. If ``source`` has
    audio, what was measured on that audio is dropped: speaker, gender, metrics
    and derived custom fields. A text-only cut has none of that. Such fields on
    it come from the user's manifest, e.g. as the wanted voice, and are kept.
    """
    cut_id = f"{source.id}__{suffix}"
    label: dict[str, Any] = {"language": _first(source, "language")}
    metrics: dict[str, float] = {}
    custom = dict(source.custom)
    if source.recording is None:
        label.update({f: _first(source, f) for f in ("speaker", "gender", "age_range")})
        label["custom"] = {k: v for s in source.supervisions for k, v in s.custom.items()}
        metrics = dict(source.metrics)
    else:
        for key in _AUDIO_CUSTOM:
            custom.pop(key, None)

    return Cut(
        id=cut_id,
        recording_id=recording.id,
        start=0.0,
        duration=recording.duration,
        recording=recording,
        supervisions=[
            Supervision(
                id=f"{cut_id}__{op.ctx.stage_name}_0",
                recording_id=recording.id,
                start=0.0,
                duration=recording.duration,
                text=text,
                **label,
            )
        ],
        metrics=metrics,
        custom=custom,
        provenance=Provenance(
            source_cut_id=source.id,
            generated_by=op.name,
            stage_name=op.ctx.stage_name,
            created_at=now_utc(),
            pipeline_run_id=op.ctx.pipeline_run_id,
        ),
    )


def _first(cut: Cut, field: str) -> Any:
    return next((v for s in cut.supervisions if (v := getattr(s, field))), None)
