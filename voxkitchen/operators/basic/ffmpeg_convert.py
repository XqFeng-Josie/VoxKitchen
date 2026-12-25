"""Format conversion operator using ffmpeg."""

from __future__ import annotations

import re
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.utils.audio import (
    ffmpeg_cut_options,
    rebase_supervisions,
    recording_from_file,
    with_origin,
)
from voxkitchen.utils.time import now_utc


class FfmpegConvertConfig(OperatorConfig):
    target_format: str = "wav"
    clean_names: bool = True  # drop earlier format tags from output filenames


@register_operator
class FfmpegConvertOperator(Operator):
    """Convert audio format using ffmpeg (e.g. opus to wav, flac to mp3)."""

    name = "ffmpeg_convert"
    config_cls = FfmpegConvertConfig
    device = "cpu"
    produces_audio = True
    reads_audio_bytes = True
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = ["custom.origin_start", "custom.origin_end"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, FfmpegConvertConfig)
        # ffmpeg-python is an [audio] extra and is not present in every venv
        # (the fish-speech env, for example, ships only the tts_fish_speech
        # operator). Importing at module scope would crash any env that
        # merely loads voxkitchen.operators to inspect the registry.
        import ffmpeg

        derived_dir = self.ctx.stage_dir / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)

        out_cuts: list[Cut] = []
        for cut in cuts:
            if cut.recording is None:
                raise ValueError(f"cut {cut.id!r} has no recording")
            src = cut.recording.sources[0].source
            fmt = self.config.target_format

            # demo1__wav__svad3 → demo1__svad3.wav when clean_names is enabled
            out_name = self._clean_name(cut.id) if self.config.clean_names else cut.id
            out_path = derived_dir / f"{out_name}.{fmt}"

            in_opts, out_opts = ffmpeg_cut_options(cut)
            inp = ffmpeg.input(src, **in_opts)
            inp.output(str(out_path), **out_opts).overwrite_output().run(quiet=True)

            new_rec = recording_from_file(out_path, recording_id=out_name)
            out_cuts.append(
                Cut(
                    id=f"{out_name}__{fmt}",
                    recording_id=new_rec.id,
                    start=0.0,
                    duration=new_rec.duration,
                    recording=new_rec,
                    supervisions=rebase_supervisions(cut, new_rec),
                    metrics=cut.metrics,
                    provenance=Provenance(
                        source_cut_id=cut.id,
                        generated_by=f"ffmpeg_convert@{fmt}",
                        stage_name=self.ctx.stage_name,
                        created_at=now_utc(),
                        pipeline_run_id=self.ctx.pipeline_run_id,
                    ),
                    custom=with_origin(cut),
                )
            )
        return CutSet(out_cuts)

    @staticmethod
    def _clean_name(cut_id: str) -> str:
        """Drop this operator's own format tags: ``demo1__wav__svad3`` → ``demo1__svad3``.

        The name must be a function of the cut id alone. Workers process shards
        independently, so any per-shard counter would repeat across workers and
        make them overwrite each other's files.
        """
        return re.sub(r"__(wav|flac|mp3|ogg|opus|m4a)(?=__|$)", "", cut_id) or cut_id
