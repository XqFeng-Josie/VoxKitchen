"""Pack WebDataset operator: write audio + metadata to tar shards.

Creates WebDataset-compatible tar files at ``<output_dir>/shard-NNNNN.tar``.
Each sample contains:
  ``<key>.audio.wav``       - the cut's audio (only its time range, not the whole file)
  ``<key>.metadata.json``   - JSON-encoded cut metadata
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cutset import CutSet
from voxkitchen.utils.audio import cut_wav_bytes, spans_whole_file
from voxkitchen.utils.text import cut_text, unused_name


class PackWebDatasetConfig(OperatorConfig):
    """Configuration for pack_webdataset."""

    output_dir: str | None = None
    shard_size: int = 1000


@register_operator
class PackWebDatasetOperator(Operator):
    """Export CutSet as WebDataset tar shards with embedded audio.

    Each sample has ``audio.wav`` and ``metadata.json``. The sample key is the cut
    id with dots replaced by underscores; ``metadata.json`` has the id itself.
    """

    name = "pack_webdataset"
    config_cls = PackWebDatasetConfig
    device = "cpu"
    parallelizable = False
    produces_audio = False  # the cuts keep pointing at their existing audio
    reads_audio_bytes = True
    required_extras: ClassVar[list[str]] = ["pack"]
    optional_reads: ClassVar[list[str]] = ["supervisions.text"]

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, PackWebDatasetConfig)
        import webdataset as wds

        input_cuts = list(cuts)
        out_dir = Path(self.config.output_dir or str(self.ctx.stage_dir / "wds_output"))
        out_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(out_dir / "shard-%05d.tar")
        # A previous run may have written more shards than this one will.
        for stale in out_dir.glob("shard-[0-9][0-9][0-9][0-9][0-9].tar"):
            stale.unlink()

        keys: set[str] = set()
        with wds.ShardWriter(pattern, maxcount=self.config.shard_size) as sink:
            for cut in input_cuts:
                # WebDataset takes everything up to the first dot as the key.
                key = unused_name(cut.id.replace(".", "_"), keys)
                keys.add(key)
                sample: dict[str, object] = {"__key__": key}
                if cut.recording is not None:
                    source = Path(cut.recording.sources[0].source)
                    if spans_whole_file(cut) and source.suffix.lower() == ".wav":
                        sample["audio.wav"] = source.read_bytes()
                    else:
                        sample["audio.wav"] = cut_wav_bytes(cut)
                sample["metadata.json"] = json.dumps(
                    {
                        "id": cut.id,
                        "duration": cut.duration,
                        "text": cut_text(cut),
                    }
                ).encode()
                sink.write(sample)

        return CutSet(input_cuts)
