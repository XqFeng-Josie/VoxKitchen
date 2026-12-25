"""PyannoteDiarize operator: speaker diarization via pyannote.audio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import load_audio_for_cut


def _read_env(key: str, path: str = ".env") -> str | None:
    """Read a single key from a .env file. Returns None if not found."""
    env_file = Path(path)
    if not env_file.exists():
        return None
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip("\"'")
    return None


class PyannoteDiarizeConfig(OperatorConfig):
    model: str = "pyannote/speaker-diarization-3.1"
    min_speakers: int | None = None
    max_speakers: int | None = None
    hf_token: str | None = None  # reads from .env or HF_TOKEN env var


@register_operator
class PyannoteDiarizeOperator(Operator):
    """Add speaker-label Supervisions to each Cut using pyannote.audio.

    Requires accepting the pyannote model user agreement on HuggingFace and
    setting ``HF_TOKEN`` (or passing ``hf_token`` in the config).

    Speakers are named ``<cut id>__SPEAKER_00`` and so on: pyannote compares
    voices only within the cut it is given, so the same number in two cuts
    does not mean the same person.
    """

    name = "pyannote_diarize"
    config_cls = PyannoteDiarizeConfig
    device = "gpu"
    produces_audio = False
    reads_audio_bytes = True
    required_extras: ClassVar[list[str]] = ["diarize"]
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = ["supervisions.speaker"]

    def setup(self) -> None:
        import torch
        from pyannote.audio import Pipeline

        assert isinstance(self.config, PyannoteDiarizeConfig)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve HF token: config arg > env var > .env file
        token = self.config.hf_token or os.environ.get("HF_TOKEN") or _read_env("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token

        # PyTorch 2.6+ defaults weights_only=True which breaks pyannote 3.x.
        # Temporarily allow unsafe loading for pyannote model weights.
        _original_load = torch.load
        torch.load = lambda *a, **kw: _original_load(  # type: ignore[assignment]
            *a, **{**kw, "weights_only": False}
        )
        try:
            self._pipeline = Pipeline.from_pretrained(self.config.model)
        finally:
            torch.load = _original_load  # type: ignore[method-assign]

        if self._pipeline is None:
            # pyannote returns None (instead of raising) when the model is
            # gated and the HF agreement hasn't been accepted. The library
            # prints a hint to stderr first, but it gets buried under the
            # subsequent .to() AttributeError + multiprocessing traceback.
            # Surface a single actionable error that names BOTH gated models
            # (the diarization pipeline depends on segmentation-3.0).
            raise RuntimeError(
                f"pyannote model {self.config.model!r} could not be downloaded. "
                "This usually means the HuggingFace gated-model agreement has "
                "not been accepted, or HF_TOKEN is unset / expired.\n"
                "Steps to fix:\n"
                f"  1. Visit https://hf.co/{self.config.model} and click "
                "'Agree and access repository'.\n"
                "  2. If using speaker-diarization-3.1, also accept: "
                "https://hf.co/pyannote/segmentation-3.0\n"
                "  3. Ensure HF_TOKEN is set (in .env or environment) and re-run."
            )
        self._pipeline.to(self._device)

    def process(self, cuts: CutSet) -> CutSet:
        import torch

        assert isinstance(self.config, PyannoteDiarizeConfig)
        out = []
        for cut in cuts:
            audio, sr = load_audio_for_cut(cut)
            # pyannote expects (channels, samples) as a float32 tensor
            if audio.ndim == 1:
                waveform = torch.from_numpy(audio).unsqueeze(0)
            else:
                waveform = torch.from_numpy(audio.T)
            audio_dict = {"waveform": waveform, "sample_rate": sr}

            diarization_kwargs: dict[str, int] = {}
            if self.config.min_speakers is not None:
                diarization_kwargs["min_speakers"] = self.config.min_speakers
            if self.config.max_speakers is not None:
                diarization_kwargs["max_speakers"] = self.config.max_speakers

            diarization = self._pipeline(audio_dict, **diarization_kwargs)

            new_sups: list[Supervision] = []
            for turn, _, speaker_label in diarization.itertracks(yield_label=True):
                new_sups.append(
                    Supervision(
                        id=f"{cut.id}__{self.ctx.stage_name}_{len(new_sups)}",
                        recording_id=cut.recording_id,
                        start=cut.start + turn.start,
                        duration=turn.end - turn.start,
                        speaker=f"{cut.id}__{speaker_label}",
                    )
                )

            updated = cut.model_copy(update={"supervisions": [*cut.supervisions, *new_sups]})
            out.append(updated)
        return CutSet(out)
