"""Neural audio codec tokenization operator.

Encode audio into discrete token sequences using EnCodec or DAC.
Tokens are stored in ``cut.custom["codec_tokens"]`` as a list of
lists (one per codebook layer).

Used for codec-LM TTS training (VALL-E, CosyVoice, Fish-Speech, etc.).
"""

from __future__ import annotations

from typing import Any, ClassVar

from voxkitchen.operators.annotate._common import load_mono
from voxkitchen.operators.base import Operator, OperatorConfig
from voxkitchen.operators.registry import register_operator
from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet


class CodecTokenizeConfig(OperatorConfig):
    backend: str = "encodec"  # "encodec" or "dac"
    bandwidth: float = 6.0  # target bandwidth in kbps (encodec only)
    model: str = "encodec_24khz"  # model variant


@register_operator
class CodecTokenizeOperator(Operator):
    """Encode audio into discrete codec tokens (EnCodec / DAC).

    Multi-channel audio is reduced to its first channel.
    """

    name = "codec_tokenize"
    config_cls = CodecTokenizeConfig
    device = "gpu"
    produces_audio = False
    reads_audio_bytes = True
    required_extras = ["codec"]
    reads: ClassVar[list[str]] = ["audio"]
    writes: ClassVar[list[str]] = [
        "custom.codec_tokens",
        "custom.codec_backend",
        "custom.codec_sr",
        "custom.codec_n_codebooks",
    ]

    _model: Any
    _codec_sr: int

    def setup(self) -> None:
        assert isinstance(self.config, CodecTokenizeConfig)
        if self.config.backend == "encodec":
            self._setup_encodec()
        elif self.config.backend == "dac":
            self._setup_dac()
        else:
            raise ValueError(
                f"unknown codec backend: {self.config.backend!r}, use 'encodec' or 'dac'"
            )

    def _setup_encodec(self) -> None:
        from encodec.model import EncodecModel

        assert isinstance(self.config, CodecTokenizeConfig)
        if self.config.model == "encodec_48khz":
            self._model = EncodecModel.encodec_model_48khz()
            self._codec_sr = 48000
        elif self.config.model == "encodec_24khz":
            self._model = EncodecModel.encodec_model_24khz()
            self._codec_sr = 24000
        else:
            raise ValueError(
                f"unknown encodec model: {self.config.model!r}, "
                "use 'encodec_24khz' or 'encodec_48khz'"
            )
        self._model.set_target_bandwidth(self.config.bandwidth)
        self._model.eval()

    def _setup_dac(self) -> None:
        import dac

        self._model = dac.DAC.load(dac.utils.download(model_type="44khz"))
        self._codec_sr = 44100
        self._model.eval()

    def process(self, cuts: CutSet) -> CutSet:
        assert isinstance(self.config, CodecTokenizeConfig)
        if self.config.backend == "encodec":
            return self._process_encodec(cuts)
        return self._process_dac(cuts)

    def _process_encodec(self, cuts: CutSet) -> CutSet:
        import torch

        out_cuts: list[Cut] = []
        for cut in cuts:
            audio, _sr = load_mono(cut, self._codec_sr)

            with torch.no_grad():
                # [batch, channels, samples]; the 48 kHz model is stereo
                wav = torch.from_numpy(audio).expand(1, self._model.channels, -1)
                encoded = self._model.encode(wav)
                # encodec's EncodedFrame is `Tuple[Tensor, Optional[Tensor]]`
                # (codes, scale) — a plain tuple, NOT a namedtuple, so use [0].
                codes = torch.cat([frame[0] for frame in encoded], dim=-1)
                tokens: list[list[int]] = codes.squeeze(0).tolist()

            custom = dict(cut.custom) if cut.custom else {}
            custom["codec_tokens"] = tokens
            custom["codec_backend"] = "encodec"
            custom["codec_sr"] = self._codec_sr
            custom["codec_n_codebooks"] = len(tokens)
            out_cuts.append(cut.model_copy(update={"custom": custom}))
        return CutSet(out_cuts)

    def _process_dac(self, cuts: CutSet) -> CutSet:
        import torch

        out_cuts: list[Cut] = []
        for cut in cuts:
            audio, _sr = load_mono(cut, self._codec_sr)

            with torch.no_grad():
                wav = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
                x = self._model.preprocess(wav, self._codec_sr)
                z, codes, latents, _, _ = self._model.encode(x)
                tokens: list[list[int]] = codes.squeeze(0).tolist()

            custom = dict(cut.custom) if cut.custom else {}
            custom["codec_tokens"] = tokens
            custom["codec_backend"] = "dac"
            custom["codec_sr"] = self._codec_sr
            custom["codec_n_codebooks"] = len(tokens)
            out_cuts.append(cut.model_copy(update={"custom": custom}))
        return CutSet(out_cuts)

    def teardown(self) -> None:
        self._model = None
