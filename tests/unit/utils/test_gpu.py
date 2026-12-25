"""GPU detection must not require torch: the [asr] extra does not install it."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace

import pytest
from voxkitchen.utils.gpu import cuda_available


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    cuda_available.cache_clear()
    yield
    cuda_available.cache_clear()


def _hide(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes `import module` raise ImportError


def _ctranslate2(monkeypatch: pytest.MonkeyPatch, gpus: int) -> None:
    monkeypatch.setitem(
        sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: gpus)
    )


def test_torch_decides_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert cuda_available()


def test_without_torch_and_ctranslate2(monkeypatch: pytest.MonkeyPatch) -> None:
    _hide(monkeypatch, "torch")
    _hide(monkeypatch, "ctranslate2")
    assert not cuda_available()


@pytest.mark.parametrize(("gpus", "has_cublas", "expected"), [(0, True, False), (2, True, True)])
def test_ctranslate2_decides_without_torch(
    monkeypatch: pytest.MonkeyPatch, gpus: int, has_cublas: bool, expected: bool
) -> None:
    _hide(monkeypatch, "torch")
    _ctranslate2(monkeypatch, gpus)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: object())
    assert cuda_available() is expected


def test_gpu_without_cublas_uses_the_cpu(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _missing(name: str) -> None:
        raise OSError(name)

    _hide(monkeypatch, "torch")
    _ctranslate2(monkeypatch, 1)
    monkeypatch.setattr(ctypes, "CDLL", _missing)
    assert not cuda_available()
    assert "running on the CPU" in caplog.text


def test_faster_whisper_starts_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: `pip install "voxkitchen[asr]"` failed with "No module named 'torch'"."""
    from voxkitchen.operators.annotate.faster_whisper_asr import (
        FasterWhisperAsrConfig,
        FasterWhisperAsrOperator,
    )

    calls: list[dict[str, object]] = []
    fake = SimpleNamespace(WhisperModel=lambda name, **kw: calls.append(kw))
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    _hide(monkeypatch, "torch")
    _ctranslate2(monkeypatch, 0)
    FasterWhisperAsrOperator(FasterWhisperAsrConfig(), ctx=None).setup()  # type: ignore[arg-type]
    assert calls[0]["device"] == "cpu"
