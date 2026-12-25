"""Find out whether a usable NVIDIA GPU is present, with or without torch."""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
from functools import lru_cache

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    """True if models can run on CUDA in this environment.

    faster-whisper runs on CTranslate2 and does not install torch, so torch
    alone cannot answer this. CTranslate2 needs NVIDIA's cuBLAS, which its wheel
    does not contain; without it every transcription fails, so that case counts
    as "no GPU" and is reported.
    """
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        pass
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() == 0:
            return False
    except ImportError:
        return False
    try:
        ctypes.CDLL("libcublas.so.12")
    except OSError:
        # Workers ask again; the main process has already told the user.
        level = logging.DEBUG if multiprocessing.parent_process() else logging.WARNING
        logger.log(
            level,
            "a GPU is present, but the CUDA 12 libraries that faster-whisper needs are not "
            "installed: running on the CPU. Installing torch provides them.",
        )
        return False
    return True
