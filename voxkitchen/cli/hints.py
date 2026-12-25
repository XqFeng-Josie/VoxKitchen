"""Shared CLI hint helpers."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path

from rich import print as rprint

from voxkitchen.runtime.env_resolver import (
    EXTRA_TO_ENV,
    EnvResolutionError,
    current_env,
    resolve_env,
)

OPERATOR_EXTRAS_HINTS: dict[str, str] = {
    "faster_whisper_asr": "asr",
    "whisperx_asr": "asr",
    "whisper_openai_asr": "whisper",
    "whisper_langid": "whisper",
    "paraformer_asr": "funasr",
    "sensevoice_asr": "funasr",
    "emotion_recognize": "funasr",
    "wenet_asr": "wenet",
    "qwen3_asr": "align",
    "forced_align": "align",
    "pyannote_diarize": "diarize",
    "speechbrain_langid": "classify",
    "speaker_embed": "classify",
    "speech_enhance": "enhance",
    "codec_tokenize": "codec",
    "silero_vad": "segment",
    "webrtc_vad": "segment",
    "silence_split": "segment",
    "speed_perturb": "audio",
    "pitch_stats": "pitch",
    "dnsmos_score": "dnsmos",
    "utmos_score": "dnsmos",
    "audio_fingerprint_dedup": "quality",
    "pack_huggingface": "pack",
    "pack_webdataset": "pack",
    "pack_parquet": "pack",
    "tts_kokoro": "tts-kokoro",
    "tts_chattts": "tts-chattts",
    "tts_cosyvoice": "tts-cosyvoice",
    "tts_fish_speech": "tts-fish-speech",
}


# Import names an operator needs at runtime beyond the base install. A tuple
# means any one of them is enough. Lets `vkit run` tell users up front what is
# missing instead of failing with ModuleNotFoundError halfway through a run.
OPERATOR_MODULES: dict[str, list[str | tuple[str, ...]]] = {
    "audio_fingerprint_dedup": ["librosa", "simhash"],
    "bandwidth_estimate": ["torch"],
    "codec_tokenize": ["torch", ("encodec", "dac")],
    "dnsmos_score": ["speechmos", "onnxruntime"],
    "emotion_recognize": ["funasr", "torch"],
    "faster_whisper_asr": ["faster_whisper"],
    "forced_align": ["qwen_asr"],
    "gender_classify": [("librosa", "speechbrain", "inaSpeechSegmenter")],
    "mel_extract": [("torchaudio", "librosa")],
    "pack_huggingface": ["datasets"],
    "pack_parquet": ["pyarrow"],
    "pack_webdataset": ["webdataset"],
    "paraformer_asr": ["funasr", "torch"],
    "pitch_stats": ["pyworld"],
    "pyannote_diarize": ["pyannote"],
    "qwen3_asr": ["qwen_asr"],
    "sensevoice_asr": ["funasr", "torch"],
    "silence_split": ["librosa"],
    "silero_vad": ["silero_vad"],
    "speaker_embed": [("wespeaker", "speechbrain")],
    "speech_enhance": ["df", "torch"],
    "speechbrain_langid": ["speechbrain"],
    "speed_perturb": ["torch", "torchaudio"],
    "tts_chattts": ["ChatTTS"],
    "tts_cosyvoice": ["cosyvoice"],
    "tts_fish_speech": ["fish_speech"],
    "tts_kokoro": ["kokoro"],
    "utmos_score": ["torch"],
    "webrtc_vad": ["webrtcvad"],
    "wenet_asr": ["wenet"],
    "whisper_langid": [("whisper", "faster_whisper")],
    "whisper_openai_asr": ["whisper"],
    "whisperx_asr": [("whisperx", "faster_whisper")],
}

# Extras for operators whose class declares none (a pure-Python fallback or a
# base-install method exists) but which still need one of these packages.
_UNDECLARED_EXTRAS: dict[str, str] = {
    "bandwidth_estimate": "audio",
    "gender_classify": "segment",
    "mel_extract": "segment",
}

# Installed from git inside the images, so there is no pip extra to suggest.
_DOCKER_ONLY_EXTRAS = frozenset({"wenet", "tts-fish-speech", "tts-cosyvoice"})


# Where the top-level package imports lazily and says nothing about the parts
# that the operators use.
_DEEP_IMPORTS: dict[str, list[str]] = {
    "cosyvoice": ["cosyvoice.cli.cosyvoice", "cosyvoice.dataset.processor"],
    "df": ["df.enhance"],
    "encodec": ["encodec.model"],
    "fish_speech": ["fish_speech.inference_engine"],
    "pyannote": ["pyannote.audio"],
    "speechbrain": ["speechbrain.inference.classifiers", "speechbrain.inference.speaker"],
}


def import_errors(op_name: str) -> list[str]:
    """Import the packages ``op_name`` needs and return what goes wrong.

    Unlike :func:`missing_modules` this also finds packages that are installed but
    do not work together. It is slow: some of them take seconds to import.
    """
    errors: list[str] = []
    for requirement in OPERATOR_MODULES.get(op_name, []):
        options = (requirement,) if isinstance(requirement, str) else requirement
        failures = []
        for option in options:
            try:
                for module in _DEEP_IMPORTS.get(option, [option]):
                    importlib.import_module(module)
                break
            except Exception as exc:
                failures.append(f"{option}: {type(exc).__name__}: {exc}")
        else:
            errors.append(" / ".join(failures))
    return errors


def missing_modules(op_name: str) -> list[str]:
    """Return the import names ``op_name`` needs that this Python cannot find."""
    missing: list[str] = []
    for requirement in OPERATOR_MODULES.get(op_name, []):
        options = (requirement,) if isinstance(requirement, str) else requirement
        if not any(importlib.util.find_spec(option) for option in options):
            missing.append(" or ".join(options))
    return missing


def local_requirements_report(op_names: list[str], pipeline: str, docker_tag: str) -> str | None:
    """Explain how to run ``op_names`` when this environment lacks dependencies.

    Returns None when everything needed is importable. Operators that dispatch
    to another environment (multi-env Docker images) are not checked here.
    """
    here = current_env()
    lines: list[str] = []
    extras: set[str] = set()
    docker_only = False
    for op_name in dict.fromkeys(op_names):
        try:
            if resolve_env(op_name) != here:
                continue
        except EnvResolutionError:
            continue  # unknown operator: reported by validation, not here
        missing = missing_modules(op_name)
        if not missing:
            continue
        extra = _UNDECLARED_EXTRAS.get(op_name) or OPERATOR_EXTRAS_HINTS.get(op_name, "")
        if extra in _DOCKER_ONLY_EXTRAS or not extra:
            docker_only = True
        else:
            extras.add(extra)
        lines.append(f"  {op_name}: needs {', '.join(missing)}")
    if not lines:
        return None

    report = ["this Python environment is missing dependencies for:", *lines, ""]
    report += ["Run it in Docker, with nothing else to install:"]
    report += [f"  vkit docker run --tag {docker_tag} {pipeline}"]
    if not docker_only:
        report += ["or install the dependencies here:"]
        report += [f'  pip install "voxkitchen[{",".join(sorted(extras))}]"']
    return "\n".join(report)


def lookup_extras_hint(op_name: str) -> tuple[str, str]:
    """Return ``(extras, Docker runtime hint)`` for a likely missing operator."""
    extras = OPERATOR_EXTRAS_HINTS.get(op_name, "")
    if not extras:
        return ("", "")
    tag = docker_tag_for_extras(extras)
    if tag is None:
        return (extras, f"use a VoxKitchen Docker image that includes {extras!r}")
    return (extras, f"vkit docker run --tag {tag} <yaml>")


def docker_tag_for_extras(extras: str) -> str | None:
    """Return the smallest published Docker tag that should contain an extras group."""
    env = EXTRA_TO_ENV.get(extras)
    if env is None:
        return None
    return docker_tag_for_env(env)


def docker_tag_for_env(env: str) -> str:
    """Return the published Docker tag for a runtime env name."""
    return "slim" if env == "core" else env


def recommend_docker_tag(required_extras_by_stage: list[list[str]]) -> str:
    """Return the smallest Docker tag that should run all pipeline stages.

    Core-only pipelines use ``slim``. A pipeline that combines core stages
    with exactly one specialized runtime uses that runtime tag. Pipelines
    spanning multiple specialized runtimes need ``latest``.
    """
    envs: set[str] = set()
    unknown = False
    for extras in required_extras_by_stage:
        if not extras:
            envs.add("core")
            continue
        for extra in extras:
            env = EXTRA_TO_ENV.get(extra)
            if env is None:
                unknown = True
            else:
                envs.add(env)

    if unknown:
        return "latest"

    specialized = sorted(envs - {"core"})
    if not specialized:
        return "slim"
    if len(specialized) == 1:
        return docker_tag_for_env(specialized[0])
    return "latest"


def format_recommended_image_hint(tag: str, pipeline: str = "<yaml>") -> str:
    """Build a concise user-facing image recommendation."""
    return (
        f"recommended image: {tag}\n"
        f"  pull: vkit docker pull --tag {tag}\n"
        f"  run:  vkit docker run --tag {tag} {pipeline}"
    )


def format_missing_operator_hint(op_name: str) -> str | None:
    """Build a user-facing recovery hint for an operator that is not importable."""
    extras, runtime_hint = lookup_extras_hint(op_name)
    if not extras:
        return None
    return f"try: {runtime_hint}"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def is_managed_runtime() -> bool:
    """Return True when the current process is running inside a VoxKitchen runtime.

    The host ``vkit`` launcher is intended to dispatch into Docker via
    ``vkit docker run`` rather than execute operator code in-process. A few
    subcommands (``download``, ``ingest --source recipe``) are
    container-side entrypoints — they assume operator/recipe dependencies are
    available in the current Python env. Calling them from a bare ``pipx``
    install on the host typically fails as soon as a missing dep is hit. We
    treat the following as evidence the caller really is inside a managed
    runtime and silence the warning:

    1. ``VKIT_ALLOW_LOCAL_RUN`` explicitly opts out of the warning.
    2. ``VKIT_ENV`` is set (the Dockerfile sets it on every env's interpreter).
    3. ``/opt/voxkitchen/op_env_map.json`` or ``/opt/voxkitchen/envs`` exists
       — both are baked into the published images.
    """
    if _env_truthy("VKIT_ALLOW_LOCAL_RUN"):
        return True
    if os.environ.get("VKIT_ENV", "").strip():
        return True
    return (
        Path("/opt/voxkitchen/op_env_map.json").is_file() or Path("/opt/voxkitchen/envs").is_dir()
    )


def warn_if_unmanaged_runtime(*, command: str, recommended: str) -> None:
    """Emit a yellow warning when a container-side entrypoint runs on the host.

    ``command`` is the bare subcommand name (e.g. ``"download"``) that
    triggered the warning; ``recommended`` is the supported alternative the
    user should reach for (e.g. ``"vkit docker download <recipe>"``). No-op
    inside a managed runtime, see :func:`is_managed_runtime`.
    """
    if is_managed_runtime():
        return
    rprint(
        f"[yellow]warning:[/yellow] `vkit {command}` executes in the current Python "
        "environment and is intended for VoxKitchen Docker runtimes. "
        f"Use `{recommended}` for supported execution. "
        "Set VKIT_ALLOW_LOCAL_RUN=1 to silence this warning."
    )
