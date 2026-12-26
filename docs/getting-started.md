# Getting Started

## Install

```bash
pipx install git+https://github.com/XqFeng-Josie/VoxKitchen   # isolated from your other packages
# or
pip install git+https://github.com/XqFeng-Josie/VoxKitchen
```

This installs the current version. Until 0.4.0 is released, the version on PyPI is 0.3.1,
which lacks much of what this documentation describes, for example `vkit demo`.

Python 3.10 or newer is all you need. The base install is small and contains no
torch, ASR or TTS packages.

## Run The Demo

```bash
vkit demo
```

This creates `./voxkitchen-demo` with two short recordings (one of them noisy) and
a pipeline, and runs it on your machine. Open `voxkitchen-demo/work/report.html` to
listen to the segments that were kept and the one that was dropped.

To try it on your own audio, copy files into `voxkitchen-demo/data/` and run:

```bash
cd voxkitchen-demo
vkit run pipeline.yaml --resume-from resample
```

## Choose Where To Run

**On your machine**, with `vkit run`. The base install covers resampling, VAD
(`webrtc_vad`), loudness, SNR and clipping checks, filtering, and JSONL and Kaldi
export. More operators need extras, for example
`pip install "voxkitchen[asr,pack]"`. If something is missing, `vkit run` lists it
before starting.

**In Docker**, with `vkit docker run`. ASR, diarization and TTS models have
dependencies that conflict with each other, so the prebuilt images keep them in
separate environments and include the models. Pick the smallest image that contains
your operators:

| Tag | Use when | Download |
|---|---|---:|
| `slim` | CPU-friendly cleaning, VAD, quality metrics, packing | 1.6 GB |
| `diarize` | Pyannote speaker diarization | 7.9 GB |
| `tts` | Kokoro, ChatTTS, CosyVoice | 14.6 GB |
| `asr` | Faster-Whisper, FunASR, Qwen3-ASR, forced alignment | 14.6 GB |
| `fish-speech` | Fish-Speech isolated runtime | 31 GB |
| `latest` | Mixed pipelines across ASR, diarization, TTS, Fish-Speech, and core operators | 64 GB |

Until 0.4.0 is released, the published images are version 0.3.1. For the current version,
build an image in a clone of the repository with `vkit docker build slim` and run it with
`vkit docker run --image voxkitchen:slim pipeline.yaml`.

`vkit validate pipeline.yaml` prints the image a pipeline needs. To check that
Docker works, run the demo that ships inside the images:

```bash
vkit docker pull --tag slim
vkit docker run --tag slim examples/pipelines/demo-no-asr.yaml
vkit inspect run ./work/demo-no-asr
```

Command flags and tag behavior are listed in the [CLI reference](reference/cli.md).

## Create Your First Project

Use a template, put audio under `data/`, validate the plan, then run in
Docker.

```bash
vkit init my-project --template asr
cd my-project

cp /path/to/your/audio/*.wav data/

vkit docker run --tag asr pipeline.yaml --dry-run
vkit docker run --tag asr pipeline.yaml
vkit inspect run work/
```

If a run is interrupted, add `--resume` to continue it. Also use `--resume` after you
have added recordings or edited the pipeline: finished work is reused. See
[Resume](reference/pipeline-yaml.md#resume).

Available templates:

| Template | Use case | Suggested image |
|---|---|---|
| `cleaning` | Quality metrics, dedup, filtering | `slim` |
| `asr` | VAD, augmentation, ASR labeling, packing | `asr` |
| `speaker` | Diarization, embeddings, language/gender labels | `latest` |
| `tts` | Denoise, segment, transcribe, align, pack | `asr` |

See all templates:

```bash
vkit init --list-templates
```

## Inspect Results

```bash
vkit inspect run work/
vkit inspect cuts <work_dir>/<stage>/cuts.jsonl.gz
vkit inspect errors work/
```

`vkit docker run` writes run artifacts under `./work` and exported datasets
under `./output` with your host user ID. It also mounts `./data`
automatically when that directory exists.

## Download A Dataset

Dataset download also runs through Docker, so recipe dependencies stay inside
the runtime image and data lands under your project's `./data` directory.

```bash
vkit init ls-project --template asr
cd ls-project
vkit docker download --tag slim librispeech --root ./data/librispeech --subsets dev-clean
# Edit pipeline.yaml: set ingest.args.root to ./data/librispeech
vkit docker run --tag asr pipeline.yaml
```

Run `vkit recipes` to list every available dataset along with its
compressed download size — 13 recipes ship today, covering English /
Chinese ASR (`librispeech`, `aishell`), multi-speaker TTS
(`libritts`, `ljspeech`, `aishell3`), Chinese speaker recognition
(`cnceleb`), multilingual eval (`fleurs`), augmentation (`musan`),
plus `commonvoice` (manual download). See
[Dataset Catalog](datasets/index.md) for per-recipe subset
details.

## Configuration

Some operators require API tokens. Put them in `./.env`; `vkit docker run`
passes that file into the container automatically.

```bash
echo 'HF_TOKEN=hf_...' > .env
```

| Variable | Required by | Notes |
|---|---|---|
| `HF_TOKEN` | `pyannote_diarize` | Accept the pyannote model agreement on HuggingFace first. |

## Next Steps

- [TTS Training Data](tutorials/tts-training-data.md)
- [Speaker TTS](tutorials/tts-speaker.md) · [Voice Cloning & TTS](tutorials/tts-voice-cloning.md)
- [ASR Tutorial](tutorials/asr-training-data.md)
- [Data Cleaning Tutorial](tutorials/data-cleaning.md)
- [Operators Reference](reference/operators.md)
- [Pipeline YAML](reference/pipeline-yaml.md)
- [Data Protocol](concepts/data-protocol.md)
