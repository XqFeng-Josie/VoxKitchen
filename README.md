<p align="center">
  <img src="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/voxkitchen_banner.png" width="960" alt="VoxKitchen banner">
</p>

<p align="center">
  <strong>Turn raw speech recordings into clean training datasets, and hear what was thrown away.</strong>
</p>

<p align="center">
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/actions/workflows/ci.yml"><img src="https://github.com/XqFeng-Josie/VoxKitchen/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/voxkitchen/"><img src="https://img.shields.io/pypi/v/voxkitchen.svg" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python"></a>
  <a href="https://colab.research.google.com/github/XqFeng-Josie/VoxKitchen/blob/main/examples/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License"></a>
</p>

<p align="center">
  <a href="https://voxkitchen.readthedocs.io">Documentation</a> ·
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/examples.md">Examples</a> ·
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/README.zh-CN.md">简体中文</a>
</p>

VoxKitchen is for people who prepare data for ASR, TTS and speaker models.
You describe the steps in one YAML file: convert, segment, transcribe, diarize,
score, filter, export. VoxKitchen runs them, checkpoints every step, and writes a
training manifest together with a report you can listen to.

## Try it in a minute

```bash
pipx install git+https://github.com/XqFeng-Josie/VoxKitchen     # or: pip install ...
vkit demo
```

<!-- Until 0.4.0 is released: then "pipx install voxkitchen", and remove the note on images below. -->
This installs the current version. The one on PyPI, 0.3.1, does not have the demo yet.

No Docker, no GPU, no model downloads. (Or [run it in Colab](https://colab.research.google.com/github/XqFeng-Josie/VoxKitchen/blob/main/examples/quickstart.ipynb).) The demo takes one clean and one noisy
recording, cuts them into utterances, measures their quality and drops the noisy
one:

```text
stage [1/7] resample   done → 2 cuts out (1.6s)
stage [2/7] vad        done → 7 cuts out (0.0s)
...
stage [6/7] filter     done → 6 cuts out (0.0s)
stage [7/7] pack       done → 6 cuts out (0.0s)

done: 6 clean segments
  report    voxkitchen-demo/work/report.html   (open it in a browser)
  manifest  voxkitchen-demo/work/06_pack/manifest.jsonl
```

The report is a single HTML file with the audio inside, so you can check your
thresholds by ear:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/docs/assets/report-dark.png">
    <img src="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/docs/assets/report-light.png" width="780" alt="Report section with playable kept samples and one dropped sample, each with its duration and SNR">
  </picture>
</p>

Each manifest line points at its audio and at its position in the original
recording. `audio_filepath`, `offset`, `duration` and `text` follow the NeMo
manifest convention:

```json
{"id": "clean__rs16000__vad2", "audio_filepath": "work/02_loudness/derived/clean__rs16000__vad2.wav",
 "offset": 0.0, "duration": 12.54, "text": "", "origin_id": "clean", "start": 26.43, "end": 38.97, "snr": 19.09, "...": "..."}
```

## Use it on your own recordings

```bash
vkit init my-asr --template asr      # also: tts, cleaning, speaker
cd my-asr
cp /path/to/recordings/* data/

vkit validate pipeline.yaml          # checks the YAML and names the image it needs
vkit docker run --tag asr pipeline.yaml
```

A pipeline is a list of operators:

```yaml
version: "0.1"
name: my-asr
work_dir: ./work/${name}-${run_id}

ingest:
  source: dir
  args: { root: ./data, recursive: true }

stages:
  - { name: resample, op: resample, args: { target_sr: 16000, target_channels: 1 } }
  - { name: vad, op: silero_vad }
  - { name: snr, op: snr_estimate }
  - { name: asr, op: faster_whisper_asr, args: { model: large-v3 } }
  - name: filter
    op: quality_score_filter
    args:
      conditions: ["duration > 1", "duration < 30", "metrics.snr > 10"]
  - { name: pack, op: pack_jsonl }
```

- **Interrupted?** `--resume` continues the latest run at the recording where it
  stopped, also in the middle of a stage.
- **More recordings?** Put them into `data/` and use `--resume`: only new and changed
  files are processed.
- **Changed a threshold?** `--resume` again: everything before the changed stage is
  reused.
- **Something looks off?** `vkit inspect trace <cut-id> --in <work-dir>` shows how a
  segment was produced; `vkit inspect errors <work-dir>` lists what failed and why.

## Where it runs

| | How | Good for |
|---|---|---|
| **On your machine** | `vkit run pipeline.yaml` | Resampling, VAD, loudness, SNR and clipping checks, filtering, JSONL and Kaldi export on the base install. Add extras for more, e.g. `pip install "voxkitchen[asr,pack]"`. |
| **In Docker** | `vkit docker run --tag <tag> pipeline.yaml` | ASR, diarization and TTS models, whose dependencies conflict with each other. |

If your machine lacks something a pipeline needs, `vkit run` says so before it
starts and prints both ways to fix it.

| Image tag | Contains | GPU | Download |
|---|---|:---:|---:|
| `slim` | Cleaning, VAD, quality metrics, enhancement, export | no | 1.6 GB |
| `diarize` | `slim` + Pyannote | yes | 7.9 GB |
| `tts` | `slim` + Kokoro, ChatTTS, CosyVoice | yes | 14.6 GB |
| `asr` | `slim` + Faster-Whisper, FunASR, Qwen3-ASR, forced alignment | yes | 14.6 GB |
| `fish-speech` | `slim` + Fish-Speech | yes | 31 GB |
| `latest` | All of the above, for pipelines that mix them | yes | 64 GB |

<sub>Compressed size, models included. `fish-speech` and `latest` are as of 0.3.1.</sub>

**Until 0.4.0 is released**, the published images are version 0.3.1. They are larger,
and new features such as `pack_finetune` and `transcript_glob` do not work in them.
Build a current image with
`git clone https://github.com/XqFeng-Josie/VoxKitchen && cd VoxKitchen && vkit docker build slim`,
then run pipelines with `vkit docker run --image voxkitchen:slim pipeline.yaml`.

## What you can build

| Goal | Start with | Image |
|---|---|---|
| Clean and filter raw speech | `vkit init my-cleaning --template cleaning` | `slim` |
| ASR training data | `vkit init my-asr --template asr` | `asr` |
| TTS training data | `vkit init my-tts --template tts` | `asr` |
| Podcasts or meetings to single-speaker TTS clips | [`podcast-to-tts.yaml`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/examples/pipelines/podcast-to-tts.yaml) | `latest` |
| Audio that already has subtitles or transcripts | [`existing-transcripts.yaml`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/examples/pipelines/existing-transcripts.yaml) | `slim` |
| Input files for F5-TTS, GPT-SoVITS, Qwen3-TTS, ... | [`pack_finetune`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/guides/finetuning-formats.md) as the last stage | any |
| Speaker and language analysis | `vkit init my-speakers --template speaker` | `latest` |
| Speech in a built-in voice | [Speaker TTS tutorial](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/tutorials/tts-speaker.md) | `tts` |
| Speech in a cloned voice | [Voice cloning tutorial](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/tutorials/tts-voice-cloning.md) | `tts`, `fish-speech` |

[55 operators](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/operators.md)
cover audio conversion, segmentation, augmentation, annotation, quality metrics,
synthesis and export to JSONL, HuggingFace Datasets, WebDataset, Parquet, Kaldi,
Lhotse and eight fine-tuning projects.
[13 dataset recipes](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/recipes.md)
(LibriSpeech, AISHELL, LibriTTS, FLEURS, ...) read public corpora and download most of
them.
Your own operators plug in through a
[Python entry point](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/guides/operator-plugins.md).

## When something else fits better

- **[Lhotse](https://github.com/lhotse-speech/lhotse)** if you want a Python library
  for representing corpora and sampling batches during training. VoxKitchen prepares
  the data; it is not a dataloader.
- **[NeMo Speech Data Processor](https://github.com/NVIDIA/NeMo-speech-data-processor)**
  if you already work inside NVIDIA NeMo or need its ready-made corpus configs.
- **[Data-Juicer](https://github.com/datajuicer/data-juicer)** if you process text,
  images and video too, or need a cluster. VoxKitchen runs on one machine, with
  several CPU workers and GPUs.

## Documentation

[Getting started](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/getting-started.md) ·
[Pipeline YAML](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/pipeline-yaml.md) ·
[CLI](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/cli.md) ·
[Operators](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/operators.md) ·
[Dataset catalog](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/datasets/index.md) ·
[Architecture](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/architecture.md) ·
[Building images](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/docker-build.md)

Coding agents can use the skill in
[`skill/`](https://github.com/XqFeng-Josie/VoxKitchen/tree/main/skill) to design and
debug pipelines.

## Contributing

Bug reports, operators and dataset recipes are welcome. The test suite needs no GPU
and no Docker: see
[CONTRIBUTING.md](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/CONTRIBUTING.md).

## Citation and license

Cite VoxKitchen with
[`CITATION.cff`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/CITATION.cff)
("Cite this repository" on GitHub). Apache 2.0, see
[LICENSE](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/LICENSE).
