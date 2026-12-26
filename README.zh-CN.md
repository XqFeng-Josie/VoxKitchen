<p align="center">
  <img src="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/voxkitchen_banner.png" width="960" alt="VoxKitchen banner">
</p>

<p align="center">
  <strong>把原始语音录音变成干净的训练数据集，并且能听到哪些被丢掉了。</strong>
</p>

<p align="center">
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/actions/workflows/ci.yml"><img src="https://github.com/XqFeng-Josie/VoxKitchen/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/voxkitchen/"><img src="https://img.shields.io/pypi/v/voxkitchen.svg" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python"></a>
  <a href="https://colab.research.google.com/github/XqFeng-Josie/VoxKitchen/blob/main/examples/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="在 Colab 中打开"></a>
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License"></a>
</p>

<p align="center">
  <a href="https://voxkitchen.readthedocs.io">文档</a> ·
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/examples.md">示例</a> ·
  <a href="https://github.com/XqFeng-Josie/VoxKitchen/blob/main/README.md">English</a>
</p>

VoxKitchen 面向为 ASR、TTS 和说话人模型准备数据的人。你在一份 YAML 里写清楚步骤：
转换、切分、转写、说话人分离、打分、过滤、导出。VoxKitchen 负责执行，每一步都落盘
checkpoint，最后产出训练用的 manifest 和一份可以直接试听的报告。

## 一分钟试用

```bash
pipx install git+https://github.com/XqFeng-Josie/VoxKitchen     # 或：pip install ...
vkit demo
```

<!-- 0.4.0 发布后改回 "pipx install voxkitchen"，并删除下面关于镜像的说明。 -->
这样安装的是当前版本。PyPI 上的 0.3.1 还没有 demo。

不需要 Docker、GPU，也不用下载模型（也可以[直接在 Colab 里运行](https://colab.research.google.com/github/XqFeng-Josie/VoxKitchen/blob/main/examples/quickstart.ipynb)）。demo 会拿一段干净录音和一段带噪录音，切成短句，
测量质量，然后丢掉带噪的那段：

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

报告是单个 HTML 文件，音频内嵌在里面，阈值设得对不对，听一下就知道：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/docs/assets/report-dark.png">
    <img src="https://raw.githubusercontent.com/XqFeng-Josie/VoxKitchen/main/docs/assets/report-light.png" width="780" alt="报告片段：可播放的保留样本和一条被丢弃的样本，各自标有时长和信噪比">
  </picture>
</p>

manifest 的每一行都指向对应的音频，并记录它在原始录音中的位置。`audio_filepath`、
`offset`、`duration`、`text` 与 NeMo manifest 的约定一致：

```json
{"id": "clean__rs16000__vad2", "audio_filepath": "work/02_loudness/derived/clean__rs16000__vad2.wav",
 "offset": 0.0, "duration": 12.54, "text": "", "origin_id": "clean", "start": 26.43, "end": 38.97, "snr": 19.09, "...": "..."}
```

## 处理自己的录音

```bash
vkit init my-asr --template asr      # 另有 tts、cleaning、speaker
cd my-asr
cp /path/to/recordings/* data/

vkit validate pipeline.yaml          # 检查 YAML，并告诉你需要哪个镜像
vkit docker run --tag asr pipeline.yaml
```

流水线就是一串算子：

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

- **中途断了？** `--resume` 从最近一次运行停下的那条录音继续，stage 做到一半也可以。
- **又有新录音？** 放进 `data/` 再用 `--resume`：只处理新增和改过的文件。
- **改了阈值？** 同样用 `--resume`：改动的 stage 之前的结果全部复用。
- **结果不对劲？** `vkit inspect trace <cut-id> --in <work-dir>` 查看某个片段是怎么来的；
  `vkit inspect errors <work-dir>` 列出失败的片段和原因。

## 在哪里运行

| | 命令 | 适合 |
|---|---|---|
| **本机** | `vkit run pipeline.yaml` | 基础安装即可完成重采样、VAD、响度、信噪比与削波检测、过滤、JSONL 和 Kaldi 导出。需要更多时安装 extras，例如 `pip install "voxkitchen[asr,pack]"`。 |
| **Docker** | `vkit docker run --tag <tag> pipeline.yaml` | ASR、说话人分离和 TTS 模型，它们的依赖互相冲突。 |

如果本机缺少流水线需要的依赖，`vkit run` 会在开始之前指出，并给出两种解决办法。

| 镜像 tag | 内容 | GPU | 下载大小 |
|---|---|:---:|---:|
| `slim` | 清洗、VAD、质量指标、增强、导出 | 否 | 1.6 GB |
| `diarize` | `slim` + Pyannote | 是 | 7.9 GB |
| `tts` | `slim` + Kokoro、ChatTTS、CosyVoice | 是 | 14.6 GB |
| `asr` | `slim` + Faster-Whisper、FunASR、Qwen3-ASR、强制对齐 | 是 | 14.6 GB |
| `fish-speech` | `slim` + Fish-Speech | 是 | 31 GB |
| `latest` | 以上全部，用于混合多类模型的流水线 | 是 | 64 GB |

<sub>均为压缩后大小，已包含模型。`fish-speech` 和 `latest` 为 0.3.1 的数据。</sub>

**0.4.0 发布之前**，线上的镜像仍是 0.3.1：体积更大，也不支持 `pack_finetune`、
`transcript_glob` 等新功能。可以自己构建当前版本：
`git clone https://github.com/XqFeng-Josie/VoxKitchen && cd VoxKitchen && vkit docker build slim`，
然后用 `vkit docker run --image voxkitchen:slim pipeline.yaml` 运行。

## 能做什么

| 目标 | 从这里开始 | 镜像 |
|---|---|---|
| 清洗、过滤原始语音 | `vkit init my-cleaning --template cleaning` | `slim` |
| ASR 训练数据 | `vkit init my-asr --template asr` | `asr` |
| TTS 训练数据 | `vkit init my-tts --template tts` | `asr` |
| 播客、会议录音切成单说话人 TTS 片段 | [`podcast-to-tts.yaml`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/examples/pipelines/podcast-to-tts.yaml) | `latest` |
| 已经有字幕或文本的录音 | [`existing-transcripts.yaml`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/examples/pipelines/existing-transcripts.yaml) | `slim` |
| F5-TTS、GPT-SoVITS、Qwen3-TTS 等项目的微调数据 | 最后一个 stage 用 [`pack_finetune`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/guides/finetuning-formats.md) | 任意 |
| 说话人与语种分析 | `vkit init my-speakers --template speaker` | `latest` |
| 用内置音色合成语音 | [Speaker TTS 教程](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/tutorials/tts-speaker.md) | `tts` |
| 用克隆音色合成语音 | [声音克隆教程](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/tutorials/tts-voice-cloning.md) | `tts`、`fish-speech` |

[55 个算子](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/operators.md)
覆盖音频转换、切分、增广、标注、质量指标、合成，以及导出到 JSONL、HuggingFace
Datasets、WebDataset、Parquet、Kaldi、Lhotse 和 8 个微调项目的数据格式。
[13 个数据集 recipe](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/recipes.md)
（LibriSpeech、AISHELL、LibriTTS、FLEURS 等）可以直接接入公开语料，其中大多数支持自动下载。你自己的算子可以通过
[Python entry point](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/guides/operator-plugins.md)
接入。

## 什么时候别的工具更合适

- **[Lhotse](https://github.com/lhotse-speech/lhotse)**：你需要一个 Python 库来表示语料，
  并在训练时采样 batch。VoxKitchen 负责准备数据，不是 dataloader。
- **[NeMo Speech Data Processor](https://github.com/NVIDIA/NeMo-speech-data-processor)**：
  你本来就在用 NVIDIA NeMo，或者需要它现成的语料配置。
- **[Data-Juicer](https://github.com/datajuicer/data-juicer)**：你还要处理文本、图像和视频，
  或者需要集群。VoxKitchen 只在单机上运行，可使用多个 CPU 进程和多张 GPU。

## 文档

[快速上手](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/getting-started.md) ·
[Pipeline YAML](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/pipeline-yaml.md) ·
[命令行](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/cli.md) ·
[算子](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/reference/operators.md) ·
[数据集目录](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/datasets/index.md) ·
[架构](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/architecture.md) ·
[构建镜像](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/docs/docker-build.md)（均为英文）

编程 agent 可以使用 [`skill/`](https://github.com/XqFeng-Josie/VoxKitchen/tree/main/skill)
里的 skill 来设计和调试流水线。

## 参与贡献

欢迎提交 bug、算子和数据集 recipe。测试不需要 GPU，也不需要 Docker，详见
[CONTRIBUTING.md](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/CONTRIBUTING.md)。

## 引用与许可证

引用请使用
[`CITATION.cff`](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/CITATION.cff)
（GitHub 页面上的 “Cite this repository”）。许可证为 Apache 2.0，见
[LICENSE](https://github.com/XqFeng-Josie/VoxKitchen/blob/main/LICENSE)。
