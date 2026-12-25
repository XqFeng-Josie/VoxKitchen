# Fine-tuning Formats

`pack_finetune` writes a finished dataset in the layout a TTS or ASR project reads
for fine-tuning. It runs on a base install.

```yaml
stages:
  # ... segmentation, transcription, filtering ...
  - name: resample
    op: resample
    args: { target_sr: 24000, target_channels: 1 }
  - name: finetune
    op: pack_finetune
    args:
      target: f5-tts
      output_dir: ./output/my_voice
```

Each cut becomes one mono WAV in `output_dir/wavs`. The log ends with the next
command of the project, with your paths filled in.

## Targets

| `target` | Files next to `wavs/` | Row | Audio | Next step in the project |
| --- | --- | --- | --- | --- |
| [`f5-tts`](https://github.com/SWivid/F5-TTS) | `metadata.csv` | <code>path&#124;text</code>, with a header | any rate | `prepare_csv_wavs.py` |
| [`gpt-sovits`](https://github.com/RVC-Boss/GPT-SoVITS) | `train.list` | <code>path&#124;speaker&#124;language&#124;text</code> | any rate | `webui.py`, tab 1A |
| [`qwen3-tts`](https://github.com/QwenLM/Qwen3-TTS) | `train_raw.jsonl`, `ref.wav` | `audio`, `text`, `ref_audio` | 24000 Hz | `prepare_data.py` |
| [`qwen3-asr`](https://github.com/QwenLM/Qwen3-ASR) | `train.jsonl` | `audio`, `text` as `language English<asr_text>...` | any rate | `qwen3_asr_sft.py` |
| [`voxcpm`](https://github.com/OpenBMB/VoxCPM) | `train.jsonl` | `audio`, `text`, `duration` | any rate | `train_voxcpm_finetune.py` |
| [`cosyvoice`](https://github.com/QwenAudio/CosyVoice) | `wav.scp`, `text`, `utt2spk`, `spk2utt`, `instruct` | Kaldi style | 16000 Hz or more | `make_parquet_list.py` |
| [`piper`](https://github.com/OHF-Voice/piper1-gpl) | `metadata.csv` | <code>file&#124;text</code>, or <code>file&#124;speaker&#124;text</code> with several speakers | any rate | `piper_tts.train fit` |
| [`ljspeech`](https://github.com/idiap/coqui-ai-TTS) (Coqui TTS) | `metadata.csv` | <code>id&#124;text&#124;text</code> | 22050 Hz | `formatter="ljspeech"` |

"Any rate" means that the project resamples the files itself. At another rate than
the one shown, or with stereo audio, the operator stops and names the `resample`
stage to add.

## Options

| Option | Meaning |
| --- | --- |
| `target` | Required, one of the names above. |
| `output_dir` | Where to write. Default: `finetune_output` in the stage directory. |
| `speaker`, `language` | Use this value for every row, instead of the labels of the cuts. |
| `train_dir` | Absolute path of `output_dir` on the machine that trains, if it is another one. |

## Cuts that are left out

The log counts them by reason. If none is left, the stage fails.

- Cuts without text or without audio.
- `gpt-sovits` and `ljspeech`: text with a `|`, which these projects cannot quote.
  Run `normalize_text` first to remove tags such as `<|en|>`.
- `gpt-sovits`: any language but Chinese, Japanese, English, Korean and Cantonese.
- `cosyvoice`, and `piper` with several speakers: cuts with no speaker label or with
  more than one speaker.

`qwen3-asr` keeps rows in a language it does not know and marks them `language None`,
as its documentation asks.

## Limits

- **Paths.** All targets but `piper` and `ljspeech` hold absolute paths, so do not
  move the directory afterwards. `vkit docker run` writes the paths of your machine,
  not those inside the container. If you train on another machine, or start the
  container with `docker run` yourself, set `train_dir` to where that directory will
  be, for example `/home/me/project/output/my_voice`.
- **Running again** replaces the previous export. In an `output_dir` of your own,
  files the operator did not write are never touched, so features that a project
  cached from the old audio stay. Delete them, or use a new experiment name in
  GPT-SoVITS and a new `cache_dir` in Piper. The default directory belongs to the
  stage and is emptied completely, so do not train in it.
- **No validation split.** CosyVoice needs one (`--cv_data`): export a second set of
  cuts to another directory.
- **One voice.** `gpt-sovits`, `qwen3-tts` and `ljspeech` learn a single voice. Filter
  the cuts to one speaker first.
- **Clip length.** F5-TTS ignores clips outside 0.3-30 s, GPT-SoVITS outside 0.6-54 s
  and CosyVoice outside 1-30 s. They are written, and the log counts them.
- **Reference audio.** Qwen3-TTS uses one reference clip for all rows. `ref.wav` is a
  copy of the longest clip of up to 10 s. You can replace it with a better 24000 Hz
  recording of the same voice.
- **StyleTTS2** is not supported. It trains on phonemes, and VoxKitchen has no
  operator that writes them.
