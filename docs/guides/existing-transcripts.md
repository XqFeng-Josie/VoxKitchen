# Existing Transcripts

If you already have the text of your audio, you do not need ASR. Put each text or
subtitle file next to its audio file:

```text
data/
  talk.mp3
  talk.srt
  interview.wav
  interview.srt
```

This pipeline turns the folder into training data for F5-TTS. It is also in
`examples/pipelines/existing-transcripts.yaml` and runs on a base install.

```yaml
version: "0.1"
name: existing-transcripts
work_dir: ./work/${name}-${run_id}

ingest:
  source: dir
  args:
    root: ./data
    transcript_glob: "*.srt"       # or "*.vtt", "*.txt", "*.lab"

stages:
  - name: length
    op: duration_filter
    args: { min_duration: 1.0, max_duration: 30.0 }
  - name: mono
    op: resample
    args: { target_sr: 24000, target_channels: 1 }
  - name: finetune
    op: pack_finetune
    args: { target: f5-tts, output_dir: ./output/my_voice }
```

## What is read

| File | Result |
| --- | --- |
| `.srt`, `.vtt` | One cut per subtitle, with its time and text. The cuts are called `talk__cue0001`, `talk__cue0002` and so on, by position in the file. |
| Any other, such as `.txt` or `.lab` | One cut for the recording. The whole file is its text. |

- **Names.** `talk.mp3` belongs to `talk.srt`, or to `talk.en.srt` if there is no
  `talk.srt`. With subtitles in several languages, name one: `"*.en.srt"`. If a
  folder holds one audio file and one matching text file, their names do not matter.
- **Other folders.** The pattern starts at the folder of the audio file. For audio in
  `wavs/` and text in `txt/`, write `"../txt/*.txt"`.
- **Encoding.** UTF-8. Any other encoding stops the run with the name of the file.
- **Markup** such as `<i>` or `{\an8}` is removed. A WebVTT voice tag `<v Ann>`
  becomes the speaker, unless the subtitle has several.
- **Recordings without text** stay in, and the log counts them. `pack_finetune`
  leaves them out, the other exporters write an empty text.
- **Subtitles after the end of the audio** are dropped, and the log counts them. If
  there are many, the subtitles belong to another version of the recording.

The files do not say which language or speaker it is. Where a target of
`pack_finetune` needs that, set its `language` and `speaker` options.

## What later stages do with the text

| Stage | Text |
| --- | --- |
| `resample`, `loudness_normalize`, augmentation, metrics, filters | Kept. |
| `silero_vad`, `webrtc_vad`, `silence_split`, `fixed_segment` | **Removed**, because nobody knows which part of the text belongs to which segment. |
| `speaker_segment` | Kept if all of it was spoken inside the clip, else removed. |
| ASR | Kept. The exporters write your text, and the ASR text only for recordings that have none. |

An ASR stage is therefore a way to fill gaps. It also adds the language.

`pack_jsonl`, `pack_parquet` and `pack_huggingface` also write both texts to an extra
field, `supervisions`. `pack_lhotse` is different: it writes two supervisions for the
same speech. Remove one of them before you train with Lhotse.

## Find wrong transcripts

Compare the text files with ASR. `reference_text_glob` loads them for `cer_wer`, not
as the transcript. This pipeline needs the `asr` image:

```yaml
version: "0.1"
name: check-transcripts
work_dir: ./work/${name}-${run_id}

ingest:
  source: dir
  args:
    root: ./data
    reference_text_glob: "*.txt"

stages:
  - name: asr
    op: faster_whisper_asr
    args: { model: large-v3 }
  - name: cer
    op: cer_wer
  - name: suspicious
    op: quality_score_filter
    args:
      conditions: ["metrics.cer > 0.3"]
  - name: pack
    op: pack_jsonl
```

`manifest.jsonl` then lists the recordings whose text differs from what the model
heard, with the ASR text in `text`. Recordings without a text file count as failed in
the filter, which does no harm. Correct or delete the wrong files, then run the
pipeline at the top of this page.

- Do not add `transcript_glob` here. `cer_wer` would compare your text with itself and
  always report 0.
- So one run cannot check your text and also export it as the transcript. Only
  `pack_parquet` and `pack_lhotse` write it at all, as `custom_reference_text` and
  `custom["reference_text"]`, next to the ASR text.
- This works for plain text only. There is no such check for subtitles.

## Limits

- **Plain text has no times**, and VoxKitchen cannot split it. A long recording stays
  one long cut, which most projects do not train on. Use subtitles for those.
- **Subtitles are used as they are.** They are not merged into sentences, and their
  times are not corrected. Play some clips before you train.
- **Everything in a subtitle counts as speech**, also `[music]` or the name of the
  translator.
- **Automatic captions from YouTube** (`.vtt`) repeat each line in the next subtitle.
  They are not usable as training data.
- **Lines of one subtitle** are joined with a space, also in Chinese and Japanese.
  `normalize_text` removes the spaces between Chinese or Japanese characters.
- **Other formats with times**, such as `.lrc` or `.ass`, would be read as plain text,
  with the time codes in it. Convert them first: `ffmpeg -i talk.lrc talk.srt`.
