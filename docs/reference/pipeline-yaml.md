# Pipeline YAML Reference

A VoxKitchen pipeline is defined as a YAML file with three sections: metadata, ingest, and stages.
If you are choosing a starting point for a task, start with
[Examples & Use Cases](../examples.md). Use this page when you want to edit,
extend, or write a pipeline YAML file directly.

## Full Schema

```yaml
version: "0.1"                          # Required. Schema version.
name: my-pipeline                       # Required. Pipeline name.
description: "What this pipeline does"  # Optional.

work_dir: ./work/${name}-${run_id}      # Required. Output directory.
num_gpus: 1                             # Optional. GPU count (default: 1).
num_cpu_workers: null                   # Optional. CPU workers (default: auto).
gc_mode: aggressive                     # Optional. "aggressive" or "keep".

ingest:                                 # Required. How data enters the pipeline.
  source: dir | manifest | recipe       # Required. Ingest source type.
  recipe: librispeech                   # For source=recipe only.
  args:                                 # Source-specific arguments.
    root: /path/to/data
    recursive: true

stages:                                 # Required. Processing steps.
  - name: my_stage                      # Required. Unique stage name.
    op: operator_name                   # Required. Registered operator name.
    args:                               # Optional. Operator-specific config.
      param1: value1
      param2: value2
```

## String Interpolation

Pipeline YAML supports variable substitution:

| Variable | Value |
|----------|-------|
| `${name}` | Pipeline name. |
| `${run_id}` | Generated run ID (e.g., `run-20260415-a1b2c3`). |
| `${env:VAR}` | Value of environment variable `VAR`. Raises only if `VAR` is unset; an empty-string `VAR` passes through. |
| `${env:VAR:-default}` | Value of `VAR` if set and non-empty, otherwise the literal `default`. |
| `${env:VAR:?msg}` | Value of `VAR` if set and non-empty, otherwise raises with `msg`. |

The three `env:` forms differ in how they treat an empty-string value of
`VAR`, matching the corresponding POSIX shell parameter expansions:

- `${env:VAR}` accepts empty strings (only unset raises). Use this when an
  empty value is a meaningful configuration.
- `${env:VAR:-default}` and `${env:VAR:?msg}` treat unset and empty
  identically. Prefer these when you want "missing or blank" to be one
  case. `default` may itself be empty: `${env:VAR:-}` renders to the empty
  string when `VAR` is unset or blank.

```yaml
work_dir: ./work/${name}-${run_id}              # → ./work/my-pipeline-run-20260415-a1b2c3
num_cpu_workers: ${env:WORKERS:-8}              # 8 unless WORKERS is exported
# pyannote_diarize wants a HuggingFace token; surface a clear error if missing.
stages:
  - name: diarize
    op: pyannote_diarize
    args:
      hf_token: ${env:HF_TOKEN:?set HF_TOKEN in ./.env}
```

A `}` cannot appear inside a default or error message — the parser stops at
the first `}` character.

## Ingest Sources

### `dir` — Scan a directory for audio files

```yaml
ingest:
  source: dir
  args:
    root: /path/to/audio          # Required.
    recursive: true               # Optional (default: true).
    transcript_glob: "*.srt"      # Optional.
```

| Argument | Meaning |
|----------|---------|
| `root` | Directory with the audio files. |
| `recursive` | Also scan the directories below it. |
| `transcript_glob` | Text files next to the audio, such as `"*.srt"` or `"*.txt"`. Their text becomes the transcript, so no ASR is needed. Subtitles (`.srt`, `.vtt`) give one cut per subtitle. See [Existing Transcripts](../guides/existing-transcripts.md). |
| `reference_text_glob` | Text files next to the audio that `cer_wer` compares with the ASR text. The exporters do not use them as the transcript. |

### `manifest` — Load a pre-built CutSet

```yaml
ingest:
  source: manifest
  args:
    path: /path/to/cuts.jsonl.gz  # Required.
```

### `recipe` — Use a dataset recipe

```yaml
ingest:
  source: recipe
  recipe: librispeech             # Recipe name.
  args:
    root: /path/to/librispeech    # Required.
    subsets: [train-clean-100]    # Optional. Default: all subsets.
```

Available recipes (run `vkit recipes` for the full list of 13): `librispeech`,
`aishell`, `commonvoice`, `fleurs`, `libritts`, `libritts_r`, `ljspeech`,
`hifitts`, `aishell3`, `cnceleb`, `musan`, `thchs30`, `thorsten_voice`

## Pipeline Execution

### Resume

Stages save their result for every recording or segment as soon as it is done. To
continue a run that crashed or was interrupted:

```bash
vkit docker run pipeline.yaml --resume          # Continue the latest run
vkit docker run pipeline.yaml --resume-from asr # Re-run from a specific stage
```

What happens without a flag depends on `work_dir`:

- With `${run_id}` in it (the templates do this), every invocation is a new run
  in a new directory. `--resume` picks the latest existing one instead.
- With a fixed path, re-running continues in that directory. Completed stages are
  reused.

What is reused then:

| Since the last run | What runs |
|---|---|
| It was interrupted, or a worker crashed | The recordings or segments that were not finished. |
| Files were added to or replaced in the input | These files, in all stages. Results of deleted files are removed. |
| You edited a stage | That stage. Later stages run only for segments that they have not seen, so you can try out filter conditions without transcribing again. |
| Nothing | Nothing. |

- **Exporters** (`pack_*`, except `pack_manifest`) and `audio_fingerprint_dedup` need all
  segments at once. They always run in full.
- **To compute a stage again** that has not changed, use `--resume-from`. It also
  computes all stages after it again. Do this after replacing files that a stage names in
  its `args`, such as noise recordings or a local model. If that run is interrupted,
  continue it without `--resume-from`.
- **Failed segments** are not tried again while their file and the stage are unchanged.
  `--resume-from` does that too.
- **New input is found** by scanning the input folder again. If the folder is missing or
  empty, the earlier results are kept. The input of a `recipe` is not checked.
- **Deleted audio is written again.** By default, intermediate audio is deleted when no
  later stage needs it (`gc_mode: aggressive`). A run that needs it again goes back to
  the stage that wrote it. Later stages still reuse their results, if the audio is the
  same as before.

### Partial Execution

```bash
vkit docker run pipeline.yaml --stop-at vad     # Stop after VAD stage
```

### Garbage Collection

By default (`gc_mode: aggressive`), intermediate audio is deleted once no later
stage needs it. The audio written by the last audio-producing stage is always
kept, because the final manifest points at it. Use `--keep-intermediates` to
preserve the audio of every stage.

## Pre-flight Validation

Before any data is processed — by `vkit validate`, by `vkit run` /
`vkit docker run` (as a fail-fast gate ahead of the executor), and in
`--dry-run` mode — a **static pre-flight check** runs over the stage chain.

Pre-flight seeds an available-field set from the ingest source — `dir` starts
with just `audio` (plus `supervisions.text` when a `transcript_glob` is set, and
`custom.reference_text` when a `reference_text_glob` is); `recipe` adds
supervision fields; `manifest` additionally assumes the `metrics.*` / `custom.*`
namespaces may be present, since it loads a previously-built CutSet — then walks
each stage in order, consulting each operator's
[field contract](../architecture.md#field-contracts).

| Outcome | Trigger | Effect |
|---------|---------|--------|
| **ERROR** | A stage's `reads` (or `dynamic_reads`) reference a field no upstream stage produces. | Printed with stage name and missing field; exits with code 1. |
| **WARNING** | A stage's `optional_reads` field is absent from the available set. | Printed; pipeline is not blocked (the stage will skip or degrade gracefully). |

After each stage, its `writes` tokens are added to the available set and its
`clears` tokens are removed.

**Example error — filtering on a metric nothing produces:**

```yaml
stages:
  - name: vad
    op: silero_vad
  - name: filter
    op: quality_score_filter
    args:
      conditions: ["metrics.snr > 20"]   # ERROR: metrics.snr never written
```

Pre-flight reports:

```
error: stage 'filter' (op 'quality_score_filter') requires 'metrics.snr' but no upstream stage produces it
```

**Fix:** add the producing stage before the filter:

```yaml
stages:
  - name: vad
    op: silero_vad
  - name: snr
    op: snr_estimate          # writes metrics.snr
  - name: filter
    op: quality_score_filter
    args:
      conditions: ["metrics.snr > 20"]   # OK
```

**Skipping pre-flight:** pass `--no-preflight` to `vkit validate`,
`vkit run --dry-run`, or `vkit docker run` if you need to bypass the check
(e.g., while iterating on a partial pipeline). `vkit docker run --no-preflight`
forwards the flag to the in-container run.

Pre-flight uses the live operator registry where possible, falling back to
`op_schemas.json` (bundled inside Docker images) for operators not importable
in the current environment.

## Stage Execution

Stages execute sequentially. Each stage:

1. Receives the CutSet from the previous stage
2. Leaves out the cuts whose results are already saved
3. Hands the others to CPU/GPU workers one at a time, and saves each result
4. Writes `cuts.jsonl.gz` + `_stats.json` + `_SUCCESS` marker

Failed cuts are logged to `_errors.jsonl` and skipped, so the pipeline continues.
Batch exporters such as `pack_huggingface` run once over the whole CutSet and fail
as a whole, to avoid partial output directories.

The default number of CPU workers is the number of cores that the process may use, and
the workers share the cores between them. To give each worker another number of threads,
set `OMP_NUM_THREADS`.
