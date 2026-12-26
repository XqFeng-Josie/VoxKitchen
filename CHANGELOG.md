# Changelog

All notable changes to VoxKitchen are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Security

- **Images 0.2.0 to 0.3.1 contained local files of the build machine, including a
  registry login.** `.dockerignore` is now an allowlist, Docker logins no longer
  live inside the repository, and `scripts/check-image.sh` blocks a push if an
  image contains unexpected files or credentials.
- `vkit docker build` passes `HF_TOKEN` as a build secret. It used to be a build
  arg, which anyone who has the image can read in its history.

### Check your existing datasets

These bugs did not stop a run. They wrote wrong data. If a pipeline of yours
matches a line, run the stage and everything after it again.

- **Input at another sample rate than 16 kHz, without a `resample` stage before**
  `faster_whisper_asr`, `whisperx_asr`, `sensevoice_asr`, `paraformer_asr`,
  `emotion_recognize`, `speaker_embed` (SpeechBrain), `speechbrain_langid` or
  `gender_classify` (SpeechBrain): the model heard sped-up or slowed-down speech.
- **ASR on clips long enough for several segments, then any export, `cer_wer`,
  `forced_align` or a TTS operator:** only the text of the first segment was used
  for the whole clip.
- **VAD segments that were not written to files of their own, then
  `pack_webdataset` or `pack_huggingface`:** every segment contained the whole
  recording. In `pack_kaldi` the transcripts pointed at the whole recording, and
  in `pack_jsonl` the segments shared one id.
- **`wenet_asr` after a segmenter:** every segment got the text of the whole
  recording.
- **`emotion_recognize`:** every clip was labelled "angry".
- **`tts_cosyvoice`:** with the `transformers` version in the images, CosyVoice2 did
  not stop at the end of a sentence. The clips are several times too long and
  contain babble.
- **`audio_fingerprint_dedup` with several workers**, which is the default: most
  duplicates stayed, because each worker compared only its own part of the data.
- **`noise_augment`, `reverb_augment`, `speed_perturb`, `volume_perturb` and
  `speech_enhance` after a quality stage:** the new audio kept the SNR and other
  metrics of the old one.
- **`pack_parquet`:** a metric or custom field that the first cut did not have was
  missing for all cuts.
- **`pack_webdataset` with dots in file names:** WebDataset merged files that differ
  only after the first dot into one sample.
- **`normalize_text` on languages other than English, Chinese and Japanese:** spaces
  between words with non-ASCII letters were removed, for example in Russian,
  Korean and Arabic.
- **`pyannote_diarize` on several cuts:** `SPEAKER_00` of every cut became the same
  person. Labels now contain the cut id.
- **Speaker, text and word times after an operator that writes a segment to its own
  file** (`resample`, `ffmpeg_convert`, augmentation and others): supervisions kept
  their position in the old file.
- **`cer_wer`:** the word error rate compared the text without spaces, as one word.
  Vowels of Hindi, Thai, Tamil and other scripts with combining marks were ignored.
- **`snr_estimate`:** the value did not measure noise, see *Changed*.
- **`bandwidth_estimate`:** the value was twice the bandwidth. Telephone audio, which has
  about 4 kHz, was reported as 8 kHz and passed `metrics.bandwidth_khz > 4`, also in the
  `cleaning` template. Divide your thresholds by two, and use `> 5` to drop telephone audio.
- **Files with the same name in different folders** overwrote each other or got the
  same id in `pack_jsonl`, and `reference_text_glob` gave every file in a folder the
  same transcript.
- **`ffmpeg_convert` with several workers** wrote different segments to one file.
- **Languages:** `zh-TW` and `zh-Hant` were stored as Cantonese. Languages such as
  Tamil, Urdu or Bengali were detected but not stored.
- **`mel_extract` without torchaudio** used other filters and another scale.
- **Recipe `thchs30`:** every transcript was a file path instead of the text.
- **Recipe `commonvoice`:** a sentence starting with a quotation mark swallowed the
  rows after it, and older releases lost the gender.
- **Recipes `fleurs`, `cnceleb` and `commonvoice`:** several recordings shared one id.

### Added

- **Progress is saved for every recording or segment.** A run that was interrupted
  continues in the middle of a stage. `--resume` after adding, replacing or deleting
  recordings, or in a fixed `work_dir` the same command again, processes only what is new.
  Before, an interrupted stage started from zero, and new recordings were not noticed at all.
- `transcript_glob` of the `dir` ingest reads transcripts (`.txt`) and subtitles (`.srt`,
  `.vtt`) next to the audio, so `pack_finetune` and the other exporters work without ASR.
  See the new guide *Existing Transcripts*.
- `vkit demo`: a complete run on bundled audio in a few seconds, with no Docker,
  GPU or downloads.
- `examples/quickstart.ipynb` runs the demo and a transcription in Colab.
- `speaker_segment` cuts diarized recordings into clips with one speaker each, without
  crosstalk. `examples/pipelines/podcast-to-tts.yaml` goes from podcasts to transcribed
  TTS clips.
- `pack_finetune` writes a dataset exactly as a fine-tuning project reads it:
  F5-TTS, GPT-SoVITS, Qwen3-TTS, Qwen3-ASR, VoxCPM, CosyVoice, Piper or Coqui TTS.
- `pack_lhotse` writes Lhotse manifests, with word alignments.
- `vkit run` works on the base install for light pipelines. It checks the
  dependencies of every operator before starting and prints how to get what is
  missing.
- `--resume` for `vkit run` and `vkit docker run` continues the latest run.
- The HTML report plays samples that were kept and dropped, shows cut counts and
  failures per stage, and needs neither plotly nor a network connection.
- `pack_jsonl` writes `audio_filepath` and `offset`, following the NeMo manifest
  convention. `pack_kaldi` writes `segments` and `spk2utt`, and with
  `ffmpeg_pipe: true` a `wav.scp` that Kaldi's own tools can read.
- `channel` in a manifest selects one side of a stereo call. It was ignored.
- `webrtc_vad`: `min_silence_duration_ms` joins speech across short pauses.
- `vkit --version`; `.m4a`, `.aac` and `.wma` input (needs ffmpeg).

### Changed

- Operators get one cut per call of `process`, unless they set `parallelizable = False`.
  This matters for plugins that compare cuts with each other: set it.
- Workers take the next cut when they are done with one, instead of getting a fixed share.
- `num_cpu_workers` defaults to the number of cores that the process may use, for example
  under SLURM, instead of all cores of the machine.
- The `cleaning` template no longer drops recordings of 60 seconds and more.
- When no cut is left at the end, `vkit run` names the stage that dropped the last ones and
  the filter conditions they failed.
- **`snr_estimate` values are different; review your thresholds.** It now compares
  speech with the noise floor. The old peak-to-RMS ratio did not measure noise:
  white noise scored about 14 dB and passed `metrics.snr > 10`.
- **`ffmpeg_convert` names files and cuts after the input cut** instead of using a
  counter.
- `id` in the output of `pack_jsonl` is always the cut id. It was the file name for
  cuts that cover a whole file.
- A run stops instead of overwriting the results of another pipeline in the same
  `work_dir`, or its own input. It also stops if no cut is left to export while the
  files of an earlier export are still in `output_dir` or `output_path`.
- Directories of earlier runs below the ingest `root` are not read as input.
- Editing a stage invalidates its checkpoint and those after it. `--resume-from`
  re-runs the stage even if it had completed, and starts earlier if a stage before
  it is outdated.
- The audio written by the last audio-producing stage is kept when a run finishes.
  It used to be deleted although the final manifest pointed at it. The same goes for
  audio that an exporter in the middle of a pipeline refers to.
- Re-running a stage deletes the old files in its directory that it does not use again.
- A stage in which every cut failed now stops the run.
- Unreadable input files are skipped with a warning instead of aborting the run.
- Recipes raise an error for a missing or misspelled subset, an interrupted download
  and an empty result. They report how many files they had to leave out, and why.
- Recipe `commonvoice` without `subsets` takes every validated clip once. Ask for
  `other` and `invalidated` clips by name.
- Cut ids of the recipes `fleurs` (`fleurs-<language>-<split>-<sentence>-<file>`) and
  `cnceleb` (`data-<speaker>-<file>`) are different, because the old ones repeated.
- Segmenters no longer copy word times, embeddings, codec tokens, mel paths,
  emotions and the reference text of the whole recording to its parts.
- TTS cuts have one supervision for the whole new file, and no metrics or labels
  that were measured on the source audio.
- `tts_chattts` speaks the given text. ChatTTS rewrites it first by default, so the
  audio did not match the label; `refine_text: true` brings that back.
- Without a GPU, model operators start only as many workers as fit in memory. Every
  worker loads its own copy of the model.
- These settings are now errors instead of wrong results: `gender_classify` with
  `method: speechbrain` and its default model, which recognizes speakers; unknown
  `codec_tokenize` models; Kokoro sentences that are too long to be spoken.
- `silero_vad` uses the `silero-vad` package with its bundled model instead of
  downloading the current GitHub master.
- The `slim` image is 1.6 GB to download instead of 8.5 GB, `diarize` 7.9 GB instead
  of 12 GB and `asr` 14.6 GB instead of 26 GB. GPU images no longer store their
  models twice.

### Fixed

- Several workers were often slower than one, because each started one thread per core.
  `resample` of 800 short files with 8 workers on 16 cores took 125 seconds and now takes 3.
- A run waited forever if the system killed a worker, for example because the memory was
  used up. It now stops with an error that says so.
- One bad file made its worker process its whole share a second time.
- `vkit validate` and `vkit run` report misspelled `ingest` arguments, and a wrong `root`
  gives one line instead of a traceback.
- `pip install "voxkitchen[asr]"` was not enough to run `faster_whisper_asr`, which
  imported torch only to look for a GPU. The `funasr` and `enhance` extras now
  install torch, which their packages need but do not declare.
- `vkit download` for `fleurs`, `aishell`, `thorsten_voice` and `libritts_r` left data
  that the recipe could not read, or read without the speaker's gender.
- `speech_enhance` with `aggressiveness: 0` applied the strongest denoising, and it
  resampled stereo along the wrong axis.
- `codec_tokenize` and `mel_extract` crashed on stereo input.
- `wenet_asr` could no longer download its model, and it never used the GPU.
- `tts_cosyvoice` failed with `KeyError: 'default'` unless `mode` was set, because
  CosyVoice2 has no built-in voices. The default mode is now `zero_shot`, and a
  missing reference recording is reported before the run starts.
- New image builds got a `pyarrow` that does not work with their NumPy, which broke
  `pack_parquet`, `pack_huggingface` and `tts_cosyvoice`. The build now runs
  `vkit doctor --check-imports`, which imports the packages of every operator.
- `vkit inspect errors work/` said "No errors found" for a directory of runs. It now
  shows the latest run in it.
- GPU workers ignored an existing `CUDA_VISIBLE_DEVICES`.
- `loudness_normalize` produced NaN for silence; `utmos_score` failed when it ran
  after `dnsmos_score` in the same process.
- Images report their real version instead of `0.0.0.dev0`.
- `pip install -e ".[dev]"` works on Python 3.12 and 3.13 without a Rust compiler.

## [0.3.2] — not published

Prepared on 2026-06-23 but never tagged. These changes ship with the next release.

### Added

- Operator sweep documentation at `scripts/sweep/README.md`, covering fixture
  setup, image-family runs, report-only mode, and release-time validation.
- `scripts/sweep/run.py --report <path>` so filtered or per-image sweep runs
  can keep separate Markdown reports instead of overwriting
  `scripts/sweep/last-run.md`.
- CI guard that compares the committed pipeline JSON Schema against
  `vkit schema export`, preventing schema drift after operator or spec changes.
- Quickstart demo contract coverage so the README demo continues to point at
  the bundled `demo-no-asr` pipeline and `examples/demo_data`.

### Changed

- `vkit validate examples/pipelines/demo-no-asr.yaml` now validates cleanly
  without optional metadata warnings. `pack_jsonl` no longer declares
  opportunistically exported fields as `optional_reads`; audio-only JSONL is a
  normal output shape.
- `pack_huggingface` now warns only when text is absent, while speaker,
  language, and word-alignment metadata are exported opportunistically when
  present.
- README and citation wording now avoid stale hard-coded operator-count phrasing
  and point maintainers at the operator sweep.
- Sweep progress output now flushes each record immediately, which makes long
  Docker sweep runs easier to monitor.

### Fixed

- Added `normalize_text` to the committed pipeline schema operator enum.
- Fixed Rich line-wrapping-sensitive CLI tests and isolated Gradio temp state
  in panel tests so local CI is stable.
- Corrected `examples/README.md` to describe the actual bundled demo data
  (`demo1.opus`) instead of an old two-file, ~100-minute fixture set.
- Ignored generated per-image sweep reports under `scripts/sweep/reports/`.

## [0.3.1] — 2026-06-09

### Added

- `vkit show <pipeline.yaml>`: pretty-print a pipeline as an operator
  chain with each stage's declarative field contract (reads / writes /
  optional_reads / clears) inline — same data the pre-flight uses,
  surfaced so users can see what a pipeline does without scanning raw
  YAML. Distinguishes "operator not importable here" from "operator
  declares no static contract" so the visualisation reads as
  intentional.
- `vkit init` now scaffolds a richer starter: `data/.gitkeep` so the
  directory survives `git add`, inline comments in the default
  `pipeline.yaml` explaining each stage and pointing at
  `vkit operators` for discovery, a step-numbered "Next steps"
  output that walks users through `show → validate → docker run`,
  and a README listing the full iteration loop including
  `vkit card` and `vkit datasets`.
- `vkit validate --tag <image>` (and `vkit docker run`) now run an
  op-vs-image pre-flight check: before launching a container they verify
  every operator in the pipeline is actually present in the target image,
  cross-checking the image's baked `op_env_map.json`. A pipeline that
  references an operator the image doesn't ship fails fast on the host with
  an actionable message instead of deep inside the container. Pass
  `--no-preflight` to skip.

### Changed

- `vkit inspect cuts`: empty / directory paths now produce a friendly
  error with a hint instead of a Python traceback. Previously
  `Path("")` collapsed to `Path(".")` whose `.exists()` returned True
  but isn't a valid gzip stream, so the loader crashed.
- `vkit validate`: Pydantic config errors are rendered as a short
  bullet list rather than the raw `errors.pydantic.dev` multi-line
  dump; `extra_forbidden` rows get a `did you mean` hint via stdlib
  `difflib` when one of the operator's known fields is close enough
  (e.g. `target_channel` → `target_channels`).
- `vkit doctor --expect` now accepts image tags as well as env-group
  names: `--expect slim` is an alias for the `core` group, matching the
  published image tags users actually pull.

- `vkit datasets`: terminal browser for the dataset catalog — `vkit datasets`
  (filterable table; `--task` / `--language` / `--recipe-only` / `--query` compose),
  `vkit datasets show <id>` (Rich panel with all fields + download hint when
  recipe-backed), `vkit datasets search <substring>` (id/name/summary match).
  `load_catalog()` now skips the repo-relative pipeline existence check in
  installed (wheel) mode so the CLI works outside the source checkout.
- Weekly `extras-ci` GitHub Actions workflow that installs the heavy operator
  extras (`asr` / `diarize` / `codec` / `tts-kokoro`) the main `ci` workflow
  doesn't install, and runs the previously-SKIPPED tests against them. Surfaces
  upstream version drift like the encodec EncodedFrame change that previously
  hid for an unknown stretch. Matrix is `fail-fast: false` so one broken
  cluster doesn't block the others; also `workflow_dispatch`-triggerable.
- Four new ingest recipes (catalog count of recipe-backed datasets grows
  9 → 13): `libritts_r` (LibriTTS-R, en, CC BY 4.0), `hifitts` (Hi-Fi TTS,
  en multi-speaker, CC BY 4.0), `thchs30` (THCHS-30, zh, Apache-2.0),
  `thorsten_voice` (Thorsten-Voice 2021.02 neutral, de, CC0-1.0). All four
  are now downloadable via `vkit docker download <name> --root <dir>` and
  parseable via `vkit ingest --source recipe --recipe <name>`. The matching
  catalog entries flip from `manual` to `recipe-backed`; the docs index now
  shows "Access: recipe" with the OpenSLR size range.
- `vkit card <cuts.jsonl.gz>`: generate a standalone, shareable HTML dataset
  card (quality distributions, language/gender breakdowns, metrics summary, and
  sample utterances) from a processed CutSet. Uses the `viz` extra.
  Pass `--catalog-id <id>` to auto-fill title, description, and a Source section
  (license, homepage, paper, recommendation) from `voxkitchen/datasets/catalog.yaml`.
- Third-party operator plugins: install a package exposing operators via the
  `voxkitchen.operators` entry-point group and they are discovered, listed by
  `vkit operators` / `vkit doctor`, and usable in pipelines. Added
  `OPERATOR_API_VERSION`, a plugin authoring guide, and an example package
  (`examples/plugin-operator/`).
- Dataset catalog (`docs/datasets/`): a decision-support catalog of speech
  datasets generated from `voxkitchen/datasets/catalog.yaml`, with per-dataset
  recommendations, access links, and (where available) a download recipe and a
  suggested processing pipeline. Searchable via the docs site; browse by task.
  Now 60 entries — added (most recent batch) VoxCeleb1, TIMIT, MGB-2 (Arabic),
  SEAME (zh-en code-switching), Earnings-21, MyST (children's speech), AVSpeech
  (audio-visual), Opencpop (zh singing), DiPCo (far-field), SLUE (spoken
  language understanding); previously THCHS-30, MagicData-RAMC, Shrutilipi,
  AISHELL-2, JSUT, Thorsten-Voice, LibriTTS-R, MELD, MSP-IMPROV, IMDA NSC.
- Declarative field contracts (`reads`/`writes`/`optional_reads`/`clears`) on
  every operator, making data-flow dependencies machine-readable.
- Static pre-flight validation in `vkit validate` and as a fail-fast gate before
  every `vkit run` / `vkit docker run` (and in `--dry-run`): broken operator
  chains — a stage requiring a field no upstream stage produces, or a
  `quality_score_filter` condition referencing an absent metric — are reported
  before the executor starts, not mid-run. Pass `--no-preflight` to `vkit
  validate`, `vkit run`, or `vkit docker run` (forwarded to the in-container
  run) to skip the check.
- `normalize_text` operator: strips model-specific markup (e.g. SenseVoice
  emotion/language tags) and collapses whitespace (e.g. Paraformer
  inter-character spaces) in ASR transcripts before downstream use.
- `pack_jsonl` now exports `word_alignments` when present on a cut.
- Simplified Chinese README (`README.zh-CN.md`), a full translation of
  the top-level README. The English and Chinese READMEs cross-link each
  other in the header; all deeper docs remain English-only.
- Both READMEs now show a collapsed "Example output" block under Quick
  Start with the actual `vkit docker run` + `vkit inspect run` logs for
  the bundled `demo-no-asr` pipeline.
- `CITATION.cff` and a "Citation" section in both READMEs, so GitHub
  renders a "Cite this repository" entry for research use.
- `scripts/release.sh <version> --docker-only` skips the tag + git push
  steps and goes straight to the Docker build/push loop. Useful when
  PyPI publish already succeeded from an earlier run (or from a
  different machine) and you only need to (re)build the GHCR images.
  Mutually exclusive with `--replace-unpublished`. Pre-flight CHANGELOG
  and CI checks still run because the Docker build bakes the current
  source into the image.

### Changed

- Dropped the "Pre-alpha" status banner from the README and bumped the
  PyPI `Development Status` classifier from `2 - Pre-Alpha` to
  `4 - Beta` to match the current v0.3.x surface.
- `vkit run --dry-run` (and `vkit docker run --dry-run`) clarifies its
  GPU reporting. The `gpus:` header line is now labelled `(requested)`,
  and when any stage prefers the GPU executor the stage table is
  followed by a note that the Device column shows the *preferred*
  executor — `gpu` stages run on GPU when one is available and fall back
  to CPU otherwise. This removes the confusion where a `gpu` stage such
  as `silero_vad` appeared to require a GPU even though it runs fine on
  the CPU-only `slim` image.

### Fixed

- `tts-data-prep` template now normalizes text and performs forced alignment as
  its documentation claims; previously it declared word-level alignment but ran
  neither step. The ASR stage no longer performs a redundant internal alignment
  pass.
- Capped `numpy<2.3` in the `dev` optional-dependency group. `numba`
  (pulled in by `librosa` via the `segment` extra) supports `numpy<=2.2`,
  so a fresh `pip install -e .[dev]` on a host with a newer NumPy failed
  to import `librosa` and broke local test collection. The core
  `numpy>=1.24` runtime bound is unchanged.
- `utmos_score` now produces real scores. The operator imported
  `speechmos.utmos`, a module `speechmos` has never shipped (it provides
  aecmos/dnsmos/plcmos only), so the import failed unconditionally. UTMOS22
  is now loaded via `torch.hub` from `tarepan/SpeechMOS:v1.2.0`, which needs
  only `torch` (present in every image, including `slim`).
- `tts_cosyvoice` default `model_id` is now `iic/CosyVoice2-0.5B`. The old
  default `FunAudioLLM/CosyVoice2-0.5B` was removed from ModelScope (404 on
  both endpoints), so the operator failed at setup for anyone relying on the
  default.
- `tts_fish_speech` no longer crashes with a dtype mismatch
  (`Input type (float) and bias type (c10::BFloat16) should be the same`).
  The float32 reference audio was fed to the bfloat16 DAC encoder; inference
  is now wrapped in `torch.autocast` so the cast happens automatically.
- TTS and forced-alignment operators no longer silently swallow per-cut
  failures. They previously caught their own exceptions and dropped the cut,
  hiding errors from the executor's per-cut fallback. Failures now propagate,
  are recorded to `<stage>/_errors.jsonl`, and trigger a warning when a stage
  drops 100% of its input cuts — so "pipeline complete, 0 cuts out" is no
  longer silent.
- `read_cuts` now warns when a manifest line is malformed or missing its
  `__type__` marker instead of silently skipping it, so user-built manifests
  that produced "0 cuts in" now explain why.
- `speechbrain_langid` now writes a real language instead of `None` for every
  input. The VoxLingua107 model emits `"<iso>: <name>"` labels (e.g.
  `"en: English"`); the operator passed the raw label to `normalize_language`,
  which couldn't parse it, so the `language` field was always `None`. It now
  extracts the ISO code before normalizing.
- `wenet_asr` is now installed reliably and is part of the guaranteed `asr`
  image. wenet has no PyPI release and its repo's `.gitmodules` references a
  URL-less submodule, so the previous `git+https` install failed
  (`git submodule update --init` aborted) and the operator was silently
  absent. It's now cloned without submodules at a pinned commit and installed
  from the local checkout, with the asr constraint keeping torch at 2.4.1
  (newer torch dropped a private re-export wenet imports). The default model
  also moved from `chinese` to `wenetspeech` — wenet removed the
  `chinese`/`english` hub aliases, so the old default failed with
  `train.yaml not found`. (`transcribe(engine="wenet")` updated to match.)

## [0.3.0] — 2026-05-21

### Added

- Published the `voxkitchen` launcher to PyPI. Users install with
  `pipx install voxkitchen` (or `pip install voxkitchen`) instead of fetching
  a GitHub archive zip. A `publish` GitHub Actions workflow builds wheel +
  sdist on every `v*` tag and uploads via PyPI Trusted Publishing (OIDC, no
  stored API tokens). The workflow also exposes a manual `workflow_dispatch`
  for TestPyPI dry-runs.
- PyPI version badge in `README.md`.
- Pipeline YAML interpolation gained POSIX-style fallbacks. `${env:VAR:-foo}`
  uses `foo` when `VAR` is unset or empty; `${env:VAR:?msg}` raises a
  `PipelineLoadError` with `msg` when `VAR` is missing. The original
  `${env:VAR}` form still fails loudly on unset variables and remains the
  default for required tokens.
- `vkit operators` gained two new ways to navigate the 51-operator catalog:
  `vkit operators --category <cat>` shows a single section (audio, segment,
  augment, annotate, quality, synthesize, pack, noop) and
  `vkit operators search <keyword>` lists operators whose name or first-line
  docstring contains `<keyword>` (case-insensitive). Empty matches exit with
  code 1 so scripts can branch on no-result.
- `vkit download` and `vkit ingest --source recipe` now warn host users when
  invoked outside a managed runtime, mirroring the existing `vkit run`
  warning. The recipe-side dependencies (e.g. `datasets`) live in the Docker
  images, not in the PyPI launcher, so the previous silent failure mode is
  replaced with a pointer to `vkit docker download <recipe>`. `vkit ingest
  --source dir` and `--source manifest` stay quiet — they work on the host
  with only the lightweight launcher deps.
- `vkit schema export` writes a JSON Schema for `pipeline.yaml` files,
  derived from `PipelineSpec.model_json_schema()` plus the registered
  operators. A snapshot is committed at `docs/schemas/pipeline.schema.json`
  and served via raw.githubusercontent.com. `vkit init` now writes a
  `# yaml-language-server: $schema=…` directive at the top of every
  scaffolded `pipeline.yaml`, so VS Code, Neovim, and JetBrains users get
  autocompletion on operator names and inline validation of the spec
  structure out of the box. See `docs/reference/schema.md` for editor setup.
- TTS tutorials split into three focused pages so each can grow
  independently as new engines land. `tts-data-prep.md` renamed to
  `tts-training-data.md` (quality gate for raw recordings used to train
  a TTS model). The combined `tts-synthesis.md` was split into
  `tts-speaker.md` (built-in / seed-sampled voices — `tts_kokoro`,
  `tts_chattts`, `tts_cosyvoice` `sft` mode) and `tts-voice-cloning.md`
  (short-reference cloning — `tts_cosyvoice` `zero_shot` /
  `cross_lingual`, `tts_fish_speech`). Each tutorial carries its own
  capability matrix filtered to the relevant engines, a Quick Start in
  both Python and YAML, per-engine config snippets, and a decision flow.
  `mkdocs.yml`, `docs/index.md`, `README.md` "What You Can Build", and
  the skill operator notes were updated to match.
- Five new ingest recipes complete the "common dataset" coverage,
  bringing the total registered to 9:
  - `ljspeech` — single-speaker English TTS baseline (24 h, 13.1k
    utterances), downloaded from data.keithito.com. Prefers
    normalized text over raw; preserves the raw form only when
    normalization changed it.
  - `aishell3` — multi-speaker Mandarin TTS (218 speakers, ~85 h),
    downloaded from OpenSLR/93. Splits the interleaved character +
    pinyin `content.txt` into supervision text (chars) and
    `cut.custom["pinyin"]`; enriches gender from `spk-info.txt`.
  - `libritts` — multi-speaker English TTS derived from LibriSpeech
    (OpenSLR/60). Prefers `*.normalized.txt` over `*.original.txt`;
    enriches gender from `speakers.tsv`. Same seven-subset
    partitioning as LibriSpeech.
  - `cnceleb` — CN-Celeb 1, Chinese speaker recognition (~130k
    utterances, 1000 speakers, 11 genres), from OpenSLR/82.
    Empty-text Supervisions carry speaker / language tags. Subsets
    `data` / `dev` / `eval` follow the canonical splits; overlapping
    subsets deduplicate.
  - `musan` — MUSAN augmentation corpus (~10 GB of non-transcribed
    noise / music / speech), from OpenSLR/17. Closes the loop with
    the existing `noise_augment` operator. Subsets pick which of the
    three top-level categories to ingest; sub-categories are
    preserved as `cut.custom["musan_subcategory"]`.
- Every auto-downloadable recipe ships HEAD-probed compressed-size
  metadata in a new `download_sizes` dict on the Recipe class. The
  size is surfaced in three places: a new Size column in
  `vkit recipes`, a per-subset "downloading X GB" log line inside
  `Recipe.download()`, and the table in `docs/reference/recipes.md`.
  Multi-subset recipes (LibriSpeech / LibriTTS / AISHELL-1) show a
  range like `299 MB - 28.5 GB`. Manual / HuggingFace recipes render
  as a dash.

### Changed

- The TTS training-data tutorial (`tts-training-data.md`) now opens
  with an explicit "quality gate" framing and ends with a Quality
  Checklist summarizing the five thresholds (sample rate, duration,
  SNR, text present, alignment present).
- The Download column of `vkit recipes` now derives the source label
  from each recipe's URL host (keithito / openslr / huggingface /
  bare hostname) instead of hard-coding "openslr" for every recipe
  with `download_urls`.
- Docker image builds now reuse wheel and layer caches across runs.
  `docker/Dockerfile` mounts a BuildKit cache at `/root/.cache/uv` on
  every `RUN uv pip install`, so torch / transformers / funasr wheels
  download once instead of being refetched in each of the five venvs
  (`UV_NO_CACHE=1` removed). `scripts/release.sh` now builds through
  `docker buildx` against a dedicated `voxkitchen-builder` (auto-created
  with the docker-container driver), and pushes layer descriptors to
  `ghcr.io/xqfeng-josie/voxkitchen:buildcache-<target>` via
  `--cache-to type=registry,mode=max`. First build from a cold cache
  still takes 1-2 h; subsequent rebuilds where only application source
  changed land in single-digit minutes per target. New "Faster
  rebuilds" section in `docs/docker-build.md` walks through both cache
  layers, the manual `docker buildx` command to consume the public
  registry cache from a fork, expected timings per scenario, and which
  changes invalidate which layers.

### Fixed

- Wheel no longer ships duplicate copies of
  `voxkitchen/templates/pipelines/*.yaml`. The redundant
  `[tool.hatch.build.targets.wheel.force-include]` block was removed;
  hatchling already includes non-Python files inside the package
  directory.
- Untagged dev builds (e.g. the publish workflow's manual TestPyPI
  dispatch) now produce PEP 440-compliant versions like
  `0.2.1.dev5` instead of `0.2.1.dev5+g<sha>`. PyPI and TestPyPI both
  reject the latter form. Set via `local_scheme = "no-local-version"`
  in `[tool.hatch.version].raw-options`.
- Removed `[wenet]`, `[speaker]`, and `[tts-fish-speech]`
  optional-dependency groups from `pyproject.toml` because they
  declared `pkg @ git+...` direct references, which PyPI rejects on
  upload. The Docker images now install these from git inside their
  respective `RUN` lines (`fish-speech` joins `wenet`'s existing
  pattern in `docker/Dockerfile`). Operators that declare
  `required_extras = ["wenet"|"tts-fish-speech"]` still route
  correctly via `EXTRA_TO_ENV` in
  `voxkitchen/runtime/env_resolver.py`.
- `vkit run` now exits with code 1 (runtime failure) when a stage
  raises `StageFailedError`, matching the rest of the CLI's exit-code
  convention. Previously it returned code 2, which the codebase
  reserves for invocation errors (unknown flag, missing docker
  binary, unknown operator category).
- `vkit ingest` inline error messages now use the same `error:`
  prefix the rest of the CLI prints, instead of rendering the whole
  line in red without context.
- `vkit inspect cuts <missing>` no longer dumps a full Python
  traceback; it prints a one-line
  `error: manifest does not exist: …` and exits 1. Corrupt or empty
  manifests are reported the same way.
- `vkit inspect run|errors|trace <missing>` now exit with code 1 on
  a missing work directory or an unknown cut id. They previously
  printed an error message but returned exit 0, so shell scripts
  treated the failure as success.
- `docs/reference/tools-api.md` now documents the full
  `voxkitchen.tools` API surface. `compute_speaker_similarity` and
  `tokenize_audio` had shipped but were missing from the reference
  page — added their import line, usage section, and runtime-image
  hint to bring the doc in line with the code.
- README image and documentation links now use absolute
  `raw.githubusercontent.com` / `github.com` URLs. PyPI's README
  renderer leaves relative paths intact and resolves them against
  `https://pypi.org/project/voxkitchen/`, which 404s; the project
  page's logo and pipeline diagram were broken on the first publish.
- `voxkitchen.utils.download.download_file` is now atomic and
  retryable. The body streams into `<dest>.partial` and is renamed
  into place only on success, so an aborted transfer can no longer
  be mistaken for a complete download on the next call. Up to three
  attempts are made on transient errors (ConnectionResetError /
  OSError / …) with exponential backoff (2s, 4s). This came out of
  real OpenSLR mid-stream RSTs hit while end-to-end-verifying the
  new AISHELL-3 and LibriTTS recipes.
- `cnceleb` recipe rewritten to match the real corpus layout.
  Verified against the live 22 GB tarball, the previous
  implementation was wrong about `dev.lst` (it lists speaker IDs,
  not paths) and about `eval` (audio lives in separate
  `eval/enroll` and `eval/test` flat directories, not as pointers
  into `data/`). Counts now match the paper: 126,532 cuts / 997
  speakers in data, 107,953 cuts / 797 speakers in dev, 17,973 cuts
  / 200 speakers in eval.
- Local release/push checks now run the same fast lint, format,
  typecheck, and pytest gate as CI via `scripts/check-ci.sh`.

### Removed

- The `tedlium3` recipe is removed entirely. The canonical
  `openslr.org/resources/51/` mirror was de-listed by the project
  upstream — every probe returns 404 and `www.openslr.org/51/`
  reports "Resource not found". Without a working auto-download URL,
  the recipe was effectively manual-only, and shipping a registered
  recipe whose `vkit docker download` is a guaranteed no-op was a
  UX cost without a corresponding benefit. The STM-parsing and
  slice layout logic remain in git history (commit 15e6d19 and its
  subsequent corrections); reintroduce via a HuggingFace-streaming
  recipe (modelled on `fleurs`) when a real data path is available.

## [0.2.0] — 2026-05-18

### Added

- `vkit docker download` for Docker-first dataset downloads, with `slim`
  as the default recipe runtime.
- Docker image recommendations in `vkit validate <yaml>` and
  `vkit run <yaml> --dry-run`, including copyable `pull` and `run`
  commands.
- Packaged pipeline templates in the wheel, so `vkit init --template ...`
  works outside a source checkout.
- Agent-neutral VoxKitchen skill under `skill/` for Claude, Codex, and other
  `SKILL.md`-compatible agents.

### Changed

- Reoriented the user path around lightweight host `vkit` plus prebuilt Docker
  runtimes. User docs, examples, tutorials, generated project READMEs, and
  operator references now recommend `vkit docker ...` instead of local pip
  extras for runtime execution.
- `vkit run` is treated as the current-environment/container entrypoint and
  warns when used directly on a host.
- GPU stages now show per-cut progress bars, so long-running ASR/diarization/TTS
  stages provide live feedback inside Docker runs.
- `vkit docker build` and `scripts/release.sh` now default Docker client
  scratch/config/cache paths to project-local `./.docker`, with
  `VKIT_DOCKER_WORK_DIR` as the override.
- Quick start now uses the smaller `slim` demo path.
- Operator and doctor hints now point to Docker runtime tags instead of pip
  installation commands.
- Legacy source-tree Docker helper scripts were removed in favor of the
  maintained `vkit docker ...` subcommands.

### Fixed

- `vkit docker run` now forwards pipeline execution flags such as `--dry-run`,
  `--resume-from`, `--stop-at`, `--num-workers`, `--work-dir`, and
  `--keep-intermediates`.
- Docker wrapper mount behavior is more predictable: pipeline runs manage
  `./work` and `./output`, dataset downloads manage `./data`, and doctor avoids
  unnecessary user data/work/output mounts.
- `vkit run --dry-run` can validate operators via exported schemas when the
  current environment cannot import the operator directly.
- Documentation paths are consistently `./data`, `./work`, and `./output`.
- `speaker_embed` now defaults to the SpeechBrain backend in official Docker
  images, avoiding the upstream WeSpeaker/s3prl warmup failure on Python 3.11.
- `tts_fish_speech` now targets the Fish-Speech S2 inference engine and is
  expected in both `fish-speech` and `latest` images.
- Official Docker envs now pin `setuptools<81` for `pyworld`, fixing
  `pitch_stats` runtime failures caused by the removal of `pkg_resources`.
- `pack_*` export operators now run as whole-CutSet stages instead of sharded
  workers, preventing shared output directories from being overwritten by the
  last worker.
- Non-shardable batch operators now fail atomically instead of falling back to
  per-cut retries that could leave partial side-effect outputs behind.
- `report.html` now links to the correct VoxKitchen GitHub repository.

### Known limitations

- `speaker_embed` with `method: wespeaker` is experimental and intended for
  custom environments. Official Docker images use `method: speechbrain`.
- `utmos_score`: the `utmos` submodule is missing from the current
  speechmos PyPI wheel. Operator registers but runtime fails.
- `:latest` image is ~123 GB — larger than optimal because each per-env
  stage re-copies core's model_cache. Use per-env tags unless you need
  cross-cluster pipelines.

## [0.1.0] — 2026-04-19

Initial public release.

### Features

- **51 operators** across 7 categories: audio, segment, augment,
  quality, annotate (ASR / diarize / TTS / forced-align / etc.), pack.
- **Declarative YAML pipelines**: ingest → stages → output, with
  resumable stage checkpoints, per-cut error tolerance, GC, and full
  operator provenance.
- **Multi-env Docker architecture**: one image, multiple isolated
  Python envs (core / asr / diarize / tts / fish-speech). Pipeline
  runner dispatches each stage to the env that can run its operator,
  communicating via the existing disk checkpoints. Sidesteps the
  pyannote-vs-funasr-vs-fish-speech dep conflicts that prevent a
  single-env "everything" build.
- **One CLI, two execution modes**: `vkit <cmd>` runs locally
  (pip install), `vkit docker <cmd>` runs in a container. Same flags,
  same YAML.
- **Six Docker tags**: `slim` (~13 GB, CPU), `asr`, `diarize`, `tts`,
  `fish-speech`, `latest` (all five envs, ~103 GB).
- **Python tools API**: `voxkitchen.tools.transcribe()`,
  `detect_speech()`, `estimate_snr()`, `extract_speaker_embedding()`,
  `enhance_speech()`, `align_words()`, `synthesize()` — for embedding
  VoxKitchen in other Python code.
- **Dataset recipes**: LibriSpeech, CommonVoice, AISHELL, FLEURS.
- **Templates**: `vkit init -t {tts,asr,cleaning,speaker}` scaffolds
  working starter pipelines.

### Known limitations

- `tts_fish_speech`: operator targets fish-speech 1.x API; fish-speech 2.0
  reshuffled the Python entry points. Image builds, model is cached,
  operator is parked pending rewrite.
- `speaker_embed`: warmup fails on Python 3.11 (s3prl dataclass
  mutable-default bug). Operator registers but runtime fails.
- `utmos_score`: the `utmos` submodule is missing from the current
  speechmos PyPI wheel. Operator registers but runtime fails.
- `:latest` image is ~103 GB — larger than optimal because each per-env
  stage re-copies core's model_cache. Use per-env tags unless you need
  cross-cluster pipelines.

### License

Apache 2.0.
