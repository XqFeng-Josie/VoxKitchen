# Data Cleaning

Clean up raw audio data: measure quality, remove duplicates, filter out bad files.

## Quick Start

```bash
vkit init my-cleaning-project --template cleaning
cd my-cleaning-project
# Put your raw audio files in ./data/
vkit docker run --tag slim pipeline.yaml --dry-run
vkit docker run --tag slim pipeline.yaml
vkit inspect cuts work/*/05_filter/cuts.jsonl.gz
```

## What the Pipeline Does

| Stage | Operator | What it measures/does |
|-------|----------|-----------------------|
| Resample | `resample` → 16kHz | Normalize all audio to the same format |
| SNR | `snr_estimate` | Signal-to-noise ratio (dB) |
| Clipping | `clipping_detect` | Ratio of clipped samples (0.0 = no clipping) |
| Bandwidth | `bandwidth_estimate` | Effective bandwidth in kHz (detects upsampled audio) |
| Dedup | `audio_fingerprint_dedup` | Remove near-duplicate audio via MFCC + SimHash |
| Filter | `quality_score_filter` | Drop files that fail quality thresholds |
| Pack | `pack_jsonl` | Output manifest with all quality metrics |

## Understanding the Metrics

### SNR (Signal-to-Noise Ratio)

| SNR | Quality |
|:---:|---------|
| < 5 dB | Heavy noise. Pure noise reads below 0. |
| 5–10 dB | Clearly noisy |
| 10–20 dB | Usable, some background |
| > 20 dB | Clean |

`snr_estimate` needs no reference signal: it takes the quietest 10% of 25 ms
frames as the noise floor and compares the louder frames against it. It is
accurate to a few dB below 15 dB and reads low on very clean speech with few
pauses. Treat it as a ranking and pick the threshold by listening: the HTML report
plays samples that were kept and dropped.

### Clipping Ratio

| Ratio | Meaning |
|:---:|---------|
| 0.0 | No clipping — good |
| < 0.01 | Minimal clipping — acceptable |
| > 0.01 | Significant clipping — likely audible distortion |

### Bandwidth

| kHz | Meaning |
|:---:|---------|
| up to 4.5 | Telephone quality (recorded at 8 kHz) |
| 5–8 | Wideband speech (recorded at 16 kHz) |
| > 8 | Recorded at 24 kHz or more. Only a file with that sample rate can show it. |

A file saved as 16kHz WAV but with bandwidth 4 kHz was **upsampled from 8kHz** — the extra samples contain no real information. Audio that was clipped after the upsampling can show a higher value, because clipping adds high frequencies.

## Customization

### Add DNSMOS quality scoring

For a perceptual quality score (1–5 MOS scale):

```yaml
  - name: dnsmos
    op: dnsmos_score

  - name: filter
    op: quality_score_filter
    args:
      conditions:
        - "metrics.snr > 10"
        - "metrics.dnsmos_ovrl > 3.0"   # perceptual quality > 3.0/5.0
```

### Keep only long-form audio

```yaml
  - name: filter
    op: quality_score_filter
    args:
      conditions:
        - "duration > 10"     # minimum 10 seconds
        - "duration < 300"    # maximum 5 minutes
```

### Stricter deduplication

Lower threshold = stricter (fewer false negatives, more false positives):

```yaml
  - name: dedup
    op: audio_fingerprint_dedup
    args:
      similarity_threshold: 2   # default is 3
```
