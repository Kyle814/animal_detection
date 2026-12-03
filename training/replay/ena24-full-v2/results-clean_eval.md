# Replay evaluation: ena24-full-v2

ENA24 camera-trap photos replayed through the live pipeline (2026-12-03T12:59 to 2026-12-03T13:27). Scored 515, processed 515. Subset: 515 photos listed in clean_eval.json.

## Detection on the 9 trained classes (photo level)

Correct = the true animal was among the detections (an alert naming the right animal). Wrong only = detections, but not the true animal. Missed = no detection, so no alert.

| Class | Photos | Correct | Wrong only | Missed | Any alert |
|---|---|---|---|---|---|
| bird | 29 | 93.1% | 0.0% | 6.9% | 93.1% |
| cat | 60 | 28.3% | 33.3% | 38.3% | 61.7% |
| deer | 62 | 29.0% | 43.5% | 27.4% | 72.6% |
| dog | 60 | 30.0% | 23.3% | 46.7% | 53.3% |
| fox | 62 | 72.6% | 14.5% | 12.9% | 87.1% |
| rabbit | 56 | 39.3% | 41.1% | 19.6% | 80.4% |
| raccoon | 67 | 47.8% | 13.4% | 38.8% | 61.2% |
| skunk | 62 | 85.5% | 1.6% | 12.9% | 87.1% |
| squirrel | 57 | 52.6% | 15.8% | 31.6% | 68.4% |
| **All 9 classes** | 515 | 50.9% | 21.7% | 27.4% | 72.6% |

## Wildlife the model was never trained on

| Species | Photos | Still alerted | Labeled as |
|---|---|---|---|

## What each class was detected as

| True class | Top detections |
|---|---|
| bird | bird 27, squirrel 4, (nothing) 2, skunk 1 |
| cat | (nothing) 23, cat 17, fox 16, dog 3 |
| deer | bird 19, deer 18, (nothing) 17, fox 7 |
| dog | (nothing) 28, dog 18, fox 6, deer 4 |
| fox | fox 45, (nothing) 8, cat 3, raccoon 2 |
| rabbit | squirrel 24, rabbit 22, (nothing) 11, fox 7 |
| raccoon | raccoon 32, (nothing) 26, skunk 8, fox 5 |
| skunk | skunk 53, (nothing) 8, cat 2, raccoon 1 |
| squirrel | squirrel 30, (nothing) 18, bird 6, fox 2 |

## Latency over the run (ms)

| Metric | p50 | p95 | max | n |
|---|---|---|---|---|
| EndToEndLatency | 1165 | 1525 | 1674 | 515 |
| InferenceLatency | 146 | 169 | 204 | 515 |
| DownloadLatency | 46 | 60 | 94 | 515 |
