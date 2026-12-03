# Replay evaluation: ena24-full

ENA24 camera-trap photos replayed through the live pipeline (2026-12-03T00:34 to 2026-12-03T01:01). Scored 515, processed 515. Subset: 515 photos listed in clean_eval.json.

## Detection on the 9 trained classes (photo level)

Correct = the true animal was among the detections (an alert naming the right animal). Wrong only = detections, but not the true animal. Missed = no detection, so no alert.

| Class | Photos | Correct | Wrong only | Missed | Any alert |
|---|---|---|---|---|---|
| bird | 29 | 75.9% | 0.0% | 24.1% | 75.9% |
| cat | 60 | 6.7% | 26.7% | 66.7% | 33.3% |
| deer | 62 | 35.5% | 4.8% | 59.7% | 40.3% |
| dog | 60 | 10.0% | 16.7% | 73.3% | 26.7% |
| fox | 62 | 12.9% | 22.6% | 64.5% | 35.5% |
| rabbit | 56 | 42.9% | 32.1% | 25.0% | 75.0% |
| raccoon | 67 | 26.9% | 17.9% | 55.2% | 44.8% |
| skunk | 62 | 0.0% | 14.5% | 85.5% | 14.5% |
| squirrel | 57 | 26.3% | 8.8% | 64.9% | 35.1% |
| **All 9 classes** | 515 | 23.1% | 16.9% | 60.0% | 40.0% |

## Wildlife the model was never trained on

| Species | Photos | Still alerted | Labeled as |
|---|---|---|---|

## What each class was detected as

| True class | Top detections |
|---|---|
| bird | bird 22, (nothing) 7 |
| cat | (nothing) 40, fox 4, cat 4, dog 4 |
| deer | (nothing) 37, deer 22, raccoon 1, rabbit 1 |
| dog | (nothing) 44, dog 6, deer 3, bird 3 |
| fox | (nothing) 40, fox 8, deer 6, raccoon 3 |
| rabbit | rabbit 24, (nothing) 14, raccoon 9, bird 8 |
| raccoon | (nothing) 37, raccoon 18, rabbit 7, deer 3 |
| skunk | (nothing) 53, raccoon 4, bird 2, rabbit 2 |
| squirrel | (nothing) 37, squirrel 15, bird 5, cat 1 |

## Latency over the run (ms)

| Metric | p50 | p95 | max | n |
|---|---|---|---|---|
| EndToEndLatency | 1085 | 1476 | 1601 | 515 |
| InferenceLatency | 145 | 158 | 186 | 515 |
| DownloadLatency | 46 | 58 | 103 | 515 |
