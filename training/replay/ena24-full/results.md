# Replay evaluation: ena24-full

ENA24 camera-trap photos replayed through the live pipeline (2026-12-03T00:34 to 2026-12-03T01:01). Uploaded 1630, processed 1630.

## Detection on the 9 trained classes (photo level)

Correct = the true animal was among the detections (an alert naming the right animal). Wrong only = detections, but not the true animal. Missed = no detection, so no alert.

| Class | Photos | Correct | Wrong only | Missed | Any alert |
|---|---|---|---|---|---|
| bird | 150 | 35.3% | 14.7% | 50.0% | 50.0% |
| cat | 150 | 5.3% | 20.7% | 74.0% | 26.0% |
| deer | 150 | 52.7% | 9.3% | 38.0% | 62.0% |
| dog | 150 | 16.0% | 26.0% | 58.0% | 42.0% |
| fox | 150 | 17.3% | 27.3% | 55.3% | 44.7% |
| rabbit | 150 | 23.3% | 16.0% | 60.7% | 39.3% |
| raccoon | 150 | 30.7% | 12.0% | 57.3% | 42.7% |
| skunk | 150 | 2.0% | 13.3% | 84.7% | 15.3% |
| squirrel | 150 | 14.0% | 12.0% | 74.0% | 26.0% |
| **All 9 classes** | 1350 | 21.9% | 16.8% | 61.3% | 38.7% |

## Wildlife the model was never trained on

| Species | Photos | Still alerted | Labeled as |
|---|---|---|---|
| American Black Bear | 40 | 37.5% | (nothing) 25, cat 6, dog 5 |
| Bobcat | 40 | 37.5% | (nothing) 25, deer 7, dog 6 |
| Coyote | 40 | 52.5% | (nothing) 19, deer 11, fox 6 |
| Eastern Chipmunk | 40 | 2.5% | (nothing) 39, bird 1 |
| Horse | 40 | 57.5% | (nothing) 17, deer 11, dog 8 |
| Virginia Opossum | 40 | 40.0% | (nothing) 24, raccoon 7, squirrel 3 |
| Woodchuck | 40 | 30.0% | (nothing) 28, squirrel 7, rabbit 4 |

## What each class was detected as

| True class | Top detections |
|---|---|
| bird | (nothing) 75, bird 53, rabbit 13, dog 7 |
| cat | (nothing) 111, cat 8, fox 7, deer 7 |
| deer | deer 79, (nothing) 57, fox 9, dog 3 |
| dog | (nothing) 87, dog 24, fox 13, deer 12 |
| fox | (nothing) 83, fox 26, deer 23, raccoon 9 |
| rabbit | (nothing) 91, rabbit 35, raccoon 12, bird 8 |
| raccoon | (nothing) 86, raccoon 46, rabbit 13, deer 4 |
| skunk | (nothing) 127, raccoon 6, bird 5, squirrel 4 |
| squirrel | (nothing) 111, squirrel 21, bird 16, rabbit 2 |

## Latency over the run (ms)

| Metric | p50 | p95 | max | n |
|---|---|---|---|---|
| EndToEndLatency | 1095 | 1472 | 1663 | 1630 |
| InferenceLatency | 145 | 157 | 260 | 1630 |
| DownloadLatency | 45 | 58 | 912 | 1630 |
