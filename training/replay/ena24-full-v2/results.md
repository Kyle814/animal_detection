# Replay evaluation: ena24-full-v2

ENA24 camera-trap photos replayed through the live pipeline (2026-12-03T12:59 to 2026-12-03T13:27). Scored 1630, processed 1630.

## Detection on the 9 trained classes (photo level)

Correct = the true animal was among the detections (an alert naming the right animal). Wrong only = detections, but not the true animal. Missed = no detection, so no alert.

| Class | Photos | Correct | Wrong only | Missed | Any alert |
|---|---|---|---|---|---|
| bird | 150 | 89.3% | 1.3% | 9.3% | 90.7% |
| cat | 150 | 68.0% | 14.0% | 18.0% | 82.0% |
| deer | 150 | 68.0% | 19.3% | 12.7% | 87.3% |
| dog | 150 | 70.0% | 9.3% | 20.7% | 79.3% |
| fox | 150 | 88.0% | 6.0% | 6.0% | 94.0% |
| rabbit | 150 | 64.0% | 20.0% | 16.0% | 84.0% |
| raccoon | 150 | 68.7% | 8.0% | 23.3% | 76.7% |
| skunk | 150 | 86.0% | 2.0% | 12.0% | 88.0% |
| squirrel | 150 | 78.7% | 6.7% | 14.7% | 85.3% |
| **All 9 classes** | 1350 | 75.6% | 9.6% | 14.7% | 85.3% |

## Wildlife the model was never trained on

| Species | Photos | Still alerted | Labeled as |
|---|---|---|---|
| American Black Bear | 40 | 57.5% | (nothing) 17, dog 7, skunk 6 |
| Bobcat | 40 | 80.0% | fox 12, (nothing) 8, cat 5 |
| Coyote | 40 | 65.0% | fox 15, (nothing) 14, cat 5 |
| Eastern Chipmunk | 40 | 22.5% | (nothing) 31, bird 8, squirrel 1 |
| Horse | 40 | 77.5% | deer 23, (nothing) 9, dog 7 |
| Virginia Opossum | 40 | 80.0% | fox 25, (nothing) 8, raccoon 4 |
| Woodchuck | 40 | 67.5% | (nothing) 13, squirrel 12, bird 11 |

## What each class was detected as

| True class | Top detections |
|---|---|
| bird | bird 134, (nothing) 14, squirrel 7, dog 1 |
| cat | cat 102, (nothing) 27, fox 16, dog 3 |
| deer | deer 102, bird 20, (nothing) 19, fox 9 |
| dog | dog 105, (nothing) 31, fox 6, deer 4 |
| fox | fox 132, (nothing) 9, cat 3, raccoon 2 |
| rabbit | rabbit 96, squirrel 26, (nothing) 24, fox 10 |
| raccoon | raccoon 103, (nothing) 35, fox 9, skunk 8 |
| skunk | skunk 129, (nothing) 18, fox 3, cat 2 |
| squirrel | squirrel 118, (nothing) 22, bird 7, fox 2 |

## Latency over the run (ms)

| Metric | p50 | p95 | max | n |
|---|---|---|---|---|
| EndToEndLatency | 1153 | 1541 | 7414 | 1630 |
| InferenceLatency | 147 | 174 | 5359 | 1630 |
| DownloadLatency | 46 | 62 | 172 | 1630 |
